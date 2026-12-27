/*
 * ASMIE - Assembly Inference Engine
 * src/platform/platform_sandbox.c - Opt-In Linux Kernel Process Sandbox
 *
 * Enforces irreversible process confinement on hosted Linux targets:
 *   1. RLIMIT_CORE(0) + optional RLIMIT_CPU / RLIMIT_AS caps
 *   2. PR_SET_NO_NEW_PRIVS
 *   3. Optional Landlock read-only filesystem restriction (when readonly_path set)
 *   4. seccomp-bpf syscall denylist blocking process-spawn, ptrace, mount, bpf,
 *      kexec, chroot, privilege-change, and network syscalls (unless permitted)
 *      while keeping threads, mmap, file IO, and inference fully functional.
 *
 * On non-Linux, freestanding, or bare-metal MCU targets this compiles to a
 * minimal stub returning ASMIE_ERR_UNSUPPORTED (0 bytes on Cortex-M via GC).
 */

#if !defined(ASMIE_FREESTANDING) || (ASMIE_FREESTANDING == 0)
#  ifndef _DEFAULT_SOURCE
#    define _DEFAULT_SOURCE
#  endif
#  ifndef _POSIX_C_SOURCE
#    define _POSIX_C_SOURCE 200809L
#  endif
#endif

#include "asmie/asmie_platform.h"

#if ASMIE_OS_LINUX && !ASMIE_FREESTANDING

#include <errno.h>
#include <fcntl.h>
#include <stddef.h>
#include <string.h>
#include <sys/prctl.h>
#include <sys/resource.h>
#include <sys/stat.h>
#include <sys/syscall.h>
#include <unistd.h>
#include <linux/audit.h>
#include <linux/filter.h>
#include <linux/seccomp.h>

/* Resolve seccomp AUDIT_ARCH for the active Linux architecture */
#if ASMIE_ARCH_X86_64 && defined(AUDIT_ARCH_X86_64)
#  define ASMIE_SANDBOX_AUDIT_ARCH AUDIT_ARCH_X86_64
#elif ASMIE_ARCH_AARCH64 && defined(AUDIT_ARCH_AARCH64)
#  define ASMIE_SANDBOX_AUDIT_ARCH AUDIT_ARCH_AARCH64
#elif ASMIE_ARCH_ARM32 && defined(AUDIT_ARCH_ARM)
#  define ASMIE_SANDBOX_AUDIT_ARCH AUDIT_ARCH_ARM
#elif ASMIE_ARCH_RISCV64 && defined(AUDIT_ARCH_RISCV64)
#  define ASMIE_SANDBOX_AUDIT_ARCH AUDIT_ARCH_RISCV64
#elif ASMIE_ARCH_RISCV32 && defined(AUDIT_ARCH_RISCV32)
#  define ASMIE_SANDBOX_AUDIT_ARCH AUDIT_ARCH_RISCV32
#else
#  define ASMIE_SANDBOX_AUDIT_ARCH 0U
#endif

/* Unified Linux 5.13+ Landlock syscall numbers & ABI v1/v3 constants */
#ifndef __NR_landlock_create_ruleset
#  define __NR_landlock_create_ruleset 444L
#endif
#ifndef __NR_landlock_add_rule
#  define __NR_landlock_add_rule 445L
#endif
#ifndef __NR_landlock_restrict_self
#  define __NR_landlock_restrict_self 446L
#endif

#define ASMIE_LL_CREATE_VERSION  UINT32_C(1)
#define ASMIE_LL_RULE_PATH       UINT32_C(1)
#define ASMIE_LL_FS_READ_FILE    (UINT64_C(1) << 2)
#define ASMIE_LL_FS_READ_DIR     (UINT64_C(1) << 3)
#define ASMIE_LL_FS_TRUNCATE     (UINT64_C(1) << 14)
/* All ABI v1 filesystem rights (bits 0..12) */
#define ASMIE_LL_FS_ABI_V1_ALL   UINT64_C(0x1FFF)

static int asmie_sandbox_set_rlimit_capped(int resource, rlim_t cap) {
    struct rlimit cur;
    struct rlimit next;

    if (getrlimit(resource, &cur) != 0) {
        return -1;
    }
    next = cur;
    if (cur.rlim_max == RLIM_INFINITY || cap < cur.rlim_max) {
        next.rlim_max = cap;
    }
    if (cur.rlim_cur == RLIM_INFINITY || cap < cur.rlim_cur) {
        next.rlim_cur = cap;
    }
    if (next.rlim_cur > next.rlim_max) {
        next.rlim_cur = next.rlim_max;
    }
    return setrlimit(resource, &next);
}

static asmie_status_t asmie_sandbox_apply_rlimits(const asmie_sandbox_cfg_t *cfg,
                                                  uint32_t *layers) {
    if (asmie_sandbox_set_rlimit_capped(RLIMIT_CORE, (rlim_t)0) != 0) {
        return ASMIE_ERR_INTERNAL;
    }
    if (cfg->rlimit_cpu_secs > 0U) {
        if (asmie_sandbox_set_rlimit_capped(RLIMIT_CPU, (rlim_t)cfg->rlimit_cpu_secs) != 0) {
            return ASMIE_ERR_INTERNAL;
        }
    }
    if (cfg->rlimit_as_bytes > 0U) {
        rlim_t as_cap = (rlim_t)cfg->rlimit_as_bytes;
        if ((uint64_t)as_cap != cfg->rlimit_as_bytes) {
            as_cap = RLIM_INFINITY;
        }
        if (as_cap != RLIM_INFINITY) {
            if (asmie_sandbox_set_rlimit_capped(RLIMIT_AS, as_cap) != 0) {
                return ASMIE_ERR_INTERNAL;
            }
        }
    }
    *layers |= ASMIE_SANDBOX_LAYER_RLIMIT;
    return ASMIE_OK;
}

static asmie_status_t asmie_sandbox_apply_landlock(const asmie_sandbox_cfg_t *cfg,
                                                   uint32_t *layers) {
    long abi;
    uint64_t handled_fs;
    int ruleset_fd;
    int path_fd;
    struct stat st;
    uint64_t allowed;
    int32_t parent_fd_i32;
    uint8_t rule_buf[12];
    int open_flags;

    if (cfg->readonly_path == NULL || cfg->readonly_path[0] == '\0') {
        return ASMIE_OK;
    }

    abi = syscall(__NR_landlock_create_ruleset, NULL, (size_t)0U, ASMIE_LL_CREATE_VERSION);
    if (abi < 0L) {
        if (errno == ENOSYS || errno == EOPNOTSUPP) {
            if ((cfg->flags & ASMIE_SANDBOX_STRICT) != 0U) {
                return ASMIE_ERR_UNSUPPORTED;
            }
            return ASMIE_OK;
        }
        return ASMIE_ERR_INTERNAL;
    }

    handled_fs = ASMIE_LL_FS_ABI_V1_ALL;
    if (abi >= 3L) {
        handled_fs |= ASMIE_LL_FS_TRUNCATE;
    }

    ruleset_fd = (int)syscall(__NR_landlock_create_ruleset, &handled_fs,
                              sizeof(handled_fs), UINT32_C(0));
    if (ruleset_fd < 0) {
        if ((errno == ENOSYS || errno == EOPNOTSUPP) &&
            (cfg->flags & ASMIE_SANDBOX_STRICT) == 0U) {
            return ASMIE_OK;
        }
        return ASMIE_ERR_INTERNAL;
    }

    open_flags = O_RDONLY;
#ifdef O_PATH
    open_flags = O_PATH;
#endif
#ifdef O_CLOEXEC
    open_flags |= O_CLOEXEC;
#endif
    path_fd = open(cfg->readonly_path, open_flags);
    if (path_fd < 0) {
        (void)close(ruleset_fd);
        return ASMIE_ERR_IO;
    }
    if (fstat(path_fd, &st) != 0) {
        (void)close(path_fd);
        (void)close(ruleset_fd);
        return ASMIE_ERR_IO;
    }

    allowed = ASMIE_LL_FS_READ_FILE;
    if (S_ISDIR(st.st_mode)) {
        allowed |= ASMIE_LL_FS_READ_DIR;
    }
    parent_fd_i32 = (int32_t)path_fd;
    memcpy(rule_buf, &allowed, sizeof(allowed));
    memcpy(rule_buf + sizeof(allowed), &parent_fd_i32, sizeof(parent_fd_i32));

    if (syscall(__NR_landlock_add_rule, ruleset_fd, ASMIE_LL_RULE_PATH,
                rule_buf, UINT32_C(0)) != 0L) {
        (void)close(path_fd);
        (void)close(ruleset_fd);
        return ASMIE_ERR_INTERNAL;
    }
    (void)close(path_fd);

    if (syscall(__NR_landlock_restrict_self, ruleset_fd, UINT32_C(0)) != 0L) {
        (void)close(ruleset_fd);
        return ASMIE_ERR_INTERNAL;
    }
    (void)close(ruleset_fd);
    *layers |= ASMIE_SANDBOX_LAYER_LANDLOCK;
    return ASMIE_OK;
}

static size_t asmie_bpf_add_deny(struct sock_filter *flt, size_t n,
                                 size_t cap, uint32_t nr) {
    struct sock_filter j;
    struct sock_filter r;
    if (n + 2U > cap) {
        return n;
    }
    j.code = (uint16_t)(BPF_JMP | BPF_JEQ | BPF_K);
    j.jt   = 0U;
    j.jf   = 1U;
    j.k    = nr;
    r.code = (uint16_t)(BPF_RET | BPF_K);
    r.jt   = 0U;
    r.jf   = 0U;
    r.k    = (uint32_t)(SECCOMP_RET_ERRNO | (EPERM & SECCOMP_RET_DATA));
    flt[n++] = j;
    flt[n++] = r;
    return n;
}

static asmie_status_t asmie_sandbox_apply_seccomp(const asmie_sandbox_cfg_t *cfg,
                                                  uint32_t *layers) {
    struct sock_filter flt[96];
    struct sock_fprog prog;
    size_t n = 0U;
    const size_t cap = sizeof(flt) / sizeof(flt[0]);
    int allow_net = ((cfg->flags & (ASMIE_SANDBOX_ALLOW_NET_CLIENT |
                                    ASMIE_SANDBOX_ALLOW_NET_SERVER)) != 0U);

    if (ASMIE_SANDBOX_AUDIT_ARCH == 0U) {
        if ((cfg->flags & ASMIE_SANDBOX_STRICT) != 0U) {
            return ASMIE_ERR_UNSUPPORTED;
        }
        return ASMIE_OK;
    }

    /* 1. Verify syscall ABI architecture matches host ELF arch */
    flt[n].code = (uint16_t)(BPF_LD | BPF_W | BPF_ABS);
    flt[n].jt   = 0U;
    flt[n].jf   = 0U;
    flt[n].k    = (uint32_t)offsetof(struct seccomp_data, arch);
    n++;

    flt[n].code = (uint16_t)(BPF_JMP | BPF_JEQ | BPF_K);
    flt[n].jt   = 1U;
    flt[n].jf   = 0U;
    flt[n].k    = (uint32_t)ASMIE_SANDBOX_AUDIT_ARCH;
    n++;

    flt[n].code = (uint16_t)(BPF_RET | BPF_K);
    flt[n].jt   = 0U;
    flt[n].jf   = 0U;
    flt[n].k    = (uint32_t)SECCOMP_RET_KILL;
    n++;

    /* 2. Load syscall number */
    flt[n].code = (uint16_t)(BPF_LD | BPF_W | BPF_ABS);
    flt[n].jt   = 0U;
    flt[n].jf   = 0U;
    flt[n].k    = (uint32_t)offsetof(struct seccomp_data, nr);
    n++;

    /* 3. Denylist dangerous syscalls (returns EPERM) */
#ifdef __NR_execve
    n = asmie_bpf_add_deny(flt, n, cap, (uint32_t)__NR_execve);
#endif
#ifdef __NR_execveat
    n = asmie_bpf_add_deny(flt, n, cap, (uint32_t)__NR_execveat);
#endif
#ifdef __NR_fork
    n = asmie_bpf_add_deny(flt, n, cap, (uint32_t)__NR_fork);
#endif
#ifdef __NR_vfork
    n = asmie_bpf_add_deny(flt, n, cap, (uint32_t)__NR_vfork);
#endif
#ifdef __NR_ptrace
    n = asmie_bpf_add_deny(flt, n, cap, (uint32_t)__NR_ptrace);
#endif
#ifdef __NR_mount
    n = asmie_bpf_add_deny(flt, n, cap, (uint32_t)__NR_mount);
#endif
#ifdef __NR_mount_setattr
    n = asmie_bpf_add_deny(flt, n, cap, (uint32_t)__NR_mount_setattr);
#endif
#ifdef __NR_bpf
    n = asmie_bpf_add_deny(flt, n, cap, (uint32_t)__NR_bpf);
#endif
#ifdef __NR_kexec_load
    n = asmie_bpf_add_deny(flt, n, cap, (uint32_t)__NR_kexec_load);
#endif
#ifdef __NR_kexec_file_load
    n = asmie_bpf_add_deny(flt, n, cap, (uint32_t)__NR_kexec_file_load);
#endif
#ifdef __NR_chroot
    n = asmie_bpf_add_deny(flt, n, cap, (uint32_t)__NR_chroot);
#endif
#ifdef __NR_setuid
    n = asmie_bpf_add_deny(flt, n, cap, (uint32_t)__NR_setuid);
#endif
#ifdef __NR_setgid
    n = asmie_bpf_add_deny(flt, n, cap, (uint32_t)__NR_setgid);
#endif
#ifdef __NR_setuid32
    n = asmie_bpf_add_deny(flt, n, cap, (uint32_t)__NR_setuid32);
#endif
#ifdef __NR_setgid32
    n = asmie_bpf_add_deny(flt, n, cap, (uint32_t)__NR_setgid32);
#endif
#ifdef __NR_init_module
    n = asmie_bpf_add_deny(flt, n, cap, (uint32_t)__NR_init_module);
#endif
#ifdef __NR_finit_module
    n = asmie_bpf_add_deny(flt, n, cap, (uint32_t)__NR_finit_module);
#endif
#ifdef __NR_delete_module
    n = asmie_bpf_add_deny(flt, n, cap, (uint32_t)__NR_delete_module);
#endif
#ifdef __NR_pivot_root
    n = asmie_bpf_add_deny(flt, n, cap, (uint32_t)__NR_pivot_root);
#endif
#ifdef __NR_unshare
    n = asmie_bpf_add_deny(flt, n, cap, (uint32_t)__NR_unshare);
#endif
#ifdef __NR_setns
    n = asmie_bpf_add_deny(flt, n, cap, (uint32_t)__NR_setns);
#endif
#ifdef __NR_process_vm_writev
    n = asmie_bpf_add_deny(flt, n, cap, (uint32_t)__NR_process_vm_writev);
#endif
#ifdef __NR_userfaultfd
    n = asmie_bpf_add_deny(flt, n, cap, (uint32_t)__NR_userfaultfd);
#endif
#ifdef __NR_io_uring_setup
    n = asmie_bpf_add_deny(flt, n, cap, (uint32_t)__NR_io_uring_setup);
#endif

    if (!allow_net) {
#ifdef __NR_socket
        n = asmie_bpf_add_deny(flt, n, cap, (uint32_t)__NR_socket);
#endif
#ifdef __NR_connect
        n = asmie_bpf_add_deny(flt, n, cap, (uint32_t)__NR_connect);
#endif
    }

    if (n + 1U > cap) {
        return ASMIE_ERR_INTERNAL;
    }

    /* 4. Default allow for inference, threads, mmap, and file IO */
    flt[n].code = (uint16_t)(BPF_RET | BPF_K);
    flt[n].jt   = 0U;
    flt[n].jf   = 0U;
    flt[n].k    = (uint32_t)SECCOMP_RET_ALLOW;
    n++;

    prog.len    = (unsigned short)n;
    prog.filter = flt;

    if (prctl(PR_SET_SECCOMP, SECCOMP_MODE_FILTER, &prog) != 0) {
        if (errno == EINVAL || errno == ENOSYS) {
            if ((cfg->flags & ASMIE_SANDBOX_STRICT) != 0U) {
                return ASMIE_ERR_UNSUPPORTED;
            }
            return ASMIE_OK;
        }
        return ASMIE_ERR_INTERNAL;
    }

    *layers |= ASMIE_SANDBOX_LAYER_SECCOMP;
    return ASMIE_OK;
}

asmie_status_t asmie_sandbox_lock(const asmie_sandbox_cfg_t *cfg,
                                  asmie_sandbox_status_t *status_out) {
    asmie_sandbox_cfg_t def_cfg;
    const asmie_sandbox_cfg_t *c;
    uint32_t layers = 0U;
    asmie_status_t st;

    if (status_out != NULL) {
        status_out->active_layers = 0U;
        status_out->reserved      = 0U;
    }

    def_cfg.flags           = ASMIE_SANDBOX_ALLOW_STDOUT;
    def_cfg.rlimit_cpu_secs = 0U;
    def_cfg.rlimit_as_bytes = 0U;
    def_cfg.readonly_path   = NULL;
    c = (cfg != NULL) ? cfg : &def_cfg;

    st = asmie_sandbox_apply_rlimits(c, &layers);
    if (st != ASMIE_OK) {
        if (status_out != NULL) {
            status_out->active_layers = layers;
        }
        return st;
    }

    if (prctl(PR_SET_NO_NEW_PRIVS, 1, 0, 0, 0) != 0) {
        if (status_out != NULL) {
            status_out->active_layers = layers;
        }
        return (errno == EINVAL) ? ASMIE_ERR_UNSUPPORTED : ASMIE_ERR_INTERNAL;
    }
    layers |= ASMIE_SANDBOX_LAYER_NO_NEW_PRIVS;

    st = asmie_sandbox_apply_landlock(c, &layers);
    if (st != ASMIE_OK) {
        if (status_out != NULL) {
            status_out->active_layers = layers;
        }
        return st;
    }

    st = asmie_sandbox_apply_seccomp(c, &layers);
    if (status_out != NULL) {
        status_out->active_layers = layers;
    }
    return st;
}

#else /* Non-Linux or freestanding/MCU stub */

asmie_status_t asmie_sandbox_lock(const asmie_sandbox_cfg_t *cfg,
                                  asmie_sandbox_status_t *status_out) {
    ASMIE_UNUSED(cfg);
    if (status_out != NULL) {
        status_out->active_layers = 0U;
        status_out->reserved      = 0U;
    }
    return ASMIE_ERR_UNSUPPORTED;
}

#endif
