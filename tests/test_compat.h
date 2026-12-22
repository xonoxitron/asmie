/*
 * ASMIE - Assembly Inference Engine
 * tests/test_compat.h - Portable Cross-OS Compatibility Layer for Tests & Benchmarks
 *
 * Provides strictly ISO C99 portable helpers across Linux, macOS, BSD,
 * Windows MinGW-w64 (GCC/Win64 ASM), and Windows MSVC (cl.exe):
 *   - Aligned heap allocation & matching free (`_aligned_malloc`/`_aligned_free` on Win32)
 *   - Threads (`CreateThread`/`WaitForSingleObject` on Win32, `pthread_*` on POSIX)
 *   - Temp directories, unique temp files, recursive cleanup & directory listing
 *   - Cross-platform `tools/gen_test_models.py` locator & runner (`python` vs `python3`)
 */

#ifndef ASMIE_TEST_COMPAT_H
#define ASMIE_TEST_COMPAT_H

#if defined(_WIN32)
#  ifndef _CRT_SECURE_NO_WARNINGS
#    define _CRT_SECURE_NO_WARNINGS
#  endif
#  ifndef WIN32_LEAN_AND_MEAN
#    define WIN32_LEAN_AND_MEAN
#  endif
#  ifndef NOMINMAX
#    define NOMINMAX
#  endif
#  include <windows.h>
#  include <direct.h>
#  include <io.h>
#  include <malloc.h>
#else
#  ifndef _POSIX_C_SOURCE
#    define _POSIX_C_SOURCE 200809L
#  endif
#  include <dirent.h>
#  include <errno.h>
#  include <fcntl.h>
#  include <pthread.h>
#  include <sys/stat.h>
#  include <unistd.h>
#endif

#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* ============================================================================
 * 1. Aligned Memory Allocation (Matching Pair Required on Windows _aligned_malloc)
 * ============================================================================ */

static inline void *asmie_test_aligned_alloc(size_t align, size_t size) {
    size_t sz = (size == 0U) ? align : size;
    if (align < sizeof(void *)) {
        align = sizeof(void *);
    }
#if defined(_WIN32)
    void *ptr = _aligned_malloc(sz, align);
    if (ptr == NULL) {
        fprintf(stderr, "FATAL: _aligned_malloc(%zu, %zu) failed\n", sz, align);
        abort();
    }
    memset(ptr, 0, sz);
    return ptr;
#else
    void *ptr = NULL;
    if (posix_memalign(&ptr, align, sz) != 0 || ptr == NULL) {
        fprintf(stderr, "FATAL: posix_memalign(%zu, %zu) failed\n", align, sz);
        abort();
    }
    memset(ptr, 0, sz);
    return ptr;
#endif
}

static inline void asmie_test_aligned_free(void *ptr) {
    if (ptr == NULL) {
        return;
    }
#if defined(_WIN32)
    _aligned_free(ptr);
#else
    free(ptr);
#endif
}

/* ============================================================================
 * 2. Portable Thread Wrapper (Win32 CreateThread / POSIX pthread)
 * ============================================================================ */

typedef void *(*asmie_test_thread_fn)(void *);

#if defined(_WIN32)

typedef HANDLE asmie_test_thread_t;

typedef struct asmie_test_win_thr_box_s {
    asmie_test_thread_fn fn;
    void                *arg;
} asmie_test_win_thr_box_t;

static inline DWORD WINAPI asmie_test_win_thr_tramp(LPVOID param) {
    asmie_test_win_thr_box_t *box = (asmie_test_win_thr_box_t *)param;
    asmie_test_thread_fn      fn  = box->fn;
    void                     *arg = box->arg;
    free(box);
    (void)fn(arg);
    return 0;
}

static inline int asmie_test_thread_create(asmie_test_thread_t *thr,
                                           asmie_test_thread_fn fn,
                                           void *arg) {
    asmie_test_win_thr_box_t *box = (asmie_test_win_thr_box_t *)malloc(sizeof(*box));
    if (box == NULL) {
        return -1;
    }
    box->fn  = fn;
    box->arg = arg;
    HANDLE h = CreateThread(NULL, 0, asmie_test_win_thr_tramp, box, 0, NULL);
    if (h == NULL) {
        free(box);
        return -1;
    }
    *thr = h;
    return 0;
}

static inline void asmie_test_thread_join(asmie_test_thread_t thr) {
    WaitForSingleObject(thr, INFINITE);
    CloseHandle(thr);
}

#else

typedef pthread_t asmie_test_thread_t;

static inline int asmie_test_thread_create(asmie_test_thread_t *thr,
                                           asmie_test_thread_fn fn,
                                           void *arg) {
    return pthread_create(thr, NULL, fn, arg);
}

static inline void asmie_test_thread_join(asmie_test_thread_t thr) {
    (void)pthread_join(thr, NULL);
}

#endif

/* ============================================================================
 * 3. Portable Filesystem, Temp Dir/File, Recursive Delete & Dir Iteration
 * ============================================================================ */

static inline int asmie_test_file_exists(const char *path) {
    if (path == NULL || path[0] == '\0') {
        return 0;
    }
#if defined(_WIN32)
    DWORD attr = GetFileAttributesA(path);
    return (attr != INVALID_FILE_ATTRIBUTES) ? 1 : 0;
#else
    struct stat st;
    return (stat(path, &st) == 0) ? 1 : 0;
#endif
}

static inline void asmie_test_unlink(const char *path) {
    if (path == NULL || path[0] == '\0') {
        return;
    }
#if defined(_WIN32)
    (void)_unlink(path);
#else
    (void)unlink(path);
#endif
}

static inline char *asmie_test_mkdtemp(char *out_dir, size_t out_cap, const char *prefix) {
    if (out_dir == NULL || out_cap < 32U || prefix == NULL) {
        return NULL;
    }
#if defined(_WIN32)
    char  base[MAX_PATH];
    DWORD n = GetTempPathA((DWORD)sizeof(base), base);
    if (n == 0 || n >= sizeof(base)) {
        return NULL;
    }
    unsigned long pid  = (unsigned long)GetCurrentProcessId();
    unsigned long tick = (unsigned long)GetTickCount();
    for (unsigned int attempt = 0U; attempt < 512U; attempt++) {
        int w = snprintf(out_dir, out_cap, "%s%s_%lu_%lu_%u",
                         base, prefix, pid, tick, attempt);
        if (w < 0 || (size_t)w >= out_cap) {
            return NULL;
        }
        if (_mkdir(out_dir) == 0) {
            return out_dir;
        }
    }
    return NULL;
#else
    unsigned long pid = (unsigned long)getpid();
    for (unsigned int attempt = 0U; attempt < 4096U; attempt++) {
        int w = snprintf(out_dir, out_cap, "/tmp/%s_%lu_%u",
                         prefix, pid, attempt);
        if (w < 0 || (size_t)w >= out_cap) {
            return NULL;
        }
        if (mkdir(out_dir, (mode_t)0700) == 0) {
            return out_dir;
        }
        if (errno != EEXIST) {
            return NULL;
        }
    }
    return NULL;
#endif
}

static inline int asmie_test_mktemp_file(char *out_path, size_t out_cap, const char *prefix) {
    if (out_path == NULL || out_cap < 32U || prefix == NULL) {
        return 0;
    }
#if defined(_WIN32)
    char  base[MAX_PATH];
    DWORD n = GetTempPathA((DWORD)sizeof(base), base);
    if (n == 0 || n >= sizeof(base)) {
        return 0;
    }
    unsigned long pid  = (unsigned long)GetCurrentProcessId();
    unsigned long tick = (unsigned long)GetTickCount();
    for (unsigned int attempt = 0U; attempt < 512U; attempt++) {
        int w = snprintf(out_path, out_cap, "%s%s_%lu_%lu_%u.tmp",
                         base, prefix, pid, tick, attempt);
        if (w < 0 || (size_t)w >= out_cap) {
            return 0;
        }
        HANDLE h = CreateFileA(out_path, GENERIC_WRITE, 0, NULL, CREATE_NEW,
                               FILE_ATTRIBUTE_NORMAL, NULL);
        if (h != INVALID_HANDLE_VALUE) {
            CloseHandle(h);
            return 1;
        }
    }
    return 0;
#else
    unsigned long pid = (unsigned long)getpid();
    for (unsigned int attempt = 0U; attempt < 4096U; attempt++) {
        int w = snprintf(out_path, out_cap, "/tmp/%s_%lu_%u.tmp",
                         prefix, pid, attempt);
        if (w < 0 || (size_t)w >= out_cap) {
            return 0;
        }
        int fd = open(out_path, O_CREAT | O_EXCL | O_RDWR, 0600);
        if (fd >= 0) {
            (void)close(fd);
            return 1;
        }
        if (errno != EEXIST) {
            return 0;
        }
    }
    return 0;
#endif
}

static inline void asmie_test_rm_rf(const char *dir) {
    if (dir == NULL || dir[0] == '\0') {
        return;
    }
#if defined(_WIN32)
    char pattern[1024];
    int  pw = snprintf(pattern, sizeof(pattern), "%s\\*", dir);
    if (pw < 0 || (size_t)pw >= sizeof(pattern)) {
        return;
    }
    WIN32_FIND_DATAA fd;
    HANDLE           h = FindFirstFileA(pattern, &fd);
    if (h != INVALID_HANDLE_VALUE) {
        do {
            if (strcmp(fd.cFileName, ".") == 0 || strcmp(fd.cFileName, "..") == 0) {
                continue;
            }
            char child[2048];
            int  cw = snprintf(child, sizeof(child), "%s\\%s", dir, fd.cFileName);
            if (cw < 0 || (size_t)cw >= sizeof(child)) {
                continue;
            }
            if ((fd.dwFileAttributes & FILE_ATTRIBUTE_DIRECTORY) != 0) {
                asmie_test_rm_rf(child);
            } else {
                (void)DeleteFileA(child);
            }
        } while (FindNextFileA(h, &fd));
        FindClose(h);
    }
    (void)RemoveDirectoryA(dir);
#else
    DIR *dp = opendir(dir);
    if (dp == NULL) {
        return;
    }
    struct dirent *ent;
    char           child[2048];
    while ((ent = readdir(dp)) != NULL) {
        if (strcmp(ent->d_name, ".") == 0 || strcmp(ent->d_name, "..") == 0) {
            continue;
        }
        int cw = snprintf(child, sizeof(child), "%s/%s", dir, ent->d_name);
        if (cw < 0 || (size_t)cw >= sizeof(child)) {
            continue;
        }
        struct stat st;
        if (stat(child, &st) == 0 && S_ISDIR(st.st_mode)) {
            asmie_test_rm_rf(child);
        } else {
            (void)unlink(child);
        }
    }
    closedir(dp);
    (void)rmdir(dir);
#endif
}

typedef void (*asmie_test_dir_cb)(const char *name, const char *full_path, void *user);

static inline void asmie_test_iter_dir(const char *dir, asmie_test_dir_cb cb, void *user) {
    if (dir == NULL || cb == NULL) {
        return;
    }
#if defined(_WIN32)
    char pattern[1024];
    int  pw = snprintf(pattern, sizeof(pattern), "%s\\*", dir);
    if (pw < 0 || (size_t)pw >= sizeof(pattern)) {
        return;
    }
    WIN32_FIND_DATAA fd;
    HANDLE           h = FindFirstFileA(pattern, &fd);
    if (h == INVALID_HANDLE_VALUE) {
        return;
    }
    do {
        if (fd.cFileName[0] == '.') {
            continue;
        }
        char full[2048];
        int  fw = snprintf(full, sizeof(full), "%s/%s", dir, fd.cFileName);
        if (fw > 0 && (size_t)fw < sizeof(full)) {
            cb(fd.cFileName, full, user);
        }
    } while (FindNextFileA(h, &fd));
    FindClose(h);
#else
    DIR *dp = opendir(dir);
    if (dp == NULL) {
        return;
    }
    struct dirent *ent;
    while ((ent = readdir(dp)) != NULL) {
        if (ent->d_name[0] == '.') {
            continue;
        }
        char full[2048];
        int  fw = snprintf(full, sizeof(full), "%s/%s", dir, ent->d_name);
        if (fw > 0 && (size_t)fw < sizeof(full)) {
            cb(ent->d_name, full, user);
        }
    }
    closedir(dp);
#endif
}

/* ============================================================================
 * 4. Cross-Platform tools/gen_test_models.py Locator & Runner
 * ============================================================================ */

static inline const char *asmie_test_locate_gen_models(void) {
    static const char *const candidates[] = {
        "tools/gen_test_models.py",
        "../tools/gen_test_models.py",
        "../../tools/gen_test_models.py",
        "../../../tools/gen_test_models.py"
    };
    for (size_t i = 0U; i < sizeof(candidates) / sizeof(candidates[0]); i++) {
        if (asmie_test_file_exists(candidates[i])) {
            return candidates[i];
        }
    }
    return NULL;
}

static inline int asmie_test_run_gen_models(const char *gen_script,
                                            const char *out_dir,
                                            int quiet) {
    char cmd[1024];
#if defined(_WIN32)
    int w = snprintf(cmd, sizeof(cmd), "python \"%s\" --out-dir \"%s\"%s",
                     gen_script, out_dir, quiet ? " >NUL 2>&1" : "");
#else
    int w = snprintf(cmd, sizeof(cmd), "python3 \"%s\" --out-dir \"%s\"%s",
                     gen_script, out_dir, quiet ? " >/dev/null" : "");
#endif
    if (w < 0 || (size_t)w >= sizeof(cmd)) {
        return -1;
    }
    return system(cmd);
}

#endif /* ASMIE_TEST_COMPAT_H */
