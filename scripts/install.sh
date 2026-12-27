#!/usr/bin/env sh
# ASMIE (Assembly Inference Engine) - Zero-Stress POSIX Installer
#
# Auto-detects OS, CPU ISA, compiler & core count, builds optimized libasmie.a,
# libasmie.{so,dylib,dll}, and asmie-cli, verifies the test suite, and installs
# to PREFIX (default: $HOME/.local).
#
# Works BOTH inside a local checkout AND piped directly over curl:
#   curl -fsSL https://raw.githubusercontent.com/xonoxitron/asmie/main/scripts/install.sh | bash
#   curl -fsSL https://raw.githubusercontent.com/xonoxitron/asmie/main/scripts/install.sh | bash -s -- --demo
#   ./scripts/install.sh --prefix /usr/local
#   ./scripts/install.sh --uninstall

set -eu

PREFIX="${PREFIX:-$HOME/.local}"
PROFILE="native"
JOBS=""
SKIP_TESTS=0
RUN_DEMO=0
UNINSTALL=0
REPO_URL="${ASMIE_REPO_URL:-https://github.com/xonoxitron/asmie.git}"
REPO_REF="${ASMIE_REF:-main}"
TMP_CLONE=""

cleanup() {
    if [ -n "$TMP_CLONE" ] && [ -d "$TMP_CLONE" ]; then
        rm -rf -- "$TMP_CLONE"
    fi
}
trap cleanup EXIT HUP INT TERM

usage() {
    cat << 'EOF'
ASMIE - Zero-Stress POSIX Installer (Linux / macOS / BSD / MSYS2)

Usage:
  ./scripts/install.sh [OPTIONS]
  curl -fsSL https://raw.githubusercontent.com/xonoxitron/asmie/main/scripts/install.sh | bash -s -- [OPTIONS]

Options:
  --prefix <dir>      Install prefix (default: $HOME/.local)
  --profile <name>    Build profile: native | portable | sanitize | tsan |
                      aarch64 | armv7 | cortex-m4 | cortex-m4f | cortex-m0plus
                      (default: native)
  --jobs <N>          Parallel build jobs (default: auto-detected CPU count)
  --skip-tests        Skip post-build self-check (make test)
  --demo              Run 1-command live micro-LLM showcase (make demo)
  --uninstall         Remove installed ASMIE files from PREFIX
  -h, --help          Show this help message

Environment:
  PREFIX              Default install prefix (overridden by --prefix)
  CC                  Override C compiler (gcc | clang | cc)
  ASMIE_REPO_URL      Git URL when running standalone via curl | bash
  ASMIE_REF           Branch or tag to clone when running standalone (default: main)

Examples:
  curl -fsSL https://raw.githubusercontent.com/xonoxitron/asmie/main/scripts/install.sh | bash
  ./scripts/install.sh                        # Build, test & install to ~/.local
  ./scripts/install.sh --prefix /usr/local    # System-wide install (run with sudo)
  ./scripts/install.sh --demo                 # Build, test, install & run live demo
  ./scripts/install.sh --uninstall            # Cleanly uninstall from ~/.local
EOF
}

log_info() {
    printf '[ASMIE] %s\n' "$*"
}

log_err() {
    printf '[ASMIE][ERROR] %s\n' "$*" >&2
}

while [ $# -gt 0 ]; do
    case "$1" in
        --prefix)
            [ $# -ge 2 ] || { log_err "--prefix requires a path"; exit 1; }
            PREFIX="$2"
            shift 2
            ;;
        --prefix=*)
            PREFIX="${1#--prefix=}"
            shift
            ;;
        --profile)
            [ $# -ge 2 ] || { log_err "--profile requires a value"; exit 1; }
            PROFILE="$2"
            shift 2
            ;;
        --profile=*)
            PROFILE="${1#--profile=}"
            shift
            ;;
        --jobs|-j)
            [ $# -ge 2 ] || { log_err "--jobs requires a number"; exit 1; }
            JOBS="$2"
            shift 2
            ;;
        --jobs=*)
            JOBS="${1#--jobs=}"
            shift
            ;;
        --skip-tests)
            SKIP_TESTS=1
            shift
            ;;
        --demo)
            RUN_DEMO=1
            shift
            ;;
        --uninstall)
            UNINSTALL=1
            shift
            ;;
        -h|--help)
            usage
            exit 0
            ;;
        *)
            log_err "Unknown option: $1 (try --help)"
            exit 1
            ;;
    esac
done

# Locate repository root (local checkout if run from file/cwd, else shallow clone for curl | bash)
REPO_ROOT=""
if [ -f "$0" ]; then
    SCRIPT_DIR=$(CDPATH='' cd -- "$(dirname -- "$0")" && pwd)
    CAND_ROOT=$(CDPATH='' cd -- "$SCRIPT_DIR/.." && pwd)
    if [ -f "$CAND_ROOT/Makefile" ] && [ -f "$CAND_ROOT/include/asmie/asmie.h" ]; then
        REPO_ROOT="$CAND_ROOT"
    fi
fi

if [ -z "$REPO_ROOT" ] && [ -f "./Makefile" ] && [ -f "./include/asmie/asmie.h" ]; then
    REPO_ROOT=$(pwd)
fi

if [ "$UNINSTALL" -eq 1 ] && [ -z "$REPO_ROOT" ]; then
    log_info "Uninstalling ASMIE from $PREFIX ..."
    rm -f -- \
        "$PREFIX/bin/asmie-cli" \
        "$PREFIX/lib/libasmie.a" \
        "$PREFIX/lib/libasmie.so" \
        "$PREFIX/lib/libasmie.so."* \
        "$PREFIX/lib/libasmie.dylib" \
        "$PREFIX/lib/libasmie.dll" \
        "$PREFIX/lib/pkgconfig/asmie.pc"
    rm -rf -- "$PREFIX/include/asmie" "$PREFIX/share/asmie"
    log_info "Uninstall complete."
    exit 0
fi

if [ -z "$REPO_ROOT" ]; then
    if ! command -v git >/dev/null 2>&1; then
        log_err "git is required for standalone install. Clone https://github.com/xonoxitron/asmie.git manually."
        exit 1
    fi
    TMP_CLONE=$(mktemp -d "${TMPDIR:-/tmp}/asmie-install.XXXXXX")
    log_info "Fetching ASMIE ($REPO_REF) from $REPO_URL ..."
    git clone --depth 1 --branch "$REPO_REF" "$REPO_URL" "$TMP_CLONE/asmie"
    REPO_ROOT="$TMP_CLONE/asmie"
fi

cd "$REPO_ROOT"

# Detect make tool (prefer gmake on BSD)
MAKE_BIN=""
if command -v gmake >/dev/null 2>&1; then
    MAKE_BIN="gmake"
elif command -v make >/dev/null 2>&1; then
    MAKE_BIN="make"
else
    log_err "GNU Make not found. Please install 'make' (e.g., build-essential / Xcode CLT)."
    exit 1
fi

if [ "$UNINSTALL" -eq 1 ]; then
    log_info "Uninstalling ASMIE from $PREFIX ..."
    "$MAKE_BIN" uninstall PREFIX="$PREFIX"
    log_info "Uninstall complete."
    exit 0
fi

# Detect OS, Arch & CPU count
OS_NAME=$(uname -s 2>/dev/null || echo Unknown)
ARCH_NAME=$(uname -m 2>/dev/null || echo unknown)

if [ -z "$JOBS" ]; then
    if command -v nproc >/dev/null 2>&1; then
        JOBS=$(nproc)
    elif command -v sysctl >/dev/null 2>&1; then
        JOBS=$(sysctl -n hw.ncpu 2>/dev/null || echo 2)
    else
        JOBS=2
    fi
fi

# Validate requested profile early with a helpful message
case "$PROFILE" in
    native|portable|sanitize|tsan|aarch64|armv7|cortex-m4|cortex-m4f|cortex-m0plus) ;;
    *)
        log_err "Unknown profile '$PROFILE'. Expected: native|portable|sanitize|tsan|aarch64|armv7|cortex-m4|cortex-m4f|cortex-m0plus"
        exit 1
        ;;
esac

# Detect C compiler for host profiles
CC_OVERRIDE=""
if [ "$PROFILE" = "native" ] || [ "$PROFILE" = "portable" ] || [ "$PROFILE" = "sanitize" ] || [ "$PROFILE" = "tsan" ]; then
    if [ -n "${CC:-}" ]; then
        CC_OVERRIDE="$CC"
    elif command -v gcc >/dev/null 2>&1; then
        CC_OVERRIDE="gcc"
    elif command -v clang >/dev/null 2>&1; then
        CC_OVERRIDE="clang"
    elif command -v cc >/dev/null 2>&1; then
        CC_OVERRIDE="cc"
    else
        log_err "No C99 compiler found (gcc / clang / cc). Install build tools first."
        exit 1
    fi
fi

log_info "Host      : $OS_NAME ($ARCH_NAME), $JOBS job(s)"
log_info "Profile   : $PROFILE"
log_info "Prefix    : $PREFIX"
if [ -n "$CC_OVERRIDE" ]; then
    log_info "Compiler  : $CC_OVERRIDE"
fi

# 1. Build static lib, shared lib, and CLI
log_info "Building ASMIE ($PROFILE)..."
if [ -n "$CC_OVERRIDE" ]; then
    "$MAKE_BIN" -j"$JOBS" PROFILE="$PROFILE" CC="$CC_OVERRIDE" all
else
    "$MAKE_BIN" -j"$JOBS" PROFILE="$PROFILE" all
fi

# 2. Run self-check test suite on host-executable profiles
if [ "$SKIP_TESTS" -eq 0 ]; then
    case "$PROFILE" in
        native|sanitize|tsan)
            log_info "Running self-check test suite (make PROFILE=$PROFILE test)..."
            if [ -n "$CC_OVERRIDE" ]; then
                "$MAKE_BIN" -j"$JOBS" PROFILE="$PROFILE" CC="$CC_OVERRIDE" test
            else
                "$MAKE_BIN" -j"$JOBS" PROFILE="$PROFILE" test
            fi
            ;;
        *)
            log_info "Skipping host test execution for cross/freestanding profile '$PROFILE'."
            ;;
    esac
fi

# 3. Install to PREFIX
log_info "Installing ASMIE to $PREFIX ..."
if [ -n "$CC_OVERRIDE" ]; then
    "$MAKE_BIN" PROFILE="$PROFILE" CC="$CC_OVERRIDE" PREFIX="$PREFIX" install
else
    "$MAKE_BIN" PROFILE="$PROFILE" PREFIX="$PREFIX" install
fi

# 4. Optional live demo
if [ "$RUN_DEMO" -eq 1 ] && [ "$PROFILE" = "native" ]; then
    log_info "Running live micro-LLM showcase (make demo)..."
    if [ -n "$CC_OVERRIDE" ]; then
        "$MAKE_BIN" CC="$CC_OVERRIDE" demo
    else
        "$MAKE_BIN" demo
    fi
fi

# 5. Print crisp post-install DX guidance
log_info "Installation verified!"
printf '\n'
printf '  Installed artifacts:\n'
if [ -x "$PREFIX/bin/asmie-cli" ]; then
    printf '    CLI     : %s/bin/asmie-cli\n' "$PREFIX"
fi
printf '    Headers : %s/include/asmie/asmie.h\n' "$PREFIX"
printf '    Static  : %s/lib/libasmie.a\n' "$PREFIX"
for ext in so dylib dll; do
    if [ -f "$PREFIX/lib/libasmie.$ext" ]; then
        printf '    Shared  : %s/lib/libasmie.%s\n' "$PREFIX" "$ext"
    fi
done
printf '    PkgCfg  : %s/lib/pkgconfig/asmie.pc\n' "$PREFIX"
if [ -f "$PREFIX/share/asmie/asmie_sidecar.py" ]; then
    printf '    Sidecar : %s/share/asmie/asmie_sidecar.py\n' "$PREFIX"
fi

case ":$PATH:" in
    *":$PREFIX/bin:"*) ;;
    *)
        printf '\n  Add ASMIE CLI to your shell PATH:\n'
        printf '    export PATH="%s/bin:%s"\n' "$PREFIX" "\$PATH"
        ;;
esac

printf '\n  Quick verification commands:\n'
printf '    "%s/bin/asmie-cli" --info\n' "$PREFIX"
printf '    pkg-config --cflags --libs "%s/lib/pkgconfig/asmie.pc"\n' "$PREFIX"
