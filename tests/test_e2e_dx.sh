#!/usr/bin/env bash
# ASMIE - End-to-End Developer Experience (DX), CLI, Converter, Bindings & Installer Test Suite
# Verifies:
#   1. asmie-cli valid flows across ALL 5 formats + all flags + speculative + export
#   2. asmie-cli graceful non-zero error handling on invalid flags/files/values
#   3. tools/convert_to_asmie.py across ALL 4 external formats x ALL 5 target dtypes + --emit-c-header
#   4. bindings/python/asmie.py live ctypes execution against libasmie.so
#   5. bindings/cpp/asmie.hpp strict C++17 compile + link + live execution
#   6. scripts/install.sh (syntax + isolated prefix install + pkg-config C99 build/run + uninstall)

set -euo pipefail

ROOT_DIR="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT_DIR"

TMPDIR_DX="$(mktemp -d /tmp/asmie_e2e_dx_XXXXXX)"
trap 'rm -rf "$TMPDIR_DX"' EXIT

CLI="$ROOT_DIR/build/native/asmie-cli"
SHLIB="$ROOT_DIR/build/native/libasmie.so"
STLIB="$ROOT_DIR/build/native/libasmie.a"

echo "=== ASMIE End-to-End DX, CLI, Converter, Bindings & Installer Suite ==="

if [ ! -x "$CLI" ] || [ ! -f "$SHLIB" ] || [ ! -f "$STLIB" ]; then
    echo "  [BUILD] Building native targets..."
    make PROFILE=native all >/dev/null
fi

# ----------------------------------------------------------------------------
# 1. Generate 5-format test suite
# ----------------------------------------------------------------------------
MODELS="$TMPDIR_DX/models"
mkdir -p "$MODELS"
python3 tools/gen_test_models.py --out-dir "$MODELS" >/dev/null

# ----------------------------------------------------------------------------
# 2. asmie-cli valid flags across ALL 5 formats & features
# ----------------------------------------------------------------------------
echo "  [1/6] Testing asmie-cli valid workflows (all 5 formats, ISAs, KV dtypes, speculative, export)..."
"$CLI" --version >/dev/null
"$CLI" --help >/dev/null 2>&1
"$CLI" --info | grep -q "ASMIE"

REF_OUT="$("$CLI" --model "$MODELS/tiny_llama_f32.asmie" --prompt "Hi" --max-tokens 12 --temp 0 --seed 42 2>/dev/null)"
for f in \
    "$MODELS/tiny_llama.gguf" \
    "$MODELS/tiny_llama.safetensors" \
    "$MODELS/tiny_llama.onnx" \
    "$MODELS/tiny_llama.bin"
do
    OUT="$("$CLI" --model "$f" --prompt "Hi" --max-tokens 12 --temp 0 --seed 42 2>/dev/null)"
    if [ "$OUT" != "$REF_OUT" ]; then
        echo "  [FAIL] CLI output mismatch for $(basename "$f"): got '$OUT' expected '$REF_OUT'"
        exit 1
    fi
done

for isa in auto portable sse2 avx2; do
    "$CLI" --model "$MODELS/tiny_llama_q4_0.asmie" --isa "$isa" --prompt "Hi" --max-tokens 8 --temp 0 >/dev/null 2>&1
done
for kv in f32 f16 i8 q8_0 q4_0; do
    "$CLI" --model "$MODELS/tiny_llama_f32.asmie" --kv-dtype "$kv" --prompt "Hi" --max-tokens 8 --temp 0 >/dev/null 2>&1
done
"$CLI" --model "$MODELS/tiny_llama_f32.asmie" --kv-dtype i8 --sink-len 4 --ring-cap 16 --prompt "Hello ASMIE" --max-tokens 20 --temp 0 >/dev/null 2>&1
"$CLI" --model "$MODELS/tiny_llama_f32.asmie" --threads 4 --top-k 16 --top-p 0.9 --min-p 0.05 --repeat-penalty 1.2 --temp 0.8 --seed 7 --prompt "Hi" --max-tokens 8 >/dev/null 2>&1
"$CLI" --model "$MODELS/tiny_llama_f32.asmie" --speculative ngram --prompt "Hello ASMIE" --max-tokens 12 --temp 0 >/dev/null 2>&1
"$CLI" --model "$MODELS/tiny_llama_f32.asmie" --speculative layerskip --prompt "Hello ASMIE" --max-tokens 12 --temp 0 >/dev/null 2>&1
"$CLI" --model "$MODELS/tiny_llama_f32.asmie" --speculative draft --draft-model "$MODELS/tiny_llama_q4_0.asmie" --prompt "Hi" --max-tokens 12 --temp 0 --seed 42 2>/dev/null | grep -Fqx "$REF_OUT"
"$CLI" --model "$MODELS/tiny_llama_f32.asmie" --no-mmap --stream --prompt "Hi" --max-tokens 12 --temp 0 --seed 42 2>/dev/null | grep -Fqx "$REF_OUT"
"$CLI" --model "$MODELS/tiny_llama.gguf" --export-asmie "$TMPDIR_DX/cli_exp.asmie" --max-tokens 4 --temp 0 >/dev/null 2>&1
"$CLI" --model "$TMPDIR_DX/cli_exp.asmie" --info >/dev/null

# ----------------------------------------------------------------------------
# 3. asmie-cli invalid-input error paths (must exit non-zero cleanly, no crash)
# ----------------------------------------------------------------------------
echo "  [2/6] Testing asmie-cli invalid flags & error handling..."
expect_fail() {
    set +e
    "$@" >/dev/null 2>&1
    local rc=$?
    set -e
    if [ "$rc" -eq 0 ] || [ "$rc" -ge 128 ]; then
        echo "  [FAIL] Expected clean non-zero exit (1..127), got $rc for: $*"
        exit 1
    fi
}
printf 'NOT_A_VALID_MODEL' > "$TMPDIR_DX/corrupt.asmie"
expect_fail "$CLI"
expect_fail "$CLI" --model "$TMPDIR_DX/does_not_exist.gguf"
expect_fail "$CLI" --model "$TMPDIR_DX/corrupt.asmie" --prompt "Hi"
expect_fail "$CLI" --bogus-flag
expect_fail "$CLI" --model "$MODELS/tiny_llama_f32.asmie" --isa bogus_isa
expect_fail "$CLI" --model "$MODELS/tiny_llama_f32.asmie" --kv-dtype bogus_kv
expect_fail "$CLI" --model "$MODELS/tiny_llama_f32.asmie" --speculative bogus_spec
expect_fail "$CLI" --model "$MODELS/tiny_llama_f32.asmie" --temp -1.0

# ----------------------------------------------------------------------------
# 4. tools/convert_to_asmie.py across ALL 4 external formats x ALL 5 target dtypes + C header
# ----------------------------------------------------------------------------
echo "  [3/6] Testing tools/convert_to_asmie.py (4 formats x 5 quants + --emit-c-header)..."
CONV="$TMPDIR_DX/conv"
mkdir -p "$CONV"
for src in "$MODELS/tiny_llama.gguf" "$MODELS/tiny_llama.safetensors" "$MODELS/tiny_llama.onnx" "$MODELS/tiny_llama.bin"; do
    base="$(basename "$src" | tr '.' '_')"
    python3 tools/convert_to_asmie.py "$src" -o "$CONV/${base}_f32.asmie" --dtype f32 >/dev/null
    OUT="$("$CLI" --model "$CONV/${base}_f32.asmie" --prompt "Hi" --max-tokens 12 --temp 0 --seed 42 2>/dev/null)"
    if [ "$OUT" != "$REF_OUT" ]; then
        echo "  [FAIL] Converted f32 .asmie from $src diverged: '$OUT' vs '$REF_OUT'"
        exit 1
    fi
done
for dt in f32 f16 q8_0 q4_0; do
    python3 tools/convert_to_asmie.py "$MODELS/tiny_llama.gguf" -o "$CONV/gguf_${dt}.asmie" --dtype "$dt" >/dev/null
    "$CLI" --model "$CONV/gguf_${dt}.asmie" --prompt "Hi" --max-tokens 6 --temp 0 >/dev/null 2>&1
done
python3 tools/convert_to_asmie.py "$MODELS/bitnet_tq1_58.asmie" -o "$CONV/bitnet_rt.asmie" --dtype tq1_58 --emit-c-header "$CONV/bitnet_rt.h" --c-symbol asmie_test_blob >/dev/null
"$CLI" --model "$CONV/bitnet_rt.asmie" --prompt "Hi" --max-tokens 6 --temp 0 >/dev/null 2>&1
cat > "$CONV/chk_hdr.c" <<'EOF'
#include <stddef.h>
#include "bitnet_rt.h"
size_t chk_hdr_sz(void) { return sizeof(asmie_test_blob); }
EOF
gcc -std=c99 -Wall -Wextra -Werror -pedantic -I"$CONV" -c "$CONV/chk_hdr.c" -o "$CONV/chk_hdr.o"

# ----------------------------------------------------------------------------
# 5. Python ctypes binding live test
# ----------------------------------------------------------------------------
echo "  [4/6] Testing bindings/python/asmie.py live against libasmie.so..."
ASMIE_LIB_PATH="$SHLIB" python3 - "$MODELS" "$TMPDIR_DX" <<'PY'
import os, sys
sys.path.insert(0, "bindings/python")
import asmie

models_dir, tmp_dir = sys.argv[1], sys.argv[2]
ci = asmie.cpu_info()
assert ci.num_cores >= 1 and len(ci.arch_name) > 0

ref_tokens = None
for fname in ["tiny_llama_f32.asmie", "tiny_llama.gguf", "tiny_llama.safetensors",
              "tiny_llama.onnx", "tiny_llama.bin"]:
    path = os.path.join(models_dir, fname)
    with asmie.AsmieModel(path) as m:
        with asmie.AsmieContext(m, max_seq_len=32, threads=1) as ctx:
            toks = ctx.generate_tokens([1, 2, 3], max_tokens=6, temperature=0.0)
            assert len(toks) == 6
            if ref_tokens is None:
                ref_tokens = toks
            else:
                assert toks == ref_tokens, f"Python binding mismatch for {fname}: {toks} vs {ref_tokens}"
            ctx.reset_kv()
            chunks = []
            streamed = ctx.generate("Hi", max_tokens=6, temperature=0.0,
                                    on_token=lambda tid, piece: chunks.append(piece) or True)
            assert isinstance(streamed, str) and "".join(chunks) == streamed
        if fname == "tiny_llama.gguf":
            exp = os.path.join(tmp_dir, "py_exp.asmie")
            m.export_asmie(exp)
            assert os.path.isfile(exp) and os.path.getsize(exp) > 64
            with open(exp, "rb") as f:
                raw = f.read()
            with asmie.AsmieModel.from_bytes(raw) as mx:
                cfg = mx.config
                assert cfg.vocab_size > 0 and cfg.n_layers > 0
                ids = mx.tokenize("Hi", add_bos=False)
                assert len(ids) >= 1 and isinstance(mx.detokenize(ids[0]), str)
                with asmie.AsmieContext(mx, max_seq_len=32, threads=1) as cx:
                    assert cx.generate_tokens([1, 2, 3], max_tokens=6, temperature=0.0) == ref_tokens
print("    Python ctypes 5-format + from_bytes XIP + tokenize + streaming + export verified!")
PY

# ----------------------------------------------------------------------------
# 6. C++17 RAII binding live compile + link + run
# ----------------------------------------------------------------------------
echo "  [5/6] Testing bindings/cpp/asmie.hpp (g++ -std=c++17 -Werror -pedantic + live exec)..."
cat > "$TMPDIR_DX/test_cpp.cpp" <<'EOF'
#include <iostream>
#include <string>
#include <string_view>
#include "asmie.hpp"

int main(int argc, char **argv) {
    if (argc < 2) return 2;
    auto ci = asmie::cpu_info();
    if (ci.num_cores < 1) return 3;
    auto model = asmie::Model::load_file(argv[1]);
    asmie::ContextParams cp;
    cp.max_seq_len(32).n_threads(1).kv_dtype(ASMIE_DTYPE_I8).speculative_mode(ASMIE_SPEC_NGRAM, 4);
    auto ctx = asmie::Context::create(model, cp);
    std::string streamed;
    auto out = ctx.generate_text(
        "Hi",
        asmie::GenParams{}.max_new_tokens(8).temperature(0.0f),
        [&](int32_t, std::string_view piece) {
            streamed.append(piece.data(), piece.size());
            return true;
        });
    std::cout << "    C++17 RAII live generated " << out.size() << " bytes on " << ci.arch_name << "\n";
    return (out.empty() || out != streamed) ? 4 : 0;
}
EOF
g++ -std=c++17 -O2 -Wall -Wextra -Werror -pedantic -Wshadow -Iinclude -Ibindings/cpp \
    "$TMPDIR_DX/test_cpp.cpp" "$STLIB" -lm -lpthread -o "$TMPDIR_DX/test_cpp"
g++ -std=c++20 -O2 -Wall -Wextra -Werror -pedantic -Wshadow -Iinclude -Ibindings/cpp \
    -c "$TMPDIR_DX/test_cpp.cpp" -o "$TMPDIR_DX/test_cpp20.o"
"$TMPDIR_DX/test_cpp" "$MODELS/tiny_llama.gguf"

# ----------------------------------------------------------------------------
# 7. scripts/install.sh + pkg-config consumer build + uninstall (spaces-safe PREFIX!)
# ----------------------------------------------------------------------------
echo "  [6/6] Testing scripts/install.sh + pkg-config C99 consumer compile/run + uninstall..."
sh -n scripts/install.sh
bash -n scripts/install.sh
PREFIX_TEST="$TMPDIR_DX/prefix with spaces"
bash scripts/install.sh --prefix "$PREFIX_TEST" --skip-tests >/dev/null
test -x "$PREFIX_TEST/bin/asmie-cli"
test -f "$PREFIX_TEST/lib/libasmie.a"
test -f "$PREFIX_TEST/lib/libasmie.so"
test -f "$PREFIX_TEST/lib/pkgconfig/asmie.pc"
"$PREFIX_TEST/bin/asmie-cli" --info >/dev/null

cat > "$TMPDIR_DX/consumer.c" <<'EOF'
#include <stdio.h>
#include "asmie/asmie.h"
int main(void) {
    asmie_cpu_info_t ci;
    asmie_cpu_get_info(&ci);
    printf("    pkg-config consumer linked OK: %s (%u cores)\n", ci.arch_name, ci.num_cores);
    return (ci.num_cores >= 1U) ? 0 : 1;
}
EOF
# Use eval to respect quoted paths returned by pkg-config when PREFIX contains spaces
PC_CFLAGS="$(PKG_CONFIG_PATH="$PREFIX_TEST/lib/pkgconfig" pkg-config --cflags asmie)"
PC_LIBS="$(PKG_CONFIG_PATH="$PREFIX_TEST/lib/pkgconfig" pkg-config --libs asmie)"
eval "gcc -std=c99 -Wall -Wextra -Werror -pedantic $PC_CFLAGS \"\$TMPDIR_DX/consumer.c\" $PC_LIBS -Wl,-rpath,\"\$PREFIX_TEST/lib\" -o \"\$TMPDIR_DX/consumer\""
"$TMPDIR_DX/consumer"

bash scripts/install.sh --uninstall --prefix "$PREFIX_TEST" >/dev/null
if [ -e "$PREFIX_TEST/bin/asmie-cli" ] || [ -e "$PREFIX_TEST/lib/libasmie.so" ]; then
    echo "  [FAIL] make uninstall left files behind in $PREFIX_TEST"
    exit 1
fi

echo "=== test_e2e_dx.sh: ALL 6 E2E DX GATES PASSED! ==="
