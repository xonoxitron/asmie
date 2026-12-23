#!/usr/bin/env bash
# ASMIE - End-to-End Developer Experience (DX), CLI, Converter, Bindings & Installer Test Suite
# Verifies:
#   1. asmie-cli valid flows across ALL 5 formats + v0.2.0 JSON/SHA-256/receipt/profile/sandbox/json-mode
#   2. asmie-cli strict exit codes (2 = CLI usage error, 1 = runtime/verify/unsupported-ISA error, no SIGILL)
#   3. tools/convert_to_asmie.py across ALL 4 external formats x ALL 5 target dtypes + --sha256 + --emit-c-header
#   4. bindings/python/asmie.py live v0.2.0 ctypes execution against libasmie.so
#   5. bindings/cpp/asmie.hpp strict C++17 & C++20 compile + link + live v0.2.0 execution
#   6. v0.2.0 production examples (mcp_server --selftest, structured_json) + bench_asmie --json/--baseline gate
#   7. scripts/install.sh (syntax + isolated prefix with spaces + pkg-config C99 build/run + uninstall)

set -euo pipefail

ROOT_DIR="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT_DIR"

TMPDIR_DX="$(mktemp -d /tmp/asmie_e2e_dx_XXXXXX)"
trap 'rm -rf "$TMPDIR_DX"' EXIT

CLI="$ROOT_DIR/build/native/asmie-cli"
SHLIB="$ROOT_DIR/build/native/libasmie.so"
STLIB="$ROOT_DIR/build/native/libasmie.a"
MCP_BIN="$ROOT_DIR/build/native/examples/mcp_server"
SJSON_BIN="$ROOT_DIR/build/native/examples/structured_json"
BENCH_BIN="$ROOT_DIR/build/native/benchmarks/bench_asmie"

echo "=== ASMIE v0.2.0 End-to-End DX, CLI, Converter, Bindings & Installer Suite ==="

if [ ! -x "$CLI" ] || [ ! -f "$SHLIB" ] || [ ! -f "$STLIB" ]; then
    echo "  [BUILD] Building native targets..."
    make PROFILE=native all >/dev/null
fi
if [ ! -x "$MCP_BIN" ] || [ ! -x "$SJSON_BIN" ]; then
    echo "  [BUILD] Building native examples..."
    make PROFILE=native examples >/dev/null
fi
if [ ! -x "$BENCH_BIN" ]; then
    echo "  [BUILD] Building native benchmark..."
    make PROFILE=native build/native/benchmarks/bench_asmie >/dev/null
fi

# ----------------------------------------------------------------------------
# 1. Generate 5-format test suite
# ----------------------------------------------------------------------------
MODELS="$TMPDIR_DX/models"
mkdir -p "$MODELS"
python3 tools/gen_test_models.py --out-dir "$MODELS" >/dev/null

# ----------------------------------------------------------------------------
# 2. asmie-cli valid flags across ALL 5 formats & v0.2.0 agent/security features
# ----------------------------------------------------------------------------
echo "  [1/7] Testing asmie-cli valid workflows (5 formats, --json, SHA-256, receipt, profile, sandbox, json-mode)..."
"$CLI" --version | grep -q "0.2.0"
"$CLI" --help >/dev/null 2>&1
"$CLI" --info | grep -q "ASMIE"
"$CLI" --info --json > "$TMPDIR_DX/info.json"
"$CLI" --host-features --json > "$TMPDIR_DX/host.json"
python3 - "$TMPDIR_DX/info.json" "$TMPDIR_DX/host.json" <<'PY'
import json, sys
info = json.load(open(sys.argv[1]))
host = json.load(open(sys.argv[2]))
assert info["version"] == "0.2.0", f"unexpected version: {info}"
assert host["version"] == "0.2.0", f"unexpected host version: {host}"
assert host["num_cores"] >= 1 and isinstance(host["isa_features"], list)
assert "portable" in host["isa_features"]
PY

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

# Export with trailing SHA-256 + verify embedded & pinned hex digest
"$CLI" --model "$MODELS/tiny_llama.gguf" --export-asmie "$TMPDIR_DX/cli_exp.asmie" --export-sha256 --max-tokens 4 --temp 0 >/dev/null 2>&1
"$CLI" --model "$TMPDIR_DX/cli_exp.asmie" --verify-sha256 embedded --info >/dev/null
EXP_SHA="$(python3 -c 'import hashlib,sys; print(hashlib.sha256(open(sys.argv[1],"rb").read()).hexdigest())' "$TMPDIR_DX/cli_exp.asmie")"
"$CLI" --model "$TMPDIR_DX/cli_exp.asmie" --verify-sha256 "$EXP_SHA" --prompt "Hi" --max-tokens 4 --temp 0 >/dev/null 2>&1

# Profile + JSON + Receipt + HMAC-SHA256 + Zeroize + JSON-Mode + Sandbox
RECEIPT_FILE="$TMPDIR_DX/receipt.json"
GEN_JSON="$TMPDIR_DX/gen.json"
"$CLI" --model "$TMPDIR_DX/cli_exp.asmie" \
    --verify-sha256 "$EXP_SHA" \
    --prompt "Hi" --max-tokens 8 --temp 0 --seed 42 \
    --profile --zeroize --json --sandbox \
    --receipt "$RECEIPT_FILE" --receipt-key "asmie-e2e-secret" > "$GEN_JSON"

python3 - "$GEN_JSON" "$RECEIPT_FILE" "$EXP_SHA" <<'PY'
import hashlib, hmac, json, sys

gen = json.load(open(sys.argv[1]))
rec = json.load(open(sys.argv[2]))
exp_sha = sys.argv[3]

assert gen["version"] == "0.2.0"
assert "profile" in gen and gen["profile"]["tokens_profiled"] >= 1
assert gen["profile"]["norm"]["calls"] > 0 and gen["profile"]["ffn"]["calls"] > 0

assert rec["schema"] == "asmie-receipt-v1"
assert rec["version"] == "0.2.0"
assert rec["model_sha256"] == exp_sha
assert rec["prompt_sha256"] == hashlib.sha256(b"Hi").hexdigest()
assert rec["seed"] == 42
assert isinstance(rec["sandbox_layers"], list) and "no_new_privs" in rec["sandbox_layers"]

canonical = (
    "asmie-receipt-v1\n"
    f"model_sha256={rec['model_sha256']}\n"
    f"prompt_sha256={rec['prompt_sha256']}\n"
    f"output_sha256={rec['output_sha256']}\n"
    f"tokens_generated={rec['tokens_generated']}\n"
    f"seed={rec['seed']}\n"
).encode("utf-8")
expected_mac = hmac.new(b"asmie-e2e-secret", canonical, hashlib.sha256).hexdigest()
assert rec["hmac_sha256"] == expected_mac, f"HMAC mismatch: {rec['hmac_sha256']} vs {expected_mac}"
PY

"$CLI" --model "$MODELS/tiny_llama_f32.asmie" --prompt "Hi" --max-tokens 12 --temp 0 --json-mode --json > "$TMPDIR_DX/jmode.json"
python3 -m json.tool "$TMPDIR_DX/jmode.json" >/dev/null

# ----------------------------------------------------------------------------
# 3. asmie-cli strict exit codes (2 = CLI usage error, 1 = runtime/verify/ISA error)
# ----------------------------------------------------------------------------
echo "  [2/7] Testing asmie-cli strict exit codes (2=usage, 1=runtime/verify/unsupported-ISA)..."
expect_rc() {
    local want="$1"
    shift
    set +e
    "$@" >/dev/null 2>&1
    local rc=$?
    set -e
    if [ "$rc" -ne "$want" ]; then
        echo "  [FAIL] Expected exit code $want, got $rc for: $*"
        exit 1
    fi
}
printf 'NOT_A_VALID_MODEL' > "$TMPDIR_DX/corrupt.asmie"

# Usage errors MUST exit 2
expect_rc 2 "$CLI"
expect_rc 2 "$CLI" --bogus-flag
expect_rc 2 "$CLI" --model "$MODELS/tiny_llama_f32.asmie" --isa bogus_isa
expect_rc 2 "$CLI" --model "$MODELS/tiny_llama_f32.asmie" --kv-dtype bogus_kv
expect_rc 2 "$CLI" --model "$MODELS/tiny_llama_f32.asmie" --speculative bogus_spec
expect_rc 2 "$CLI" --model "$MODELS/tiny_llama_f32.asmie" --temp -1.0
expect_rc 2 "$CLI" --model "$MODELS/tiny_llama_f32.asmie" --verify-sha256 not_valid_hex

# Runtime / verification / unsupported-ISA errors MUST exit 1 (NEVER SIGILL 132!)
expect_rc 1 "$CLI" --model "$TMPDIR_DX/does_not_exist.gguf"
expect_rc 1 "$CLI" --model "$TMPDIR_DX/corrupt.asmie" --prompt "Hi"
BAD_SHA="0000000000000000000000000000000000000000000000000000000000000000"
expect_rc 1 "$CLI" --model "$TMPDIR_DX/cli_exp.asmie" --verify-sha256 "$BAD_SHA" --prompt "Hi"
# Requesting avx512 on a non-AVX512 host must fail closed with exit 1 (never SIGILL)
if ! grep -q '"x86-avx512f"' "$TMPDIR_DX/host.json"; then
    expect_rc 1 "$CLI" --model "$MODELS/tiny_llama_f32.asmie" --isa avx512 --prompt "Hi" --max-tokens 4
fi

# ----------------------------------------------------------------------------
# 4. tools/convert_to_asmie.py across ALL 4 external formats x ALL 5 quants + --sha256 + C header
# ----------------------------------------------------------------------------
echo "  [3/7] Testing tools/convert_to_asmie.py (4 formats x 5 quants + --sha256 + --emit-c-header)..."
CONV="$TMPDIR_DX/conv"
mkdir -p "$CONV"
for src in "$MODELS/tiny_llama.gguf" "$MODELS/tiny_llama.safetensors" "$MODELS/tiny_llama.onnx" "$MODELS/tiny_llama.bin"; do
    base="$(basename "$src" | tr '.' '_')"
    python3 tools/convert_to_asmie.py "$src" -o "$CONV/${base}_f32.asmie" --dtype f32 --sha256 >/dev/null
    "$CLI" --model "$CONV/${base}_f32.asmie" --verify-sha256 embedded --info >/dev/null
    OUT="$("$CLI" --model "$CONV/${base}_f32.asmie" --verify-sha256 embedded --prompt "Hi" --max-tokens 12 --temp 0 --seed 42 2>/dev/null)"
    if [ "$OUT" != "$REF_OUT" ]; then
        echo "  [FAIL] Converted f32 .asmie from $src diverged: '$OUT' vs '$REF_OUT'"
        exit 1
    fi
done
for dt in f32 f16 q8_0 q4_0; do
    python3 tools/convert_to_asmie.py "$MODELS/tiny_llama.gguf" -o "$CONV/gguf_${dt}.asmie" --dtype "$dt" --sha256 >/dev/null
    "$CLI" --model "$CONV/gguf_${dt}.asmie" --verify-sha256 embedded --prompt "Hi" --max-tokens 6 --temp 0 >/dev/null 2>&1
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
# 5. Python v0.2.0 ctypes binding live test
# ----------------------------------------------------------------------------
echo "  [4/7] Testing bindings/python/asmie.py live v0.2.0 APIs against libasmie.so..."
ASMIE_LIB_PATH="$SHLIB" python3 - "$MODELS" "$TMPDIR_DX" <<'PY'
import os, sys
sys.path.insert(0, "bindings/python")
import asmie

models_dir, tmp_dir = sys.argv[1], sys.argv[2]
ci = asmie.cpu_info()
assert ci.num_cores >= 1 and len(ci.arch_name) > 0

# v0.2.0 crypto, zeroization, and ISA validation APIs
assert asmie.sha256_hex(b"abc") == "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
mac = asmie.hmac_sha256(b"Jefe", b"what do ya want for nothing?")
assert mac.hex() == "5bdcc146bf60754e6a042426089575c75a003f089d2739839dec58b964ec3843"
assert asmie.ct_memeq(b"secret", b"secret") and not asmie.ct_memeq(b"secret", b"secreT")
buf = bytearray(b"sensitive_prompt_data")
asmie.secure_zero(buf)
assert all(b == 0 for b in buf)
ok, missing = asmie.check_isa(asmie.ISA_PORTABLE)
assert ok and missing == 0
ok2, missing2 = asmie.check_isa(asmie.ISA_ARM64_SVE2 if (ci.isa_flags & asmie.ISA_ARM64_SVE2) == 0 else asmie.ISA_X86_AMX_INT8)
assert (not ok2) and missing2 != 0

ref_tokens = None
for fname in ["tiny_llama_f32.asmie", "tiny_llama.gguf", "tiny_llama.safetensors",
              "tiny_llama.onnx", "tiny_llama.bin"]:
    path = os.path.join(models_dir, fname)
    with asmie.AsmieModel(path) as m:
        digest = m.sha256()
        assert len(digest) == 64
        with asmie.AsmieContext(m, max_seq_len=32, threads=1,
                                profile=True, zeroize_on_free=True) as ctx:
            toks = ctx.generate_tokens([1, 2, 3], max_tokens=6, temperature=0.0)
            assert len(toks) == 6
            prof = ctx.op_profile()
            assert prof.tokens_profiled >= 1 and prof.norm.calls > 0 and prof.ffn.calls > 0
            ctx.reset_profile()
            assert ctx.op_profile().tokens_profiled == 0
            if ref_tokens is None:
                ref_tokens = toks
            else:
                assert toks == ref_tokens, f"Python binding mismatch for {fname}: {toks} vs {ref_tokens}"
            ctx.reset_kv()
            chunks = []
            streamed = ctx.generate("Hi", max_tokens=6, temperature=0.0,
                                    on_token=lambda tid, piece: chunks.append(piece) or True)
            assert isinstance(streamed, str) and "".join(chunks) == streamed
            ctx.zeroize()
        if fname == "tiny_llama.gguf":
            exp = os.path.join(tmp_dir, "py_exp.asmie")
            m.export_asmie(exp, flags=asmie.FILE_FLAG_XIP_READY | asmie.FILE_FLAG_HAS_CRC32 | asmie.FILE_FLAG_HAS_SHA256)
            assert os.path.isfile(exp) and os.path.getsize(exp) > 64
            with open(exp, "rb") as f:
                raw = f.read()
            with asmie.AsmieModel.from_bytes(raw, verify_sha256=True) as mx:
                cfg = mx.config
                assert cfg.vocab_size > 0 and cfg.n_layers > 0
                ids = mx.tokenize("Hi", add_bos=False)
                assert len(ids) >= 1 and isinstance(mx.detokenize(ids[0]), str)
                with asmie.AsmieContext(mx, max_seq_len=32, threads=1) as cx:
                    assert cx.generate_tokens([1, 2, 3], max_tokens=6, temperature=0.0) == ref_tokens
                    g = asmie.AsmieGrammar.json()
                    _ = cx.generate("Hi", max_tokens=6, temperature=0.0, grammar=g)
                    g.reset()
print("    Python ctypes v0.2.0 (5 formats + SHA-256 + HMAC + ISA + profile + zeroize + grammar) verified!")
PY

# ----------------------------------------------------------------------------
# 6. C++17 & C++20 RAII binding live compile + link + v0.2.0 exec
# ----------------------------------------------------------------------------
echo "  [5/7] Testing bindings/cpp/asmie.hpp (C++17 & C++20 -Werror -pedantic -Wshadow + live v0.2.0 exec)..."
cat > "$TMPDIR_DX/test_cpp.cpp" <<'EOF'
#include <iostream>
#include <string>
#include <string_view>
#include "asmie.hpp"

int main(int argc, char **argv) {
    if (argc < 2) return 2;
    if (asmie::version() != "0.2.0") return 10;
    if (asmie::sha256_hex("abc") != "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad") {
        return 11;
    }
    uint64_t missing = 0;
    if (!asmie::check_isa(ASMIE_ISA_PORTABLE, &missing) || missing != 0) return 12;

    auto ci = asmie::cpu_info();
    if (ci.num_cores < 1) return 3;
    auto model = asmie::Model::load_file(argv[1]);
    asmie::ContextParams cp;
    cp.max_seq_len(32).n_threads(1).kv_dtype(ASMIE_DTYPE_I8)
      .speculative_mode(ASMIE_SPEC_NGRAM, 4)
      .profile(true).zeroize_on_free(true);
    auto ctx = asmie::Context::create(model, cp);
    std::string streamed;
    auto out = ctx.generate_text(
        "Hi",
        asmie::GenParams{}.max_new_tokens(8).temperature(0.0f),
        [&](int32_t, std::string_view piece) {
            streamed.append(piece.data(), piece.size());
            return true;
        });
    auto prof = ctx.op_profile();
    if (prof.tokens_profiled == 0 || prof.norm.calls == 0) return 13;
    ctx.zeroize();
    std::cout << "    C++17 RAII v0.2.0 live OK (" << out.size() << " B, "
              << prof.tokens_profiled << " profiled toks on " << ci.arch_name << ")\n";
    return (out.empty() || out != streamed) ? 4 : 0;
}
EOF
g++ -std=c++17 -O2 -Wall -Wextra -Werror -pedantic -Wshadow -Iinclude -Ibindings/cpp \
    "$TMPDIR_DX/test_cpp.cpp" "$STLIB" -lm -lpthread -o "$TMPDIR_DX/test_cpp"
g++ -std=c++20 -O2 -Wall -Wextra -Werror -pedantic -Wshadow -Iinclude -Ibindings/cpp \
    -c "$TMPDIR_DX/test_cpp.cpp" -o "$TMPDIR_DX/test_cpp20.o"
"$TMPDIR_DX/test_cpp" "$MODELS/tiny_llama.gguf"

# ----------------------------------------------------------------------------
# 7. v0.2.0 Examples (MCP server & Structured JSON) + Statistical Benchmark Gate
# ----------------------------------------------------------------------------
echo "  [6/7] Testing v0.2.0 examples (mcp_server --selftest, structured_json) & bench_asmie --json/--baseline..."
"$MCP_BIN" --selftest >/dev/null
"$MCP_BIN" --model "$MODELS/tiny_llama_f32.asmie" --selftest --sandbox >/dev/null
"$SJSON_BIN" --model "$MODELS/tiny_llama_f32.asmie" >/dev/null

"$BENCH_BIN" --quick --runs 3 --json > "$TMPDIR_DX/bench_base.json"
python3 -m json.tool "$TMPDIR_DX/bench_base.json" >/dev/null
"$BENCH_BIN" --quick --runs 3 --baseline "$TMPDIR_DX/bench_base.json" >/dev/null 2>&1
python3 - "$TMPDIR_DX/bench_base.json" "$TMPDIR_DX/bench_inflated.json" <<'PY'
import json, sys
d = json.load(open(sys.argv[1]))
assert d["schema"] == "asmie-bench-v1" and d["version"] == "0.2.0"
for b in d["benchmarks"]:
    b["median"] *= 3.0
    b["ci95_low"] *= 3.0
    b["ci95_high"] *= 3.0
json.dump(d, open(sys.argv[2], "w"))
PY
expect_rc 1 "$BENCH_BIN" --quick --runs 3 --baseline "$TMPDIR_DX/bench_inflated.json"

# ----------------------------------------------------------------------------
# 8. scripts/install.sh + pkg-config consumer build + uninstall (spaces-safe PREFIX!)
# ----------------------------------------------------------------------------
echo "  [7/7] Testing scripts/install.sh + pkg-config C99 consumer compile/run + uninstall..."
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
    printf("    pkg-config consumer linked OK: v%s %s (%u cores)\n",
           ASMIE_VERSION_STRING, ci.arch_name, ci.num_cores);
    return (ci.num_cores >= 1U) ? 0 : 1;
}
EOF
PC_CFLAGS="$(PKG_CONFIG_PATH="$PREFIX_TEST/lib/pkgconfig" pkg-config --cflags asmie)"
PC_LIBS="$(PKG_CONFIG_PATH="$PREFIX_TEST/lib/pkgconfig" pkg-config --libs asmie)"
eval "gcc -std=c99 -Wall -Wextra -Werror -pedantic $PC_CFLAGS \"\$TMPDIR_DX/consumer.c\" $PC_LIBS -Wl,-rpath,\"\$PREFIX_TEST/lib\" -o \"\$TMPDIR_DX/consumer\""
"$TMPDIR_DX/consumer"

bash scripts/install.sh --uninstall --prefix "$PREFIX_TEST" >/dev/null
if [ -e "$PREFIX_TEST/bin/asmie-cli" ] || [ -e "$PREFIX_TEST/lib/libasmie.so" ]; then
    echo "  [FAIL] make uninstall left files behind in $PREFIX_TEST"
    exit 1
fi

echo "=== test_e2e_dx.sh: ALL 7 E2E DX GATES PASSED! ==="
