#!/usr/bin/env bash
# ASMIE - End-to-End Developer Experience (DX), CLI, Frontier Primitives,
#         Model Picker, Sidecar, Converter, 6 Polyglot SDKs, 28 Examples, MCU & Installer Suite
# Verifies:
#   1. asmie-cli valid flows across ALL 5 formats + frontier --kv-type turboquant, --lora/--lora-sha256,
#      --spec-ngram, --prefix-save/--prefix-load, --embed, --nano-bench, --json, SHA-256, receipt, profile, sandbox
#   2. asmie-cli strict exit codes (2 = CLI usage error, 1 = runtime/verify/tamper/unsupported-ISA error, no SIGILL)
#   3. tools/convert_to_asmie.py (4 formats x 6 dtypes incl. mxfp4 + --sha256 + --export-lora + --export-nano + C headers)
#   4. scripts/asmie-up (doctor, 18-model catalog, recommend, run demo-micro, run nano-mcu, --selftest)
#   5. bindings/python/asmie.py live ctypes (incl. frontier FWHT/TurboQuant/MXFP4/LoRA/Prefix/Mel/Nano/Embed)
#   6. bindings/cpp/asmie.hpp strict C++17 & C++20 compile + link + live frontier + Nano + Embed
#   7. Polyglot zero-dep bindings: Node/Bun (bindings/node/), Go cgo (bindings/go/), Rust (bindings/rust/)
#   8. All 28 production examples (make test-examples), sidecar --selftest, bench_asmie --json/--baseline & bench_prove.py
#   9. Bare-metal MCU 6-ELF live QEMU gate (full + ASMIE-NANO when cross-toolchain available)
#  10. scripts/install.sh (syntax + isolated prefix with spaces + pkg-config C99 build/run + sidecar + uninstall)

set -euo pipefail

ROOT_DIR="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT_DIR"

ASMIE_VER="$(sed -n 's/^#define ASMIE_VERSION_STRING "\([^"]*\)"/\1/p' include/asmie/asmie_platform.h)"
if [ -z "$ASMIE_VER" ]; then
    echo "  [FAIL] Could not extract ASMIE_VERSION_STRING from include/asmie/asmie_platform.h"
    exit 1
fi

TMPDIR_DX="$(mktemp -d /tmp/asmie_e2e_dx_XXXXXX)"
trap 'rm -rf "$TMPDIR_DX"' EXIT

CLI="$ROOT_DIR/build/native/asmie-cli"
SHLIB="$ROOT_DIR/build/native/libasmie.so"
STLIB="$ROOT_DIR/build/native/libasmie.a"
MCP_BIN="$ROOT_DIR/build/native/examples/mcp_server"
SJSON_BIN="$ROOT_DIR/build/native/examples/structured_json"
VLM_BIN="$ROOT_DIR/build/native/examples/vision_vlm_edge"
BENCH_BIN="$ROOT_DIR/build/native/benchmarks/bench_asmie"

echo "=== ASMIE v${ASMIE_VER} End-to-End DX, CLI, Frontier, Model Picker, Sidecar, 6 SDKs & Installer Suite ==="

if [ ! -x "$CLI" ] || [ ! -f "$SHLIB" ] || [ ! -f "$STLIB" ]; then
    echo "  [BUILD] Building native targets..."
    make PROFILE=native all >/dev/null
fi
if [ ! -x "$MCP_BIN" ] || [ ! -x "$SJSON_BIN" ] || [ ! -x "$VLM_BIN" ]; then
    echo "  [BUILD] Building native examples..."
    make PROFILE=native examples >/dev/null
fi
make PROFILE=native build/native/benchmarks/bench_asmie >/dev/null

# ----------------------------------------------------------------------------
# 1. Generate 5-format test suite
# ----------------------------------------------------------------------------
MODELS="$TMPDIR_DX/models"
mkdir -p "$MODELS"
python3 tools/gen_test_models.py --out-dir "$MODELS" >/dev/null

# ----------------------------------------------------------------------------
# 2. asmie-cli valid flags across ALL 5 formats & v0.4.0 frontier/agent/security features
# ----------------------------------------------------------------------------
echo "  [1/10] Testing asmie-cli valid workflows (5 formats + turboquant, lora, prefix, spec-ngram, embed, nano, sandbox)..."
"$CLI" --version | grep -Fq "$ASMIE_VER"
"$CLI" --help >/dev/null 2>&1
"$CLI" --info | grep -q "ASMIE"
"$CLI" --info --json > "$TMPDIR_DX/info.json"
"$CLI" --host-features --json > "$TMPDIR_DX/host.json"
"$CLI" --nano-bench --json > "$TMPDIR_DX/nano_bench.json"
"$CLI" --model "$MODELS/tiny_llama_f32.asmie" --prompt "Hi" --embed --json > "$TMPDIR_DX/embed.json"

python3 - "$TMPDIR_DX/info.json" "$TMPDIR_DX/host.json" "$TMPDIR_DX/nano_bench.json" "$TMPDIR_DX/embed.json" "$ASMIE_VER" <<'PY'
import json, math, sys
info = json.load(open(sys.argv[1]))
host = json.load(open(sys.argv[2]))
nano = json.load(open(sys.argv[3]))
emb  = json.load(open(sys.argv[4]))
want_ver = sys.argv[5]
assert info["version"] == want_ver, f"unexpected version: {info}"
assert host["version"] == want_ver, f"unexpected host version: {host}"
assert host["num_cores"] >= 1 and isinstance(host["isa_features"], list)
assert "portable" in host["isa_features"]
assert isinstance(host.get("frontier_backend", ""), str) and len(host["frontier_backend"]) > 0
assert nano["flash_bytes"] < 3072 and nano["sram_bytes"] < 2048, f"nano budget exceeded: {nano}"
assert emb["dim"] > 0 and len(emb["embedding"]) == emb["dim"]
l2 = math.sqrt(sum(v * v for v in emb["embedding"]))
assert abs(l2 - 1.0) < 1e-3, f"CLI --embed not L2-normalized: {l2}"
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
for kv in f32 f16 i8 q8_0 q4_0 turboquant; do
    "$CLI" --model "$MODELS/tiny_llama_f32.asmie" --kv-type "$kv" --prompt "Hi" --max-tokens 8 --temp 0 >/dev/null 2>&1
done
"$CLI" --model "$MODELS/tiny_llama_f32.asmie" --kv-dtype i8 --sink-len 4 --ring-cap 16 --prompt "Hello ASMIE" --max-tokens 20 --temp 0 >/dev/null 2>&1
"$CLI" --model "$MODELS/tiny_llama_f32.asmie" --threads 4 --top-k 16 --top-p 0.9 --min-p 0.05 --repeat-penalty 1.2 --temp 0.8 --seed 7 --prompt "Hi" --max-tokens 8 >/dev/null 2>&1
"$CLI" --model "$MODELS/tiny_llama_f32.asmie" --speculative ngram --prompt "Hello ASMIE" --max-tokens 12 --temp 0 >/dev/null 2>&1
"$CLI" --model "$MODELS/tiny_llama_f32.asmie" --spec-ngram --prompt "Hi" --max-tokens 12 --temp 0 --seed 42 2>/dev/null | grep -Fqx "$REF_OUT"
"$CLI" --model "$MODELS/tiny_llama_f32.asmie" --speculative layerskip --prompt "Hello ASMIE" --max-tokens 12 --temp 0 >/dev/null 2>&1
"$CLI" --model "$MODELS/tiny_llama_f32.asmie" --speculative draft --draft-model "$MODELS/tiny_llama_q4_0.asmie" --prompt "Hi" --max-tokens 12 --temp 0 --seed 42 2>/dev/null | grep -Fqx "$REF_OUT"
"$CLI" --model "$MODELS/tiny_llama_f32.asmie" --no-mmap --stream --prompt "Hi" --max-tokens 12 --temp 0 --seed 42 2>/dev/null | grep -Fqx "$REF_OUT"

# Radix Prefix Save & Restore round-trip (verify 0600 permissions + symlink refusal)
PFX_FILE="$TMPDIR_DX/prefix.aspx"
"$CLI" --model "$MODELS/tiny_llama_f32.asmie" --prompt "Hello ASMIE" --max-tokens 0 --prefix-save "$PFX_FILE" >/dev/null 2>&1
test -s "$PFX_FILE"
python3 - "$PFX_FILE" <<'PY'
import os, stat, sys
mode = stat.S_IMODE(os.lstat(sys.argv[1]).st_mode)
assert mode == 0o600, f"expected 0600 on prefix snapshot, got {oct(mode)}"
PY
"$CLI" --model "$MODELS/tiny_llama_f32.asmie" --prefix-load "$PFX_FILE" --prompt " world" --max-tokens 8 --temp 0 --seed 42 >/dev/null 2>&1

# v0.4.0 Hot-Swappable .asml LoRA Export + SHA-256 Pinned CLI Execution
LORA_FILE="$TMPDIR_DX/e2e_tenant.asml"
python3 tools/convert_to_asmie.py "$MODELS/tiny_llama.gguf" --export-lora "$LORA_FILE" --lora-rank 4 --lora-alpha 8.0 >/dev/null
LORA_SHA="$(python3 -c 'import hashlib,sys; print(hashlib.sha256(open(sys.argv[1],"rb").read()[:-32]).hexdigest())' "$LORA_FILE")"
"$CLI" --model "$MODELS/tiny_llama_f32.asmie" --lora "$LORA_FILE" --lora-sha256 "$LORA_SHA" --prompt "Hi" --max-tokens 8 --temp 0 --sandbox >/dev/null 2>&1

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

python3 - "$GEN_JSON" "$RECEIPT_FILE" "$EXP_SHA" "$ASMIE_VER" <<'PY'
import hashlib, hmac, json, os, stat, sys

gen = json.load(open(sys.argv[1]))
rec = json.load(open(sys.argv[2]))
exp_sha = sys.argv[3]
want_ver = sys.argv[4]

mode = stat.S_IMODE(os.lstat(sys.argv[2]).st_mode)
assert mode == 0o600, f"expected 0600 on receipt file, got {oct(mode)}"
assert gen["version"] == want_ver
assert "profile" in gen and gen["profile"]["tokens_profiled"] >= 1
assert gen["profile"]["norm"]["calls"] > 0 and gen["profile"]["ffn"]["calls"] > 0

assert rec["schema"] == "asmie-receipt-v1"
assert rec["version"] == want_ver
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
# 3. asmie-cli strict exit codes (2 = CLI usage error, 1 = runtime/verify/tamper/ISA error)
# ----------------------------------------------------------------------------
echo "  [2/10] Testing asmie-cli strict exit codes (2=usage, 1=runtime/verify/tamper/unsupported-ISA)..."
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
printf 'NOT_A_VALID_PREFIX' > "$TMPDIR_DX/corrupt.aspx"

# Usage errors MUST exit 2
expect_rc 2 "$CLI"
expect_rc 2 "$CLI" --bogus-flag
expect_rc 2 "$CLI" --model "$MODELS/tiny_llama_f32.asmie" --isa bogus_isa
expect_rc 2 "$CLI" --model "$MODELS/tiny_llama_f32.asmie" --kv-dtype bogus_kv
expect_rc 2 "$CLI" --model "$MODELS/tiny_llama_f32.asmie" --kv-type bogus_kv
expect_rc 2 "$CLI" --model "$MODELS/tiny_llama_f32.asmie" --speculative bogus_spec
expect_rc 2 "$CLI" --model "$MODELS/tiny_llama_f32.asmie" --temp -1.0
expect_rc 2 "$CLI" --model "$MODELS/tiny_llama_f32.asmie" --verify-sha256 not_valid_hex

# Runtime / verification / tamper / unsupported-ISA errors MUST exit 1 (NEVER SIGILL 132!)
expect_rc 1 "$CLI" --model "$TMPDIR_DX/does_not_exist.gguf"
expect_rc 1 "$CLI" --model "$TMPDIR_DX/corrupt.asmie" --prompt "Hi"
BAD_SHA="0000000000000000000000000000000000000000000000000000000000000000"
expect_rc 1 "$CLI" --model "$TMPDIR_DX/cli_exp.asmie" --verify-sha256 "$BAD_SHA" --prompt "Hi"
expect_rc 1 "$CLI" --model "$MODELS/tiny_llama_f32.asmie" --lora "$LORA_FILE" --lora-sha256 "$BAD_SHA" --prompt "Hi"
expect_rc 1 "$CLI" --model "$MODELS/tiny_llama_f32.asmie" --prefix-load "$TMPDIR_DX/corrupt.aspx" --prompt "Hi"
# Refuse symlink / pre-existing file clobber on --receipt and --prefix-save
printf 'DO_NOT_CLOBBER' > "$TMPDIR_DX/canary.txt"
ln -s "$TMPDIR_DX/canary.txt" "$TMPDIR_DX/receipt_link.json"
ln -s "$TMPDIR_DX/canary.txt" "$TMPDIR_DX/prefix_link.aspx"
expect_rc 1 "$CLI" --model "$MODELS/tiny_llama_f32.asmie" --prompt "Hi" --max-tokens 2 --receipt "$TMPDIR_DX/receipt_link.json"
expect_rc 1 "$CLI" --model "$MODELS/tiny_llama_f32.asmie" --prompt "Hi" --max-tokens 0 --prefix-save "$TMPDIR_DX/prefix_link.aspx"
grep -Fqx 'DO_NOT_CLOBBER' "$TMPDIR_DX/canary.txt"
if ! grep -q '"x86-avx512f"' "$TMPDIR_DX/host.json"; then
    expect_rc 1 "$CLI" --model "$MODELS/tiny_llama_f32.asmie" --isa avx512 --prompt "Hi" --max-tokens 4
fi

# ----------------------------------------------------------------------------
# 4. tools/convert_to_asmie.py across ALL 4 formats x 6 quants (incl. mxfp4) + --export-lora + --export-nano
# ----------------------------------------------------------------------------
echo "  [3/10] Testing tools/convert_to_asmie.py (4 formats x 6 quants incl. mxfp4 + --export-lora + --export-nano)..."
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
for dt in f32 f16 q8_0 q4_0 mxfp4; do
    python3 tools/convert_to_asmie.py "$MODELS/tiny_llama.gguf" -o "$CONV/gguf_${dt}.asmie" --dtype "$dt" --sha256 >/dev/null
    "$CLI" --model "$CONV/gguf_${dt}.asmie" --verify-sha256 embedded --prompt "Hi" --max-tokens 6 --temp 0 >/dev/null 2>&1
done
python3 tools/convert_to_asmie.py "$MODELS/bitnet_tq1_58.asmie" -o "$CONV/bitnet_rt.asmie" --dtype tq1_58 --emit-c-header "$CONV/bitnet_rt.h" --c-symbol asmie_test_blob >/dev/null
"$CLI" --model "$CONV/bitnet_rt.asmie" --prompt "Hi" --max-tokens 6 --temp 0 >/dev/null 2>&1
python3 tools/convert_to_asmie.py "$MODELS/tiny_llama.gguf" -o "$CONV/tiny_nano.asmn" --export-nano --nano-fmt tq2 --emit-nano-header "$CONV/tiny_nano.h" --c-symbol asmie_test_nano_blob >/dev/null
cat > "$CONV/chk_hdr.c" <<'EOF'
#include <stddef.h>
#include "asmie/asmie_nano.h"
#include "bitnet_rt.h"
#include "tiny_nano.h"
size_t chk_hdr_sz(void) { return sizeof(asmie_test_blob) + sizeof(asmie_test_nano_blob); }
EOF
gcc -std=c99 -Wall -Wextra -Werror -pedantic -Iinclude -I"$CONV" -c "$CONV/chk_hdr.c" -o "$CONV/chk_hdr.o"

# ----------------------------------------------------------------------------
# 5. asmie-up Model Picker (18-model 2026 catalog), Hardware Advisor & Launcher
# ----------------------------------------------------------------------------
echo "  [4/10] Testing scripts/asmie-up & tools/asmie_up.py (18-model catalog, doctor, recommend, run, --selftest)..."
sh -n scripts/asmie-up
if command -v shellcheck >/dev/null 2>&1; then
    shellcheck -S style scripts/asmie-up
fi
ASMIE_CLI_PATH="$CLI" ./scripts/asmie-up doctor >/dev/null
ASMIE_CLI_PATH="$CLI" ./scripts/asmie-up catalog >/dev/null
ASMIE_CLI_PATH="$CLI" ./scripts/asmie-up recommend --json > "$TMPDIR_DX/rec.json"
python3 - "$TMPDIR_DX/rec.json" <<'PY'
import json, sys
rec = json.load(open(sys.argv[1]))
cat = json.load(open("tools/model_catalog.json"))
assert len(cat["models"]) >= 18, f"expected >=18 models in catalog, got {len(cat['models'])}"
assert rec is not None
PY
ASMIE_CLI_PATH="$CLI" ./scripts/asmie-up run demo-micro --prompt "Hi" --max-tokens 6 >/dev/null
ASMIE_CLI_PATH="$CLI" ./scripts/asmie-up run nano-mcu >/dev/null
ASMIE_CLI_PATH="$CLI" ./scripts/asmie-up --selftest >/dev/null

# ----------------------------------------------------------------------------
# 6. Python v0.4.0 ctypes binding live test
# ----------------------------------------------------------------------------
echo "  [5/10] Testing bindings/python/asmie.py live APIs against libasmie.so..."
ASMIE_LIB_PATH="$SHLIB" python3 - "$MODELS" "$TMPDIR_DX" "$LORA_FILE" "$ASMIE_VER" <<'PY'
import math, os, sys
sys.path.insert(0, "bindings/python")
import asmie

assert asmie.__version__ == sys.argv[4]
models_dir, tmp_dir, lora_path = sys.argv[1], sys.argv[2], sys.argv[3]
ci = asmie.cpu_info()
assert ci.num_cores >= 1 and len(ci.arch_name) > 0

# Crypto, zeroization, and ISA validation APIs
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

# v0.4.0 Frontier & Multimodal primitives
assert len(asmie.frontier_backend_name()) > 0
vec = [float((i % 7) - 3) * 0.25 for i in range(64)]
rot = asmie.fwht(vec, seed=42)
inv = asmie.fwht(rot, seed=42)
assert max(abs(a - b) for a, b in zip(vec, inv)) < 1e-4
assert asmie.turboquant_packed_bytes(128) == 50
pk = asmie.turboquant_pack_3bit(rot)
assert len(pk) == asmie.turboquant_packed_bytes(64)
unp = asmie.turboquant_unpack_3bit(pk, 64)
assert len(unp) == 64
mx = asmie.quantize_row_mxfp4(vec)
assert len(mx) == 34
deq = asmie.dequantize_row_mxfp4(mx, 64)
assert len(deq) == 64 and math.isfinite(asmie.vec_dot_mxfp4_f32(mx, vec))
assert asmie.audio_mel_frames(1600, asmie.MelConfig(sample_rate=16000, n_fft=512, hop_length=160, n_mels=80)) == 7

# v0.3.0 ASMIE-NANO (<2 KB SRAM / <3 KB Flash)
with asmie.AsmieNanoModel.demo() as nm:
    assert nm.blob_bytes < 3072 and nm.sram_required < 2048
    with asmie.AsmieNanoContext(nm) as nctx:
        logits = nctx.forward(1)
        assert len(logits) == nm.header.vocab
        nctx.zeroize()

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
            emb = ctx.get_embedding()
            assert len(emb) == m.hidden_size
            l2 = math.sqrt(sum(v * v for v in emb))
            assert abs(l2 - 1.0) < 1e-3, f"Python get_embedding L2={l2}"
            # Prefix save/restore + eval_embedding + LoRA attach/detach
            snap = ctx.prefix_save()
            assert len(snap) >= 32 and snap[:4] == b"ASPX"
            ctx.prefix_restore(snap)
            elg = ctx.eval_embedding([0.05] * m.hidden_size, 0)
            assert len(elg) == m.vocab_size
            if fname == "tiny_llama_f32.asmie":
                with asmie.AsmieLora(lora_path) as lora:
                    ctx.attach_lora(lora)
                    _ = ctx.generate_tokens([1, 2], max_tokens=2, temperature=0.0)
                    ctx.detach_lora()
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
            with asmie.AsmieModel.from_bytes(raw, verify_sha256=True) as mx_m:
                cfg = mx_m.config
                assert cfg.vocab_size > 0 and cfg.n_layers > 0
                ids = mx_m.tokenize("Hi", add_bos=False)
                assert len(ids) >= 1 and isinstance(mx_m.detokenize(ids[0]), str)
                with asmie.AsmieContext(mx_m, max_seq_len=32, threads=1) as cx:
                    assert cx.generate_tokens([1, 2, 3], max_tokens=6, temperature=0.0) == ref_tokens
                    g = asmie.AsmieGrammar.json()
                    _ = cx.generate("Hi", max_tokens=6, temperature=0.0, grammar=g)
                    g.reset()
print("    Python ctypes v0.4.0 (5 formats + frontier + LoRA + prefix + embed + nano + SHA-256 + grammar) verified!")
PY

# ----------------------------------------------------------------------------
# 7. C++17 & C++20 RAII binding live compile + link + v0.4.0 exec
# ----------------------------------------------------------------------------
echo "  [6/10] Testing bindings/cpp/asmie.hpp (C++17 & C++20 -Werror -pedantic -Wshadow + live v0.4.0 exec)..."
cat > "$TMPDIR_DX/test_cpp.cpp" <<'EOF'
#include <cmath>
#include <iostream>
#include <string>
#include <string_view>
#include <vector>
#include "asmie.hpp"

int main(int argc, char **argv) {
    if (argc < 2) return 2;
    if (asmie::version() != ASMIE_VERSION_STRING) return 10;
    if (asmie::frontier_backend_name().empty()) return 17;
    if (asmie::turboquant_packed_bytes(128U) != 50U) return 18;
    std::vector<float> fv(64U, 0.25f);
    asmie::fwht_inplace(fv, 7U);
    asmie::fwht_inplace(fv, 7U);
    if (std::fabs(fv[0] - 0.25f) > 1e-4f) return 19;

    if (asmie::sha256_hex("abc") != "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad") {
        return 11;
    }
    uint64_t missing = 0;
    if (!asmie::check_isa(ASMIE_ISA_PORTABLE, &missing) || missing != 0) return 12;

    auto nm = asmie::NanoModel::demo();
    if (nm.blob_bytes() >= 3072U || nm.sram_required() >= 2048U) return 14;
    auto nctx = asmie::NanoContext::create(nm);
    auto nlogits = nctx.forward(1U);
    if (nlogits.size() != nm.header().vocab) return 15;

    auto ci = asmie::cpu_info();
    if (ci.num_cores < 1) return 3;
    auto model = asmie::Model::load_file(argv[1]);
    asmie::ContextParams cp;
    cp.max_seq_len(32).n_threads(1).turboquant_kv(true)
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
    auto snap = ctx.prefix_save();
    if (snap.size() < 32U) return 20;
    ctx.prefix_restore(snap);

    auto emb = ctx.get_embedding();
    double l2 = 0.0;
    for (float v : emb) l2 += static_cast<double>(v) * static_cast<double>(v);
    if (emb.empty() || std::fabs(std::sqrt(l2) - 1.0) > 1e-3) return 16;
    auto elg = ctx.eval_embedding(emb, 0U);
    if (elg.size() != model.config().vocab_size) return 21;

    auto prof = ctx.op_profile();
    if (prof.tokens_profiled == 0 || prof.norm.calls == 0) return 13;
    ctx.zeroize();
    std::cout << "    C++17 RAII v0.4.0 live OK (" << out.size() << " B, emb=" << emb.size()
              << ", snap=" << snap.size() << " B, backend=" << asmie::frontier_backend_name() << ")\n";
    return (out.empty() || out != streamed) ? 4 : 0;
}
EOF
g++ -std=c++17 -O2 -Wall -Wextra -Werror -pedantic -Wshadow -Iinclude -Ibindings/cpp \
    "$TMPDIR_DX/test_cpp.cpp" "$STLIB" -lm -lpthread -o "$TMPDIR_DX/test_cpp"
g++ -std=c++20 -O2 -Wall -Wextra -Werror -pedantic -Wshadow -Iinclude -Ibindings/cpp \
    -c "$TMPDIR_DX/test_cpp.cpp" -o "$TMPDIR_DX/test_cpp20.o"
"$TMPDIR_DX/test_cpp" "$MODELS/tiny_llama.gguf"

# ----------------------------------------------------------------------------
# 8. Polyglot Zero-Dep Bindings (Node/Bun, Go cgo, Rust RAII/#![no_std])
# ----------------------------------------------------------------------------
echo "  [7/10] Testing polyglot zero-dep bindings (Node/Bun, Go cgo, Rust)..."
if command -v node >/dev/null 2>&1; then
    ASMIE_CLI_PATH="$CLI" node bindings/node/test_node.mjs >/dev/null
    echo "    Node.js bindings/node/test_node.mjs PASS (ASMIE_CLI_PATH)"
fi
if command -v bun >/dev/null 2>&1; then
    ASMIE_CLI_PATH="$CLI" bun bindings/node/test_node.mjs >/dev/null
    echo "    Bun bindings/node/test_node.mjs PASS (ASMIE_CLI_PATH)"
fi
if command -v go >/dev/null 2>&1; then
    (
        cd bindings/go
        CGO_CFLAGS="-I$ROOT_DIR/include" \
        CGO_LDFLAGS="-L$ROOT_DIR/build/native -lasmie -lm -lpthread -Wl,-rpath,$ROOT_DIR/build/native" \
        LD_LIBRARY_PATH="$ROOT_DIR/build/native" \
        go test ./... >/dev/null
    )
    echo "    Go cgo bindings/go/ go test PASS"
fi
if command -v cargo >/dev/null 2>&1; then
    (
        cd bindings/rust
        cargo test --quiet
    )
    echo "    Rust bindings/rust/ cargo test PASS"
fi

# ----------------------------------------------------------------------------
# 9. All 28 Production Examples + Sidecar + Statistical Benchmark & Proof Gates
# ----------------------------------------------------------------------------
echo "  [8/10] Testing all 28 examples, Ollama/OpenAI sidecar --selftest, bench_asmie --json/--baseline & bench_prove.py..."
make PROFILE=native test-examples >/dev/null
ASMIE_LIB_PATH="$SHLIB" python3 examples/22_ollama_openai_sidecar/asmie_sidecar.py --model "$MODELS/tiny_llama_f32.asmie" --kv-type turboquant --lora "$LORA_FILE" --selftest >/dev/null

"$BENCH_BIN" --quick --runs 3 --json > "$TMPDIR_DX/bench_base.json"
python3 -m json.tool "$TMPDIR_DX/bench_base.json" >/dev/null
"$BENCH_BIN" --quick --runs 3 --baseline "$TMPDIR_DX/bench_base.json" --max-regression 50 >/dev/null 2>&1
python3 - "$TMPDIR_DX/bench_base.json" "$TMPDIR_DX/bench_inflated.json" "$ASMIE_VER" <<'PY'
import json, sys
d = json.load(open(sys.argv[1]))
assert d["schema"] == "asmie-bench-v1" and d["version"] == sys.argv[3]
assert "roofline" in d and d["roofline"]["stream_triad_1t_gbps"] > 0.0
for b in d["benchmarks"]:
    b["median"] *= 3.0
    b["ci95_low"] *= 3.0
    b["ci95_high"] *= 3.0
json.dump(d, open(sys.argv[2], "w"))
PY
expect_rc 1 "$BENCH_BIN" --quick --runs 3 --baseline "$TMPDIR_DX/bench_inflated.json"
python3 benchmarks/bench_prove.py --bench-bin "$BENCH_BIN" --quick --runs 2 >/dev/null

# ----------------------------------------------------------------------------
# 10. Bare-Metal MCU 6-ELF Live QEMU Gate (when cross-toolchain available)
# ----------------------------------------------------------------------------
echo "  [9/10] Testing bare-metal MCU ELFs (full + ASMIE-NANO live QEMU)..."
if command -v arm-none-eabi-gcc >/dev/null 2>&1 && command -v qemu-system-arm >/dev/null 2>&1; then
    make -C mcu all size verify-isa verify-qemu >/dev/null
    make mcu-nano >/dev/null
    make -C mcu verify-nano-isa verify-nano-qemu >/dev/null
    echo "    Bare-metal MCU all 6 ELFs size/ISA/QEMU PASS"
else
    echo "    [SKIP] arm-none-eabi-gcc / qemu-system-arm not installed"
fi

# ----------------------------------------------------------------------------
# 11. scripts/install.sh + pkg-config consumer build + uninstall (spaces-safe PREFIX!)
# ----------------------------------------------------------------------------
echo "  [10/10] Testing scripts/install.sh + pkg-config C99 consumer compile/run + sidecar + uninstall..."
sh -n scripts/install.sh
bash -n scripts/install.sh
PREFIX_TEST="$TMPDIR_DX/prefix with spaces"
bash scripts/install.sh --prefix "$PREFIX_TEST" --skip-tests >/dev/null
test -x "$PREFIX_TEST/bin/asmie-cli"
test -f "$PREFIX_TEST/lib/libasmie.a"
test -f "$PREFIX_TEST/lib/libasmie.so"
test -f "$PREFIX_TEST/lib/libasmie.so.0"
test -f "$PREFIX_TEST/lib/pkgconfig/asmie.pc"
test -x "$PREFIX_TEST/share/asmie/asmie_sidecar.py"
test -f "$PREFIX_TEST/share/asmie/asmie.py"
"$PREFIX_TEST/bin/asmie-cli" --info >/dev/null

cat > "$TMPDIR_DX/consumer.c" <<'EOF'
#include <stdio.h>
#include "asmie/asmie.h"
int main(void) {
    asmie_cpu_info_t ci;
    asmie_cpu_get_info(&ci);
    printf("    pkg-config consumer linked OK: v%s %s (%u cores, frontier=%s)\n",
           ASMIE_VERSION_STRING, ci.arch_name, ci.num_cores, asmie_frontier_backend_name());
    return (ci.num_cores >= 1U) ? 0 : 1;
}
EOF
PC_CFLAGS="$(PKG_CONFIG_PATH="$PREFIX_TEST/lib/pkgconfig" pkg-config --cflags asmie)"
PC_LIBS="$(PKG_CONFIG_PATH="$PREFIX_TEST/lib/pkgconfig" pkg-config --libs asmie)"
eval "gcc -std=c99 -Wall -Wextra -Werror -pedantic $PC_CFLAGS \"\$TMPDIR_DX/consumer.c\" $PC_LIBS -Wl,-rpath,\"\$PREFIX_TEST/lib\" -o \"\$TMPDIR_DX/consumer\""
"$TMPDIR_DX/consumer"

bash scripts/install.sh --uninstall --prefix "$PREFIX_TEST" >/dev/null
if [ -e "$PREFIX_TEST/bin/asmie-cli" ] || [ -e "$PREFIX_TEST/lib/libasmie.so" ] || [ -e "$PREFIX_TEST/lib/libasmie.so.0" ] || [ -e "$PREFIX_TEST/share/asmie" ]; then
    echo "  [FAIL] make uninstall left files behind in $PREFIX_TEST"
    exit 1
fi

echo "=== test_e2e_dx.sh: ALL 10 v${ASMIE_VER} E2E DX GATES PASSED! ==="
