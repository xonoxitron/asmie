#!/usr/bin/env python3
"""
ASMIE Example 11c: Multi-Format Batch Evaluation, Native .asmie Export & Custom Decoding Loop

Demonstrates:
  - Loading models from any supported format (GGUF, SafeTensors, ONNX, llama2.c, .asmie)
  - Cross-format raw logit parity comparison via `ctx.eval_batch()`
  - Exporting an aligned XIP `.asmie` v1 binary (`model.export_asmie()`) + CRC32 reload
  - Custom structured decoding loop using `eval_batch()` + `eval_token()` + argmax

Run:
  python3 examples/11_python_agent_pipeline/batch_eval_and_export.py \
      --model /tmp/tiny_llama.gguf --compare /tmp/tiny_llama_f32.asmie
"""

from __future__ import annotations

import argparse
import math
import sys
import tempfile
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[2]
_BINDINGS_DIR = _REPO_ROOT / "bindings" / "python"
if str(_BINDINGS_DIR) not in sys.path:
    sys.path.insert(0, str(_BINDINGS_DIR))

import asmie  # noqa: E402


def max_abs_diff(a: list[float], b: list[float]) -> float:
    return max(abs(x - y) for x, y in zip(a, b))


def cosine_sim(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    return dot / (na * nb) if (na > 0.0 and nb > 0.0) else 0.0


def argmax(logits: list[float]) -> int:
    best_i = 0
    best_v = logits[0]
    for i, v in enumerate(logits):
        if v > best_v:
            best_v = v
            best_i = i
    return best_i


def eval_prompt_logits(model: asmie.AsmieModel, token_ids: list[int]) -> list[float]:
    with asmie.AsmieContext(
        model, max_seq_len=max(len(token_ids) + 16, 32), max_batch_tokens=32, threads=1, kv_dtype="f32"
    ) as ctx:
        return ctx.eval_batch(token_ids, pos0=0)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description="ASMIE Python Multi-Format Batch Eval, .asmie Export & Custom Decode Loop"
    )
    ap.add_argument("-m", "--model", required=True, help="Primary model path")
    ap.add_argument(
        "--compare",
        action="append",
        default=[],
        help="Optional comparison model path (may be passed multiple times)",
    )
    ap.add_argument("--export", default=None, help="Optional persistent output .asmie path")
    ap.add_argument("-p", "--prompt", default="Hello ASMIE", help="Prompt text")
    ap.add_argument("-n", "--max-tokens", type=int, default=12, help="Custom loop tokens")
    args = ap.parse_args(argv)

    print("=== ASMIE Python Batch Eval, Multi-Format Parity & .asmie XIP Export ===")

    with asmie.AsmieModel(args.model) as primary:
        prompt_ids = primary.tokenize(args.prompt, add_bos=True)
        if not prompt_ids:
            prompt_ids = [1, 2, 3]
        ref_logits = eval_prompt_logits(primary, prompt_ids)
        print(
            f"[PRIMARY] {args.model} | format={primary.format_name} | "
            f"dtype={primary.weight_dtype} | prompt_ids={len(prompt_ids)} | "
            f"top1={argmax(ref_logits)}"
        )

        # 1. Cross-format comparison
        for cmp_path in args.compare:
            with asmie.AsmieModel(cmp_path) as other:
                other_logits = eval_prompt_logits(other, prompt_ids)
                diff = max_abs_diff(ref_logits, other_logits)
                cos = cosine_sim(ref_logits, other_logits)
                same_dt = primary.weight_dtype == other.weight_dtype
                print(
                    f"[COMPARE] {cmp_path} ({other.format_name}, {other.weight_dtype}): "
                    f"max_abs_diff={diff:.3e} | cosine={cos:.6f}"
                )
                if same_dt and diff >= 1e-5:
                    print(
                        f"[FAIL] Cross-format logit drift {diff:.3e} >= 1e-5!",
                        file=sys.stderr,
                    )
                    return 1

        # 2. Export native XIP .asmie v1 container & prove 0.000e+00 bit-exact reload
        with tempfile.TemporaryDirectory(prefix="asmie_py_exp_") as tmpdir:
            out_path = Path(args.export) if args.export else (Path(tmpdir) / "exported.asmie")
            primary.export_asmie(out_path)
            raw = out_path.read_bytes()
            with asmie.AsmieModel.from_bytes(raw, verify_crc=True) as reloaded:
                rel_logits = eval_prompt_logits(reloaded, prompt_ids)
                rdiff = max_abs_diff(ref_logits, rel_logits)
                print(
                    f"[EXPORT]  Native .asmie v1 ({len(raw)} B, CRC32 OK) -> "
                    f"max_abs_diff={rdiff:.3e} ({'BIT-EXACT' if rdiff == 0.0 else 'DRIFT'})"
                )
                if rdiff != 0.0:
                    print(
                        f"[FAIL] Expected 0.000e+00 export round-trip diff, got {rdiff:.3e}",
                        file=sys.stderr,
                    )
                    return 1

        # 3. Custom structured decode loop (batch prefill + manual token stepping)
        with asmie.AsmieContext(
            primary,
            max_seq_len=max(len(prompt_ids) + args.max_tokens + 8, 64),
            max_batch_tokens=32,
            kv_dtype="f32",
        ) as ctx:
            logits = ctx.eval_batch(prompt_ids, pos0=0)
            pos = len(prompt_ids)
            generated_ids: list[int] = []
            pieces: list[str] = []
            for step in range(args.max_tokens):
                nxt = argmax(logits)
                generated_ids.append(nxt)
                pieces.append(primary.detokenize(nxt))
                if step + 1 < args.max_tokens:
                    logits = ctx.eval_token(nxt, pos)
                    pos += 1
            print(f"[DECODE]  Custom loop ({len(generated_ids)} tok): ids={generated_ids[:8]}...")
            print(f"[TEXT]    {''.join(pieces)!r}")

    print("[DONE]    Python batch eval & export pipeline PASSED!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
