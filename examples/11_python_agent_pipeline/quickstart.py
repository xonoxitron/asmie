#!/usr/bin/env python3
"""
ASMIE Example 11a: Zero-Pip Python 3 Quickstart, CPU/ISA Inspection & XIP `from_bytes()`

Demonstrates:
  - Zero pip dependencies (100% Python 3 standard library + ctypes -> libasmie.so)
  - Live host CPU & ISA capability inspection (`asmie.cpu_info()`)
  - Streaming token-by-token generation with TTFT & throughput telemetry
  - Zero-copy in-memory XIP model loading via `AsmieModel.from_bytes()` with parity check

Run:
  python3 examples/11_python_agent_pipeline/quickstart.py --model /tmp/model.asmie
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

# Auto-discover bindings/python relative to repository root
_REPO_ROOT = Path(__file__).resolve().parents[2]
_BINDINGS_DIR = _REPO_ROOT / "bindings" / "python"
if str(_BINDINGS_DIR) not in sys.path:
    sys.path.insert(0, str(_BINDINGS_DIR))

import asmie  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description="ASMIE Python Quickstart: ISA inspection, streaming CLI & XIP from_bytes()"
    )
    ap.add_argument("-m", "--model", required=True, help="Path to model file")
    ap.add_argument("-p", "--prompt", default="Hello ASMIE", help="Prompt text")
    ap.add_argument("-n", "--max-tokens", type=int, default=20, help="Max tokens to generate")
    ap.add_argument("--temp", type=float, default=0.0, help="Sampling temperature (0 = greedy)")
    ap.add_argument("-t", "--threads", type=int, default=0, help="Worker threads (0 = auto)")
    ap.add_argument("--kv-dtype", default="f16", help="KV dtype (f32|f16|i8|q8_0|q4_0)")
    ap.add_argument("--skip-xip", action="store_true", help="Skip in-memory from_bytes() XIP check")
    args = ap.parse_args(argv)

    # 1. Host CPU & ISA introspection
    ci = asmie.cpu_info()
    print(f"[ASMIE Python v{asmie.__version__}]")
    print(
        f"  CPU     : {ci.arch_name} | cores={ci.num_cores} | "
        f"VLEN={ci.vlen_bytes}B | ISA={', '.join(ci.isa_features) or 'portable'}"
    )

    # 2. File-backed load + live token streaming
    with asmie.AsmieModel(args.model) as model:
        cfg = model.config
        budget = model.estimate_memory(kv_dtype=args.kv_dtype)
        print(
            f"  Model   : {args.model} ({model.format_name}, {model.weight_dtype}, "
            f"L={cfg.n_layers}, D={cfg.hidden_size}, V={cfg.vocab_size})"
        )
        print(f"  RAM Est : {budget.total_ram_bytes / 1024.0:.1f} KiB")

        with asmie.AsmieContext(
            model, threads=args.threads, kv_dtype=args.kv_dtype
        ) as ctx:
            print(f"  Backend : {ctx.backend_name}")
            print(f"[PROMPT]  {args.prompt}")
            print("[STREAM]  ", end="", flush=True)

            t_start = time.perf_counter()
            t_first: list[float] = []
            emitted_ids: list[int] = []

            def on_tok(tid: int, piece: str) -> bool:
                if not t_first:
                    t_first.append(time.perf_counter())
                emitted_ids.append(tid)
                sys.stdout.write(piece)
                sys.stdout.flush()
                return True

            file_out = ctx.generate(
                args.prompt,
                max_tokens=args.max_tokens,
                temperature=args.temp,
                on_token=on_tok,
            )
            t_end = time.perf_counter()
            print()

            total_ms = (t_end - t_start) * 1000.0
            ttft_ms = ((t_first[0] - t_start) * 1000.0) if t_first else total_ms
            n_tok = len(emitted_ids)
            tok_s = n_tok / max(t_end - t_start, 1e-9)
            print(
                f"[METRICS] tokens={n_tok} | TTFT={ttft_ms:.2f} ms | "
                f"total={total_ms:.2f} ms | {tok_s:.1f} tok/s"
            )

    # 3. Zero-copy in-memory XIP load via AsmieModel.from_bytes() (single-file formats)
    suffix = Path(args.model).suffix.lower()
    if not args.skip_xip and suffix in (".asmie", ".gguf", ".onnx"):
        raw = Path(args.model).read_bytes()
        with asmie.AsmieModel.from_bytes(raw) as mem_model:
            with asmie.AsmieContext(
                mem_model, threads=args.threads, kv_dtype=args.kv_dtype
            ) as mem_ctx:
                mem_out = mem_ctx.generate(
                    args.prompt,
                    max_tokens=args.max_tokens,
                    temperature=args.temp,
                )
        if args.temp == 0.0 and mem_out != file_out:
            print(
                f"[ERROR] from_bytes() XIP output diverged: {mem_out!r} != {file_out!r}",
                file=sys.stderr,
            )
            return 1
        print(
            f"[XIP]     AsmieModel.from_bytes({len(raw)} B) matched file load "
            f"({'BIT-EXACT' if mem_out == file_out else 'STOCHASTIC OK'})"
        )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
