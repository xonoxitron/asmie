#!/usr/bin/env python3
"""
ASMIE Example 11b: Zero-Pip Python 3 Multi-Turn Streaming Chat with KV Reuse & Speculative Mode

Demonstrates:
  - Persistent multi-turn conversation reusing the context KV cache across turns
  - StreamingLLM attention-sink ring buffer (`kv_sink_len`) for unbounded chat turns
  - Optional lossless speculative decoding (`--speculative ngram|layerskip`)
  - Interactive REPL or `--script "turn1|turn2|/stats|/reset|turn3"` automated mode

Run:
  python3 examples/11_python_agent_pipeline/streaming_chat.py \
      --model /tmp/model.asmie --speculative ngram --script "Hello|/stats|Again"
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[2]
_BINDINGS_DIR = _REPO_ROOT / "bindings" / "python"
if str(_BINDINGS_DIR) not in sys.path:
    sys.path.insert(0, str(_BINDINGS_DIR))

import asmie  # noqa: E402


class ChatSession:
    def __init__(
        self,
        model: asmie.AsmieModel,
        ctx: asmie.AsmieContext,
        system_prompt: str,
        max_tokens: int,
        temperature: float,
    ) -> None:
        self.model = model
        self.ctx = ctx
        self.system_prompt = system_prompt
        self.max_tokens = max_tokens
        self.temperature = temperature
        self.turns = 0
        self.reset()

    def reset(self) -> None:
        self.ctx.reset_kv()
        if self.system_prompt:
            sys_ids = self.model.tokenize(f"System: {self.system_prompt}\n", add_bos=True)
            if sys_ids:
                self.ctx.eval_batch(sys_ids, pos0=0)
        print(f"[SYSTEM] KV reset & prefilled system prompt (turns so far: {self.turns})")

    def print_stats(self) -> None:
        st = self.ctx.perf()
        acc_rate = (100.0 * st.spec_accepted / st.spec_drafted) if st.spec_drafted > 0 else 0.0
        print(
            f"[STATS]  turns={self.turns} | prompt_toks={st.prompt_tokens} | "
            f"eval_toks={st.eval_tokens} | spec={st.spec_accepted}/{st.spec_drafted} "
            f"({acc_rate:.1f}%) | peak_ram={st.peak_ram_bytes / 1024.0:.1f} KiB"
        )

    def send(self, user_text: str) -> str:
        turn_prompt = f"User: {user_text}\nAssistant:"
        print(f"User> {user_text}")
        print("Assistant> ", end="", flush=True)
        t0 = time.perf_counter()
        emitted = 0

        def on_tok(_tid: int, piece: str) -> bool:
            nonlocal emitted
            emitted += 1
            sys.stdout.write(piece)
            sys.stdout.flush()
            return True

        reply = self.ctx.generate(
            turn_prompt,
            max_tokens=self.max_tokens,
            temperature=self.temperature,
            on_token=on_tok,
        )
        dt_ms = (time.perf_counter() - t0) * 1000.0
        print()
        self.turns += 1
        print(f"  [turn {self.turns}] gen={emitted} tok | {dt_ms:.2f} ms (rolling KV reused!)")
        return reply


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description="ASMIE Python Multi-Turn Streaming Chat with KV Reuse & Speculative Decoding"
    )
    ap.add_argument("-m", "--model", required=True, help="Path to model file")
    ap.add_argument("--system", default="You are ASMIE.", help="System prompt")
    ap.add_argument("-n", "--max-tokens", type=int, default=12, help="Max tokens per turn")
    ap.add_argument("--temp", type=float, default=0.0, help="Sampling temperature (0 = greedy)")
    ap.add_argument("--ring-cap", type=int, default=48, help="StreamingLLM KV ring capacity")
    ap.add_argument("--sink-len", type=int, default=4, help="StreamingLLM pinned sink count")
    ap.add_argument("--kv-dtype", default="i8", help="KV dtype (f32|f16|i8|q8_0|q4_0)")
    ap.add_argument(
        "--speculative",
        default="ngram",
        choices=("off", "ngram", "layerskip"),
        help="Speculative decoding mode (default: ngram)",
    )
    ap.add_argument(
        "--script",
        default=None,
        help="Pipe-separated turns/commands for non-interactive testing (e.g. 'Hi|/stats|Bye')",
    )
    args = ap.parse_args(argv)

    with asmie.AsmieModel(args.model) as model:
        with asmie.AsmieContext(
            model,
            max_seq_len=args.ring_cap,
            max_batch_tokens=32,
            kv_dtype=args.kv_dtype,
            kv_sink_len=args.sink_len,
            speculative=args.speculative,
        ) as ctx:
            print(
                f"=== ASMIE Python Streaming Chat (backend={ctx.backend_name}, "
                f"spec={args.speculative}, kv={args.kv_dtype}, ring={args.ring_cap}) ==="
            )
            sess = ChatSession(model, ctx, args.system, args.max_tokens, args.temp)

            def dispatch(line: str) -> bool:
                s = line.strip()
                if not s:
                    return True
                if s in ("/quit", "/exit"):
                    return False
                if s == "/reset":
                    sess.reset()
                    return True
                if s == "/stats":
                    sess.print_stats()
                    return True
                sess.send(s)
                return True

            if args.script is not None:
                for item in args.script.split("|"):
                    if not dispatch(item):
                        break
            else:
                print("Type a message, or /reset, /stats, /quit.")
                while True:
                    try:
                        line = input("> ")
                    except EOFError:
                        break
                    if not dispatch(line):
                        break

            sess.print_stats()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
