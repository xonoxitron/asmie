#!/usr/bin/env python3
"""
ASMIE - Version Parity, Action SHA Pinning & Em-Dash Hygiene Gate.

Pure Python 3 stdlib check (zero external dependencies) enforcing:
  1. Single source of truth: every build, SDK, tool, deploy, and manifest version
     matches `ASMIE_VERSION_STRING` in `include/asmie/asmie_platform.h`.
  2. Supply-chain integrity: every `uses:` entry in `.github/workflows/*.yml`
     is pinned to an immutable 40-character hexadecimal commit SHA.
  3. Zero `U+2014` em-dashes across tracked source, docs, and workflow files.
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent


def read_text(rel: str) -> str:
    return (REPO_ROOT / rel).read_text(encoding="utf-8")


def extract_canonical_version() -> tuple[str, int, int, int]:
    hdr = read_text("include/asmie/asmie_platform.h")
    m_maj = re.search(r"^#define\s+ASMIE_VERSION_MAJOR\s+(\d+)", hdr, re.M)
    m_min = re.search(r"^#define\s+ASMIE_VERSION_MINOR\s+(\d+)", hdr, re.M)
    m_pat = re.search(r"^#define\s+ASMIE_VERSION_PATCH\s+(\d+)", hdr, re.M)
    m_str = re.search(r'^#define\s+ASMIE_VERSION_STRING\s+"([^"]+)"', hdr, re.M)
    if not (m_maj and m_min and m_pat and m_str):
        raise SystemExit("ERROR: Failed to parse version macros from include/asmie/asmie_platform.h")
    maj, mn, pat = int(m_maj.group(1)), int(m_min.group(1)), int(m_pat.group(1))
    ver = m_str.group(1)
    if ver != f"{maj}.{mn}.{pat}":
        raise SystemExit(
            f"ERROR: ASMIE_VERSION_STRING ({ver!r}) != {maj}.{mn}.{pat}"
        )
    return ver, maj, mn, pat


def check_versions(ver: str, maj: int, mn: int, pat: int) -> list[str]:
    errs: list[str] = []

    regex_checks = [
        ("Makefile", r"^ASMIE_VERSION\s*:=\s*([0-9]+\.[0-9]+\.[0-9]+)"),
        ("CMakeLists.txt", r"^\s*VERSION\s+([0-9]+\.[0-9]+\.[0-9]+)"),
        ("bindings/python/asmie.py", r'^__version__\s*=\s*"([0-9]+\.[0-9]+\.[0-9]+)"'),
        ("bindings/node/asmie.mjs", r'^export const VERSION\s*=\s*"([0-9]+\.[0-9]+\.[0-9]+)";'),
        ("bindings/rust/Cargo.toml", r'^version\s*=\s*"([0-9]+\.[0-9]+\.[0-9]+)"'),
        ("bindings/rust/src/ffi.rs", r'^pub const ASMIE_VERSION_STRING:\s*&str\s*=\s*"([0-9]+\.[0-9]+\.[0-9]+)";'),
        ("tools/asmie_up.py", r'^ASMIE_UP_VERSION\s*=\s*"([0-9]+\.[0-9]+\.[0-9]+)"'),
        ("examples/22_ollama_openai_sidecar/asmie_sidecar.py", r'^SIDECAR_VERSION\s*=\s*"([0-9]+\.[0-9]+\.[0-9]+)"'),
        ("deploy/Dockerfile", r'org\.opencontainers\.image\.version="([0-9]+\.[0-9]+\.[0-9]+)"'),
        ("deploy/docker-compose.yml", r"image:\s*asmie-sidecar:([0-9]+\.[0-9]+\.[0-9]+)"),
        ("deploy/k8s-sidecar.yaml", r"image:\s*ghcr\.io/xonoxitron/asmie-sidecar:([0-9]+\.[0-9]+\.[0-9]+)"),
        ("deploy/asmie-sidecar.service", r"Description=ASMIE v([0-9]+\.[0-9]+\.[0-9]+)"),
        ("llms.txt", r"^- Version:\s*`([0-9]+\.[0-9]+\.[0-9]+)`"),
    ]
    for rel, pattern in regex_checks:
        txt = read_text(rel)
        m = re.search(pattern, txt, re.M)
        if not m:
            errs.append(f"Version pattern not found in {rel}")
        elif m.group(1) != ver:
            errs.append(f"{rel}: found version {m.group(1)!r}, expected {ver!r}")

    # JSON manifests
    for rel in ("bindings/node/package.json", "tools/model_catalog.json"):
        data = json.loads(read_text(rel))
        if data.get("version") != ver:
            errs.append(f"{rel}: found version {data.get('version')!r}, expected {ver!r}")

    # Rust ffi numeric constants
    ffi_rs = read_text("bindings/rust/src/ffi.rs")
    for name, want in (
        ("ASMIE_VERSION_MAJOR", maj),
        ("ASMIE_VERSION_MINOR", mn),
        ("ASMIE_VERSION_PATCH", pat),
    ):
        m = re.search(rf"^pub const {name}:\s*u32\s*=\s*(\d+);", ffi_rs, re.M)
        if not m or int(m.group(1)) != want:
            errs.append(f"bindings/rust/src/ffi.rs: {name} != {want}")

    # Banner SVGs
    for rel in ("assets/asmie-banner-dark.svg", "assets/asmie-banner-light.svg"):
        if f"v{ver}" not in read_text(rel):
            errs.append(f"{rel}: missing release pill v{ver}")

    return errs


def check_action_sha_pins() -> list[str]:
    errs: list[str] = []
    wf_dir = REPO_ROOT / ".github" / "workflows"
    pin_re = re.compile(r"^[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+(?:/[A-Za-z0-9_.-]+)*@[0-9a-f]{40}$")
    for wf in sorted(wf_dir.glob("*.yml")):
        for lineno, line in enumerate(wf.read_text(encoding="utf-8").splitlines(), 1):
            m = re.match(r"^\s*-?\s*uses:\s*([^\s#]+)", line)
            if not m:
                continue
            ref = m.group(1).strip().strip('"').strip("'")
            if ref.startswith("./"):
                continue
            if not pin_re.match(ref):
                errs.append(f"{wf.relative_to(REPO_ROOT)}:{lineno}: unpinned action {ref!r}")
    return errs


def check_em_dashes() -> list[str]:
    errs: list[str] = []
    skip_dirs = {".git", "build", "target", ".ruff_cache", "__pycache__", "node_modules"}
    text_exts = {
        ".c", ".h", ".hpp", ".cpp", ".S", ".inc", ".wat", ".py", ".sh", ".ps1",
        ".mjs", ".js", ".ts", ".go", ".rs", ".toml", ".json", ".yml", ".yaml",
        ".md", ".txt", ".svg", ".in", ".map", ".ld", ".service",
    }
    for p in REPO_ROOT.rglob("*"):
        if any(part in skip_dirs for part in p.parts):
            continue
        if not p.is_file():
            continue
        if p.suffix not in text_exts and p.name not in ("Makefile", "CMakeLists.txt", "Dockerfile", "LICENSE", "asmie-up"):
            continue
        try:
            content = p.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            continue
        if "\u2014" in content:
            errs.append(f"{p.relative_to(REPO_ROOT)}: contains forbidden U+2014 em-dash")
    return errs


def main() -> int:
    ver, maj, mn, pat = extract_canonical_version()
    errs = []
    errs.extend(check_versions(ver, maj, mn, pat))
    errs.extend(check_action_sha_pins())
    errs.extend(check_em_dashes())
    if errs:
        for e in errs:
            print(f"[FAIL] {e}", file=sys.stderr)
        return 1
    print(f"[OK] ASMIE v{ver} version parity, 40-char Action SHA pins, and zero U+2014 em-dash checks PASSED!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
