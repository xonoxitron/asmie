#!/usr/bin/env python3
"""
ASMIE - Version Parity, ABI Export Parity, Action SHA Pinning & Em-Dash Hygiene Gate.

Pure Python 3 stdlib check (zero external dependencies) enforcing:
  1. Single source of truth: every build, SDK, tool, deploy, and manifest version
     matches `ASMIE_VERSION_STRING` in `include/asmie/asmie_platform.h`.
  2. Strict 1:1 ABI symbol parity across `ASMIE_API` declarations in
     `include/asmie/*.h`, ELF symbol map `pkg/libasmie.map` (chained
     `ASMIE_0.1..0.5` nodes), and Windows export table `pkg/libasmie.def`.
  3. Supply-chain integrity: every `uses:` entry in `.github/workflows/*.yml`
     is pinned to an immutable 40-character lowercase hexadecimal commit SHA.
  4. Zero `U+2014` em-dashes across tracked source, docs, and workflow files.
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


def _strip_c_comments_and_preproc(txt: str) -> str:
    txt = re.sub(r"/\*.*?\*/", "", txt, flags=re.S)
    txt = re.sub(r"//.*", "", txt)
    # Remove line-continued preprocessor directives
    txt = re.sub(r"^[ \t]*#(?:[^\n]*\\\n)*[^\n]*$", "", txt, flags=re.M)
    return txt


def check_abi_export_parity(maj: int, mn: int) -> tuple[list[str], int]:
    errs: list[str] = []

    # 1. Extract all public ASMIE_API declarations from include/asmie/*.h
    hdr_syms: list[str] = []
    hdr_dir = REPO_ROOT / "include" / "asmie"
    for p in sorted(hdr_dir.glob("*.h")):
        cleaned = _strip_c_comments_and_preproc(p.read_text(encoding="utf-8"))
        for m in re.finditer(r"\bASMIE_API\b([^;]+?);", cleaned, flags=re.S):
            decl = m.group(1)
            fm = re.search(r"([A-Za-z_][A-Za-z0-9_]*)\s*\(", decl)
            if fm:
                hdr_syms.append(fm.group(1))

    hdr_seen: set[str] = set()
    for sym in hdr_syms:
        if sym in hdr_seen:
            errs.append(f"include/asmie/*.h: duplicate ASMIE_API declaration {sym!r}")
        hdr_seen.add(sym)

    # 2. Parse pkg/libasmie.map (symbols + chained version nodes)
    map_path = REPO_ROOT / "pkg" / "libasmie.map"
    if not map_path.is_file():
        errs.append("pkg/libasmie.map: missing ELF symbol version script")
        return errs, 0

    map_raw = re.sub(r"/\*.*?\*/", "", map_path.read_text(encoding="utf-8"), flags=re.S)
    map_syms = re.findall(r"^\s+([a-z][a-z0-9_]+);", map_raw, flags=re.M)
    map_seen: set[str] = set()
    for sym in map_syms:
        if sym in map_seen:
            errs.append(f"pkg/libasmie.map: duplicate exported symbol {sym!r}")
        map_seen.add(sym)

    if not re.search(r"\blocal:\s*\*\s*;", map_raw):
        errs.append("pkg/libasmie.map: missing `local: *;` default symbol hiding rule")

    # Verify chained version nodes ASMIE_0.1 .. ASMIE_<maj>.<mn>
    if maj == 0:
        if not re.search(r"\bASMIE_0\.1\s*\{", map_raw):
            errs.append("pkg/libasmie.map: missing root version node ASMIE_0.1")
        for v in range(2, mn + 1):
            prev_v = v - 1
            pat = rf"\bASMIE_0\.{v}\s*\{{.*?\}}\s*ASMIE_0\.{prev_v}\s*;"
            if not re.search(pat, map_raw, flags=re.S):
                errs.append(
                    f"pkg/libasmie.map: missing or unchained node ASMIE_0.{v} -> ASMIE_0.{prev_v}"
                )

    # 3. Parse pkg/libasmie.def (Windows DLL EXPORTS)
    def_path = REPO_ROOT / "pkg" / "libasmie.def"
    if not def_path.is_file():
        errs.append("pkg/libasmie.def: missing Windows DLL export definition file")
        return errs, len(map_seen)

    def_lines = def_path.read_text(encoding="utf-8").splitlines()
    has_library = False
    has_exports = False
    def_syms: list[str] = []
    for raw_ln in def_lines:
        ln = raw_ln.split(";", 1)[0].strip()
        if not ln:
            continue
        if ln.startswith("LIBRARY "):
            has_library = True
            continue
        if ln == "EXPORTS":
            has_exports = True
            continue
        if has_exports:
            tok = ln.split()[0]
            def_syms.append(tok)

    if not has_library or not has_exports:
        errs.append("pkg/libasmie.def: must declare both `LIBRARY` and `EXPORTS` sections")

    def_seen: set[str] = set()
    for sym in def_syms:
        if sym in def_seen:
            errs.append(f"pkg/libasmie.def: duplicate exported symbol {sym!r}")
        def_seen.add(sym)

    # 4. Enforce exact 1:1 parity across headers <-> libasmie.map <-> libasmie.def
    for sym in sorted(hdr_seen - map_seen):
        errs.append(f"ABI drift: {sym!r} declared ASMIE_API in include/asmie/*.h but missing from pkg/libasmie.map")
    for sym in sorted(map_seen - hdr_seen):
        errs.append(f"ABI drift: {sym!r} exported in pkg/libasmie.map but not declared ASMIE_API in include/asmie/*.h")
    for sym in sorted(map_seen - def_seen):
        errs.append(f"ABI drift: {sym!r} exported in pkg/libasmie.map but missing from pkg/libasmie.def")
    for sym in sorted(def_seen - map_seen):
        errs.append(f"ABI drift: {sym!r} exported in pkg/libasmie.def but missing from pkg/libasmie.map")

    return errs, len(hdr_seen)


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
        ".md", ".txt", ".svg", ".in", ".map", ".def", ".ld", ".service",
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
    abi_errs, n_syms = check_abi_export_parity(maj, mn)
    errs.extend(abi_errs)
    errs.extend(check_action_sha_pins())
    errs.extend(check_em_dashes())
    if errs:
        for e in errs:
            print(f"[FAIL] {e}", file=sys.stderr)
        return 1
    print(
        f"[OK] ASMIE v{ver} version parity, 1:1 ABI parity ({n_syms} ASMIE_API <-> "
        f"libasmie.map <-> libasmie.def), 40-char Action SHA pins, and zero U+2014 em-dash checks PASSED!"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
