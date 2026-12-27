#!/usr/bin/env python3
"""
ASMIE - Assembly Inference Engine
tools/asmie_up.py - Zero-Dependency Model Picker, Hardware Advisor & Launcher

Pure Python 3 standard-library CLI (ZERO external pip packages).
Subcommands:
  doctor     Probe host CPU/ISA/RAM/toolchains and suggest the optimal ASMIE tier.
  catalog    List curated models across all 5 tiers (nano-mcu to server-moe).
  recommend  Rank best-fit models for host or target hardware + use-case.
  pull       Generate offline demo models or download/convert remote checkpoints.
  run        Launch inference via asmie-cli (auto-generating demo-micro if needed).
  serve      Launch the OpenAI + Ollama compatible HTTP sidecar server.
  wizard     Interactive (or --yes non-interactive) hardware + model picker.
  --selftest Offline deterministic verification of all subcommands and catalog.
"""

import argparse
import ctypes
import hashlib
import json
import os
import platform
import re
import shutil
import subprocess
import sys
import tempfile
import urllib.error
import urllib.parse
import urllib.request

TOOLS_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.abspath(os.path.join(TOOLS_DIR, ".."))
CATALOG_PATH = os.path.join(TOOLS_DIR, "model_catalog.json")
ASMIE_UP_VERSION = "0.4.1"

VALID_TIERS = (
    "nano-mcu",
    "cellular-iot-modem",
    "embedded-sbc",
    "laptop-edge",
    "server-moe",
)

VALID_USE_CASES = (
    "mcu",
    "iot",
    "chat",
    "code",
    "agent",
    "rag",
    "reasoning",
    "vision",
)

TIER_ORDER = {t: idx for idx, t in enumerate(VALID_TIERS)}


# ============================================================================
# Catalog Loading & Validation
# ============================================================================

def load_catalog(path=CATALOG_PATH):
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    if not isinstance(data, dict) or "models" not in data or "tiers" not in data:
        raise ValueError("Invalid ASMIE model catalog structure")
    return data


def default_cache_dir():
    env_dir = os.environ.get("ASMIE_CACHE_DIR")
    if env_dir:
        return os.path.abspath(env_dir)
    if os.name == "nt":
        base = os.environ.get("LOCALAPPDATA") or os.path.expanduser("~")
        return os.path.join(base, "asmie", "models")
    xdg = os.environ.get("XDG_CACHE_HOME")
    if xdg:
        return os.path.join(xdg, "asmie", "models")
    return os.path.join(os.path.expanduser("~"), ".cache", "asmie", "models")


def find_asmie_cli():
    env_cli = os.environ.get("ASMIE_CLI_PATH")
    if env_cli and os.path.isfile(env_cli) and os.access(env_cli, os.X_OK):
        return os.path.abspath(env_cli)
    candidates = [
        os.path.join(REPO_ROOT, "build", "native", "asmie-cli"),
        os.path.join(REPO_ROOT, "build", "native", "asmie-cli.exe"),
        os.path.join(REPO_ROOT, "build", "asmie-cli"),
        os.path.join(REPO_ROOT, "build", "asmie-cli.exe"),
    ]
    for cand in candidates:
        if os.path.isfile(cand) and os.access(cand, os.X_OK):
            return cand
    found = shutil.which("asmie-cli")
    return found


def find_sidecar_script():
    cand = os.path.join(REPO_ROOT, "examples", "22_ollama_openai_sidecar", "asmie_sidecar.py")
    return cand if os.path.isfile(cand) else None


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            chunk = f.read(65536)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


# ============================================================================
# Cross-Platform Hardware & Toolchain Probe (doctor)
# ============================================================================

def detect_ram_mb():
    """Return (total_mb, avail_mb) using stdlib/OS primitives only."""
    sys_name = platform.system().lower()
    if sys_name == "linux":
        total_kb = 0
        avail_kb = 0
        try:
            with open("/proc/meminfo", "r", encoding="utf-8") as f:
                for line in f:
                    if line.startswith("MemTotal:"):
                        total_kb = int(line.split()[1])
                    elif line.startswith("MemAvailable:"):
                        avail_kb = int(line.split()[1])
            if total_kb > 0:
                total_mb = total_kb // 1024
                avail_mb = (avail_kb // 1024) if avail_kb > 0 else total_mb
                return total_mb, avail_mb
        except OSError:
            pass
    elif sys_name == "darwin":
        try:
            out = subprocess.check_output(["sysctl", "-n", "hw.memsize"], text=True, timeout=3).strip()
            total_mb = int(out) // (1024 * 1024)
            return total_mb, total_mb
        except (OSError, ValueError, subprocess.SubprocessError):
            pass
    elif sys_name == "windows":
        try:
            class MEMORYSTATUSEX(ctypes.Structure):
                _fields_ = [
                    ("dwLength", ctypes.c_ulong),
                    ("dwMemoryLoad", ctypes.c_ulong),
                    ("ullTotalPhys", ctypes.c_ulonglong),
                    ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong),
                    ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong),
                    ("ullAvailVirtual", ctypes.c_ulonglong),
                    ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
                ]
            st = MEMORYSTATUSEX()
            st.dwLength = ctypes.sizeof(MEMORYSTATUSEX)
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(st)):
                return int(st.ullTotalPhys // (1024 * 1024)), int(st.ullAvailPhys // (1024 * 1024))
        except Exception:
            pass
    return 4096, 2048


def detect_isa_features(cli_path):
    """Query asmie-cli --host-features --json when built, else fallback to OS probe."""
    if cli_path:
        try:
            proc = subprocess.run(
                [cli_path, "--host-features", "--json"],
                capture_output=True,
                text=True,
                timeout=5,
                check=False,
            )
            if proc.returncode == 0 and proc.stdout.strip().startswith("{"):
                parsed = json.loads(proc.stdout)
                backend = parsed.get("active_backend") or parsed.get("backend") or parsed.get("arch") or "unknown"
                features = parsed.get("isa_features") or parsed.get("features") or []
                return {
                    "source": "asmie-cli",
                    "backend": backend,
                    "features": features,
                    "raw": parsed,
                }
        except (OSError, ValueError, subprocess.SubprocessError):
            pass

    feats = []
    machine = platform.machine().lower()
    if platform.system().lower() == "linux" and os.path.isfile("/proc/cpuinfo"):
        try:
            txt = open("/proc/cpuinfo", "r", encoding="utf-8", errors="ignore").read().lower()
            for token, label in (
                ("avx512_vnni", "avx512_vnni"),
                ("avx512f", "avx512f"),
                ("avx2", "avx2"),
                ("fma", "fma"),
                ("f16c", "f16c"),
                ("sse2", "sse2"),
                ("asimddp", "dotprod"),
                ("i8mm", "i8mm"),
                ("sve2", "sve2"),
                ("asimd", "neon"),
                ("neon", "neon"),
            ):
                if re.search(r"\b" + re.escape(token) + r"\b", txt):
                    feats.append(label)
        except OSError:
            pass
    elif machine in ("arm64", "aarch64"):
        feats.append("neon")
    elif machine in ("x86_64", "amd64"):
        feats.append("sse2")

    return {
        "source": "os-probe",
        "backend": "unbuilt",
        "features": feats,
        "raw": None,
    }


def classify_host_tier(total_ram_mb, machine):
    m = machine.lower()
    if total_ram_mb <= 64:
        return "cellular-iot-modem"
    if total_ram_mb <= 1536 or m.startswith("armv7"):
        return "embedded-sbc"
    if total_ram_mb >= 32768:
        return "server-moe"
    return "laptop-edge"


def suggest_build_profile(machine):
    m = machine.lower()
    if m in ("x86_64", "amd64", "arm64", "aarch64"):
        return "native"
    if m.startswith("armv7"):
        return "armv7"
    return "portable"


def probe_host():
    cli_path = find_asmie_cli()
    total_ram_mb, avail_ram_mb = detect_ram_mb()
    machine = platform.machine() or "unknown"
    isa = detect_isa_features(cli_path)
    tier = classify_host_tier(total_ram_mb, machine)

    tools = {}
    for name in (
        "gcc",
        "clang",
        "cmake",
        "ninja",
        "make",
        "arm-none-eabi-gcc",
        "aarch64-linux-gnu-gcc",
        "qemu-system-arm",
        "qemu-aarch64-static",
        "node",
        "bun",
        "go",
        "cargo",
        "python3",
    ):
        tools[name] = shutil.which(name) is not None

    artifacts = {
        "asmie_cli": cli_path,
        "libasmie_static": os.path.isfile(os.path.join(REPO_ROOT, "build", "native", "libasmie.a")),
        "libasmie_shared": os.path.isfile(os.path.join(REPO_ROOT, "build", "native", "libasmie.so")),
        "mcu_cm0plus_elf": os.path.isfile(os.path.join(REPO_ROOT, "build", "mcu", "asmie_cm0plus.elf")),
        "sidecar_py": find_sidecar_script() is not None,
    }

    return {
        "version": ASMIE_UP_VERSION,
        "os": platform.system(),
        "release": platform.release(),
        "arch": machine,
        "cpu_cores": os.cpu_count() or 1,
        "ram_total_mb": total_ram_mb,
        "ram_avail_mb": avail_ram_mb,
        "isa": isa,
        "detected_tier": tier,
        "recommended_profile": suggest_build_profile(machine),
        "tools": tools,
        "artifacts": artifacts,
        "cache_dir": default_cache_dir(),
    }


# ============================================================================
# Recommendation Scoring Engine
# ============================================================================

def pick_speed_estimate(model, target_tier, isa_features):
    est = model.get("speed_estimates") or {}
    feats_lower = [str(f).lower() for f in (isa_features or [])]
    has_avx512 = any("avx512" in f for f in feats_lower)
    has_sve2 = any("sve2" in f for f in feats_lower)
    if target_tier == "nano-mcu":
        for k in ("cortex_m0plus_48mhz", "cortex_m4f_168mhz"):
            if k in est:
                return est[k], k
    elif target_tier == "cellular-iot-modem":
        for k in ("cortex_m4f_168mhz", "nrf9160_m33", "esp32_c3_rv32"):
            if k in est:
                return est[k], k
    elif target_tier == "embedded-sbc":
        for k in ("pi_zero_2w_a53", "pi_5_a76", "armv7_neon_sbc"):
            if k in est:
                return est[k], k
    elif target_tier == "server-moe":
        if has_sve2 and "graviton4_sve2" in est:
            return est["graviton4_sve2"], "graviton4_sve2"
        if has_avx512 and "x86_avx512_server" in est:
            return est["x86_avx512_server"], "x86_avx512_server"
        for k in ("x86_avx2_laptop", "apple_m_arm64", "x86_avx512_server", "graviton4_sve2"):
            if k in est:
                return est[k], k
    else:
        if has_avx512 and "x86_avx512_server" in est:
            return est["x86_avx512_server"], "x86_avx512_server"
        for k in ("x86_avx2_laptop", "apple_m_arm64", "pi_5_a76"):
            if k in est:
                return est[k], k
    if est:
        k = next(iter(est))
        return est[k], k
    return None, "unknown"


def recommend_models(catalog, target="auto", use_case=None, ram_mb=None,
                     max_disk_mb=None, top=3, host_info=None):
    if host_info is None:
        host_info = probe_host()

    if target is None or target == "auto":
        effective_tier = host_info["detected_tier"]
        effective_ram = host_info["ram_avail_mb"] if ram_mb is None else float(ram_mb)
    else:
        if target not in TIER_ORDER:
            raise ValueError(f"Unknown target tier: {target!r} (valid: {', '.join(VALID_TIERS)})")
        effective_tier = target
        tier_meta = catalog["tiers"][effective_tier]
        effective_ram = float(tier_meta["ram_budget_mb"]) if ram_mb is None else float(ram_mb)

    if use_case is not None and use_case not in VALID_USE_CASES:
        raise ValueError(f"Unknown use-case: {use_case!r} (valid: {', '.join(VALID_USE_CASES)})")

    isa_feats = host_info.get("isa", {}).get("features", [])
    target_idx = TIER_ORDER[effective_tier]
    scored = []

    for m in catalog["models"]:
        m_tier = m["tier"]
        m_idx = TIER_ORDER[m_tier]
        m_ram = float(m["ram_mb"])
        m_disk = float(m["disk_mb"])

        if max_disk_mb is not None and m_disk > float(max_disk_mb):
            continue

        # Enforce hard hardware memory envelope
        if effective_tier in ("nano-mcu", "cellular-iot-modem"):
            if m_idx > target_idx:
                continue
        else:
            if m_ram > effective_ram * 1.05:
                continue

        score = 0.0
        reasons = []

        # Tier alignment
        if m_tier == effective_tier:
            score += 45.0
            reasons.append(f"exact tier match ({effective_tier})")
        elif m_idx == target_idx - 1:
            score += 22.0
            reasons.append(f"fast lightweight fit ({m_tier})")
        elif m_idx < target_idx - 1:
            score += 5.0
        else:
            score -= 10.0

        # Use-case alignment
        if use_case:
            if use_case in m.get("use_cases", []):
                score += 40.0
                reasons.append(f"supports {use_case}")
            else:
                score -= 25.0

        # Native BitNet 1.58-bit T-MAC LUT & OCP MXFP4 bonuses
        if m.get("quant") == "TQ1_58" and effective_tier in ("laptop-edge", "embedded-sbc"):
            score += 12.0
            reasons.append("native 1.58-bit T-MAC LUT")
        if m.get("quant") == "MXFP4" and effective_tier in ("laptop-edge", "server-moe"):
            score += 12.0
            reasons.append("native OCP MXFP4 4-bit blocks")
        if m.get("quant") == "TQ2" and effective_tier == "nano-mcu":
            score += 20.0
            reasons.append("2-bit zero-float XIP")
        m_feats = set(m.get("features") or [])
        if "gated-deltanet" in m_feats:
            score += 6.0
            reasons.append("O(1) Gated DeltaNet recurrent state")
        if "irope-nope" in m_feats:
            score += 4.0
            reasons.append("iRoPE interleaved NoPE long context")

        # Memory utilization sweet spot (avoid either over-tight or vastly under-sized)
        if effective_ram > 0 and m_ram > 0:
            ratio = m_ram / effective_ram
            if 0.05 <= ratio <= 0.70:
                score += 10.0
                reasons.append("comfortable RAM headroom")
            elif ratio <= 0.90:
                score += 4.0

        hints = []
        if "turboquant-kv" in m_feats or int(m.get("context_length", 0)) >= 32768:
            hints.append("TurboQuant 3-bit KV cuts long-context KV RAM ~5.3x (--kv-type turboquant)")
        if m.get("quant") == "MXFP4":
            hints.append("Native OCP MXFP4 (17B/32-elem E8M0+E2M1) weights with hardware AVX2/NEON dequant")
        elif m.get("quant") == "TQ1_58":
            hints.append("Native 1.58-bit T-MAC LUT kernels (zero float multiplies)")

        speed_val, speed_ref = pick_speed_estimate(m, effective_tier, isa_feats)
        scored.append({
            "score": round(score, 2),
            "model": m,
            "estimated_tok_s": speed_val,
            "speed_profile": speed_ref,
            "reasons": reasons,
            "hints": hints,
        })

    scored.sort(key=lambda item: (-item["score"], item["model"]["ram_mb"]))
    return {
        "target_tier": effective_tier,
        "use_case": use_case,
        "ram_budget_mb": effective_ram,
        "recommendations": scored[: max(1, int(top))],
    }


# ============================================================================
# Model Acquisition / Pull & Conversion
# ============================================================================

def sanitize_filename(name):
    cleaned = re.sub(r"[^A-Za-z0-9._-]", "_", name)
    cleaned = cleaned.lstrip(".")
    if not cleaned or ".." in cleaned:
        raise ValueError(f"Unsafe output filename derived from {name!r}")
    return cleaned


def resolve_hf_uri(uri):
    """Convert hf://owner/repo/path/to/file -> canonical HTTPS resolve URL."""
    rest = uri[len("hf://") :].strip("/")
    parts = rest.split("/")
    if len(parts) < 3:
        raise ValueError(
            "hf:// URI must be hf://<owner>/<repo>/<file_path> "
            "(e.g. hf://Qwen/Qwen2.5-0.5B-Instruct-GGUF/qwen2.5-0.5b-instruct-q4_k_m.gguf)"
        )
    for seg in parts:
        if not seg or seg in (".", ".."):
            raise ValueError(f"Invalid path segment in hf:// URI: {seg!r}")
    owner, repo = parts[0], parts[1]
    rel_file = "/".join(parts[2:])
    return f"https://huggingface.co/{owner}/{repo}/resolve/main/{rel_file}", parts[-1]


class _HttpsOnlyRedirectHandler(urllib.request.HTTPRedirectHandler):
    """Reject HTTP/file/ftp redirect downgrades during remote HTTPS downloads."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        resolved = urllib.parse.urljoin(req.full_url, newurl)
        parsed = urllib.parse.urlparse(resolved)
        if parsed.scheme != "https" or not parsed.netloc:
            raise ValueError(
                f"Refused non-HTTPS redirect from {req.full_url!r} to {resolved!r}"
            )
        return super().redirect_request(req, fp, code, msg, headers, resolved)


def download_https_atomic(url, dest_path):
    parsed = urllib.parse.urlparse(url)
    if parsed.scheme != "https" or not parsed.netloc:
        raise ValueError(f"Only https:// URLs are permitted for remote downloads (got {url!r})")

    parent = os.path.dirname(os.path.abspath(dest_path))
    os.makedirs(parent, exist_ok=True)
    tmp_path = f"{dest_path}.tmp.{os.getpid()}"
    h = hashlib.sha256()
    total = 0
    try:
        req = urllib.request.Request(url, headers={"User-Agent": f"asmie-up/{ASMIE_UP_VERSION}"})
        opener = urllib.request.build_opener(_HttpsOnlyRedirectHandler())
        with opener.open(req, timeout=60) as resp, open(tmp_path, "wb") as out_f:
            while True:
                chunk = resp.read(131072)
                if not chunk:
                    break
                out_f.write(chunk)
                h.update(chunk)
                total += len(chunk)
        os.replace(tmp_path, dest_path)
    except Exception:
        if os.path.exists(tmp_path):
            try:
                os.unlink(tmp_path)
            except OSError:
                pass
        raise
    return total, h.hexdigest()


def run_converter(in_path, out_path, dtype="f32", include_sha256=False, extra_args=None):
    conv_script = os.path.join(TOOLS_DIR, "convert_to_asmie.py")
    cmd = [sys.executable, conv_script, in_path, "-o", out_path, "--dtype", dtype]
    if include_sha256:
        cmd.append("--sha256")
    if extra_args:
        cmd.extend(extra_args)
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        raise RuntimeError(f"convert_to_asmie.py failed: {proc.stderr.strip() or proc.stdout.strip()}")
    return proc.stdout.strip()


def generate_builtin_model(kind, out_dir, dtype=None, include_sha256=False):
    os.makedirs(out_dir, exist_ok=True)
    gen_script = os.path.join(TOOLS_DIR, "gen_test_models.py")
    with tempfile.TemporaryDirectory(prefix="asmie_up_gen_") as tmpd:
        proc = subprocess.run(
            [sys.executable, gen_script, "--out-dir", tmpd],
            capture_output=True,
            text=True,
            check=False,
        )
        if proc.returncode != 0:
            raise RuntimeError(f"gen_test_models.py failed: {proc.stderr.strip() or proc.stdout.strip()}")

        if kind in ("demo-micro", "tiny-llama", "tiny_llama"):
            src = os.path.join(tmpd, "tiny_llama_f32.asmie")
            dest_name = "demo_micro.asmie"
            eff_dtype = dtype or "f32"
        elif kind in ("asmie-mcu-micro-42k", "mcu-micro", "builtin://mcu-micro-llm"):
            src = os.path.join(tmpd, "mcu_micro_llm.asmie")
            dest_name = "asmie_mcu_micro_42k.asmie"
            eff_dtype = dtype or "q4_0"
        elif kind in ("bitnet-demo", "bitnet_tq1_58"):
            src = os.path.join(tmpd, "bitnet_tq1_58.asmie")
            dest_name = "bitnet_tq1_58.asmie"
            eff_dtype = dtype or "tq1_58"
        elif kind in ("asmie-nano-tiny", "nano-mcu", "builtin://nano-demo"):
            # Export native ASMN nano blob when --export-nano is supported, else mcu_micro_llm.asmie
            src = os.path.join(tmpd, "mcu_micro_llm.asmie")
            dest_name = "asmie_nano_tiny.asmn"
            dest = os.path.join(out_dir, dest_name)
            conv_script = os.path.join(TOOLS_DIR, "convert_to_asmie.py")
            help_out = subprocess.run(
                [sys.executable, conv_script, "--help"],
                capture_output=True,
                text=True,
                check=False,
            ).stdout
            if "--export-nano" in help_out:
                conv_cmd = [sys.executable, conv_script, src, "-o", dest, "--export-nano"]
                cproc = subprocess.run(conv_cmd, capture_output=True, text=True, check=False)
                if cproc.returncode == 0 and os.path.isfile(dest):
                    return {
                        "id": "asmie-nano-tiny",
                        "source": "builtin://nano-demo",
                        "path": dest,
                        "size_bytes": os.path.getsize(dest),
                        "sha256": sha256_file(dest),
                        "format": "asmn",
                    }
            # Fallback before --export-nano lands
            dest = os.path.join(out_dir, "asmie_mcu_micro_42k.asmie")
            shutil.copy2(src, dest)
            return {
                "id": "asmie-nano-tiny",
                "source": "builtin://nano-demo",
                "path": dest,
                "size_bytes": os.path.getsize(dest),
                "sha256": sha256_file(dest),
                "format": "asmie",
            }
        else:
            raise ValueError(f"Unknown built-in model: {kind!r}")

        dest = os.path.join(out_dir, dest_name)
        if include_sha256 or (dtype is not None):
            run_converter(src, dest, dtype=eff_dtype, include_sha256=include_sha256)
        else:
            tmp_dest = f"{dest}.tmp.{os.getpid()}"
            shutil.copy2(src, tmp_dest)
            os.replace(tmp_dest, dest)

        return {
            "id": kind,
            "source": f"builtin://{kind}",
            "path": dest,
            "size_bytes": os.path.getsize(dest),
            "sha256": sha256_file(dest),
            "format": "asmie",
            "embedded_sha256": bool(include_sha256),
        }


def pull_model(target_ref, catalog, out_dir=None, convert_asmie=False,
               dtype="q4_0", include_sha256=False):
    dest_dir = os.path.abspath(out_dir or default_cache_dir())
    os.makedirs(dest_dir, exist_ok=True)

    # 1. Built-in synthetic offline models
    builtin_aliases = {
        "demo-micro",
        "tiny-llama",
        "tiny_llama",
        "bitnet-demo",
        "mcu-micro",
        "nano-mcu",
        "asmie-nano-tiny",
        "asmie-mcu-micro-42k",
    }
    if target_ref in builtin_aliases:
        req_dtype = dtype if convert_asmie else None
        return generate_builtin_model(target_ref, dest_dir, dtype=req_dtype, include_sha256=include_sha256)

    # 2. Local filesystem file
    if os.path.isfile(target_ref):
        abs_src = os.path.abspath(target_ref)
        base = sanitize_filename(os.path.basename(abs_src))
        if convert_asmie:
            stem = os.path.splitext(base)[0]
            out_path = os.path.join(dest_dir, f"{stem}_{dtype}.asmie")
            run_converter(abs_src, out_path, dtype=dtype, include_sha256=include_sha256)
            return {
                "id": stem,
                "source": abs_src,
                "path": out_path,
                "size_bytes": os.path.getsize(out_path),
                "sha256": sha256_file(out_path),
                "format": "asmie",
                "converted": True,
                "embedded_sha256": bool(include_sha256),
            }
        out_path = os.path.join(dest_dir, base)
        if os.path.abspath(out_path) != abs_src:
            tmp_dest = f"{out_path}.tmp.{os.getpid()}"
            shutil.copy2(abs_src, tmp_dest)
            os.replace(tmp_dest, out_path)
        return {
            "id": os.path.splitext(base)[0],
            "source": abs_src,
            "path": out_path,
            "size_bytes": os.path.getsize(out_path),
            "sha256": sha256_file(out_path),
            "converted": False,
        }

    # 3. Reject unsafe schemes explicitly
    if "://" in target_ref and not target_ref.startswith(("https://", "hf://")):
        raise ValueError(f"Unsupported or unsafe URL scheme in {target_ref!r}; only https:// and hf:// are allowed")

    # 4. hf:// URI or direct https:// URL
    url = None
    fname = None
    model_id = target_ref

    if target_ref.startswith("hf://"):
        url, raw_fname = resolve_hf_uri(target_ref)
        fname = sanitize_filename(raw_fname)
    elif target_ref.startswith("https://"):
        url = target_ref
        path_part = urllib.parse.urlparse(url).path.rstrip("/")
        raw_fname = os.path.basename(path_part) or "model.bin"
        fname = sanitize_filename(raw_fname)
    else:
        # 5. Catalog ID lookup
        if ".." in target_ref or "/" in target_ref or "\\" in target_ref:
            raise ValueError(f"Unknown model or unsafe path: {target_ref!r}")
        entry = None
        for m in catalog["models"]:
            if m["id"] == target_ref:
                entry = m
                break
        if entry is None:
            raise ValueError(f"Model ID {target_ref!r} not found in catalog (run 'asmie-up catalog' to list)")
        u = entry["upstream_url"]
        if u.startswith("builtin://"):
            req_dtype = dtype if convert_asmie else None
            return generate_builtin_model(entry["id"], dest_dir, dtype=req_dtype, include_sha256=include_sha256)
        if not re.search(r"\.(gguf|safetensors|onnx|bin|asmie|asmn)$", u, re.IGNORECASE):
            raise RuntimeError(
                f"Catalog model '{entry['id']}' points to a repository page ({u}). "
                f"Pass a specific checkpoint file via hf://<owner>/<repo>/<file.gguf> or a local path."
            )
        url = u
        fname = sanitize_filename(os.path.basename(urllib.parse.urlparse(u).path))
        model_id = entry["id"]

    dest_path = os.path.join(dest_dir, fname)
    size_bytes, digest = download_https_atomic(url, dest_path)

    if convert_asmie and not dest_path.endswith(".asmie"):
        stem = os.path.splitext(fname)[0]
        asmie_path = os.path.join(dest_dir, f"{stem}_{dtype}.asmie")
        run_converter(dest_path, asmie_path, dtype=dtype, include_sha256=include_sha256)
        return {
            "id": model_id,
            "source": url,
            "raw_path": dest_path,
            "path": asmie_path,
            "size_bytes": os.path.getsize(asmie_path),
            "sha256": sha256_file(asmie_path),
            "format": "asmie",
            "converted": True,
            "embedded_sha256": bool(include_sha256),
        }

    return {
        "id": model_id,
        "source": url,
        "path": dest_path,
        "size_bytes": size_bytes,
        "sha256": digest,
        "converted": False,
    }


# ============================================================================
# CLI Subcommand Handlers
# ============================================================================

def cmd_doctor(args, catalog):
    info = probe_host()
    rec = recommend_models(catalog, target="auto", top=1, host_info=info)
    top_id = rec["recommendations"][0]["model"]["id"] if rec["recommendations"] else "demo-micro"
    info["top_recommendation"] = top_id

    if args.json:
        print(json.dumps(info, indent=2))
        return 0

    print(f"ASMIE Doctor v{ASMIE_UP_VERSION}")
    print(f"  Host OS / Arch    : {info['os']} ({info['arch']}), {info['cpu_cores']} CPU cores")
    print(f"  Memory            : {info['ram_avail_mb']} MB available / {info['ram_total_mb']} MB total")
    feats = ", ".join(info["isa"]["features"]) or "portable-c99"
    print(f"  ISA Probe ({info['isa']['source']}) : backend={info['isa']['backend']} | features=[{feats}]")
    print(f"  Hardware Tier     : {info['detected_tier']} (recommended build PROFILE={info['recommended_profile']})")
    print(f"  Top Catalog Pick  : {top_id}")
    print(f"  Cache Directory   : {info['cache_dir']}")
    cli_str = info["artifacts"]["asmie_cli"] or "NOT BUILT (run: make PROFILE=native all)"
    print(f"  asmie-cli         : {cli_str}")
    present = [k for k, v in info["tools"].items() if v]
    missing = [k for k, v in info["tools"].items() if not v]
    print(f"  Toolchains OK     : {', '.join(present) or 'none'}")
    if missing:
        print(f"  Optional Missing  : {', '.join(missing)}")
    return 0


def cmd_catalog(args, catalog):
    models = catalog["models"]
    if args.tier:
        if args.tier not in TIER_ORDER:
            print(f"error: unknown tier '{args.tier}' (valid: {', '.join(VALID_TIERS)})", file=sys.stderr)
            return 2
        models = [m for m in models if m["tier"] == args.tier]
    if args.use_case:
        if args.use_case not in VALID_USE_CASES:
            print(f"error: unknown use-case '{args.use_case}' (valid: {', '.join(VALID_USE_CASES)})", file=sys.stderr)
            return 2
        models = [m for m in models if args.use_case in m.get("use_cases", [])]

    if args.json:
        print(json.dumps({"count": len(models), "models": models}, indent=2))
        return 0

    print(f"ASMIE Curated Model Catalog ({len(models)} models across {len(catalog['tiers'])} tiers):")
    print(f"{'ID':<34} {'TIER':<20} {'PARAMS':<23} {'QUANT':<8} {'RAM':<10} {'USE CASES'}")
    print("-" * 116)
    for m in models:
        if m.get("sram_bytes", 0) > 0:
            ram_s = f"{m['sram_bytes']} B"
        else:
            ram_s = f"{m['ram_mb']} MB"
        uc = ",".join(m.get("use_cases", []))
        print(f"{m['id']:<34} {m['tier']:<20} {m['params']:<23} {m['quant']:<8} {ram_s:<10} {uc}")
    return 0


def cmd_recommend(args, catalog):
    try:
        res = recommend_models(
            catalog,
            target=args.target,
            use_case=args.use_case,
            ram_mb=args.ram_mb,
            max_disk_mb=args.max_disk_mb,
            top=args.top,
        )
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    if args.json:
        print(json.dumps(res, indent=2))
        return 0

    uc_str = res["use_case"] or "general"
    print(
        f"ASMIE Recommendations for tier={res['target_tier']} "
        f"(ram_budget={res['ram_budget_mb']} MB, use_case={uc_str}):"
    )
    if not res["recommendations"]:
        print("  No models fit the specified memory/disk constraints.")
        return 1
    for rank, item in enumerate(res["recommendations"], 1):
        m = item["model"]
        spd = f"{item['estimated_tok_s']} tok/s ({item['speed_profile']})" if item["estimated_tok_s"] else "n/a"
        ram_s = f"{m['sram_bytes']} B SRAM" if m.get("sram_bytes", 0) > 0 else f"{m['ram_mb']} MB RAM"
        print(f"  {rank}. {m['id']} [{m['quant']}, {m['params']}, {ram_s}] score={item['score']}")
        print(f"     Speed est : {spd}")
        print(f"     Why       : {', '.join(item['reasons']) or m['summary']}")
        for h in item.get("hints") or []:
            print(f"     Hint      : {h}")
        print(f"     Summary   : {m['summary']}")
        print(f"     Next step : ./scripts/asmie-up pull {m['id']}")
    return 0


def cmd_pull(args, catalog):
    try:
        res = pull_model(
            args.model,
            catalog,
            out_dir=args.out_dir,
            convert_asmie=args.convert_asmie,
            dtype=args.dtype,
            include_sha256=args.sha256,
        )
    except (ValueError, RuntimeError, OSError, urllib.error.URLError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1

    if args.json:
        print(json.dumps(res, indent=2))
    else:
        print(
            f"[asmie-up] Ready: {res['path']} ({res['size_bytes']} bytes, sha256={res['sha256']})"
        )
    return 0


def resolve_run_model_path(model_ref, catalog, cache_dir):
    if os.path.isfile(model_ref):
        return os.path.abspath(model_ref)
    if model_ref in ("demo-micro", "bitnet-demo", "asmie-mcu-micro-42k", "mcu-micro", "nano-mcu", "asmie-nano-tiny"):
        info = pull_model(model_ref, catalog, out_dir=cache_dir, convert_asmie=False, include_sha256=False)
        return info["path"]
    # Check cached filename matching catalog ID
    for ext in (".asmie", ".gguf", ".safetensors", ".onnx", ".bin"):
        cand = os.path.join(cache_dir, f"{sanitize_filename(model_ref)}{ext}")
        if os.path.isfile(cand):
            return cand
    # Try catalog lookup
    info = pull_model(model_ref, catalog, out_dir=cache_dir, convert_asmie=False, include_sha256=False)
    return info["path"]


def cmd_run(args, catalog):
    cache_dir = os.path.abspath(args.cache_dir or default_cache_dir())
    if args.model in ("nano-mcu", "asmie-nano-tiny") and not os.path.isfile(args.model):
        nano_bin = os.path.join(REPO_ROOT, "build", "native", "tests", "test_nano")
        if os.path.isfile(nano_bin) and os.access(nano_bin, os.X_OK):
            proc = subprocess.run([nano_bin], check=False)
            return proc.returncode
        # Fallback to running the 42 KB MCU micro-LLM through asmie-cli
        model_ref = "asmie-mcu-micro-42k"
    else:
        model_ref = args.model

    try:
        model_path = resolve_run_model_path(model_ref, catalog, cache_dir)
    except (ValueError, RuntimeError, OSError, urllib.error.URLError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1

    cli = find_asmie_cli()
    if not cli:
        print("error: asmie-cli binary not found. Build it with: make PROFILE=native all", file=sys.stderr)
        return 1

    cmd = [cli, "-m", model_path, "-p", args.prompt, "-n", str(args.max_tokens)]
    if args.json_mode:
        cmd.append("--json-mode")
    if args.sandbox:
        cmd.append("--sandbox")
    if args.zeroize:
        cmd.append("--zeroize")
    if args.profile:
        cmd.append("--profile")
    if args.verify_sha256:
        cmd.extend(["--verify-sha256", args.verify_sha256])
    if args.isa:
        cmd.extend(["--isa", args.isa])
    if getattr(args, "kv_type", None):
        cmd.extend(["--kv-type", args.kv_type])
    if getattr(args, "lora", None):
        cmd.extend(["--lora", args.lora])
    if args.json:
        cmd.append("--json")

    proc = subprocess.run(cmd, check=False)
    return proc.returncode


def cmd_serve(args, catalog):
    cache_dir = os.path.abspath(args.cache_dir or default_cache_dir())
    sidecar = find_sidecar_script()
    try:
        model_path = resolve_run_model_path(args.model, catalog, cache_dir)
    except (ValueError, RuntimeError, OSError, urllib.error.URLError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1

    if not sidecar:
        msg = "examples/22_ollama_openai_sidecar/asmie_sidecar.py not found in workspace"
        if args.dry_run:
            sidecar = os.path.join(REPO_ROOT, "examples", "22_ollama_openai_sidecar", "asmie_sidecar.py")
        else:
            print(f"error: {msg}", file=sys.stderr)
            return 1

    cmd = [
        sys.executable,
        sidecar,
        "--model",
        model_path,
        "--host",
        args.host,
        "--port",
        str(args.port),
    ]
    if args.sandbox:
        cmd.append("--sandbox")

    if args.dry_run:
        payload = {"command": cmd, "model": model_path, "host": args.host, "port": args.port}
        if args.json:
            print(json.dumps(payload, indent=2))
        else:
            print(" ".join(cmd))
        return 0

    proc = subprocess.run(cmd, check=False)
    return proc.returncode


def cmd_wizard(args, catalog):
    host = probe_host()
    target = args.target or host["detected_tier"]
    use_case = args.use_case or "chat"

    interactive = (not args.yes) and sys.stdin.isatty()
    if interactive:
        print(f"ASMIE Setup Wizard v{ASMIE_UP_VERSION}")
        print(f"Detected host: {host['os']} {host['arch']}, {host['ram_avail_mb']} MB RAM -> tier '{target}'")
        raw_t = input(f"Target tier [{'/'.join(VALID_TIERS)}] (default: {target}): ").strip()
        if raw_t:
            target = raw_t
        raw_u = input(f"Primary use-case [{'/'.join(VALID_USE_CASES)}] (default: {use_case}): ").strip()
        if raw_u:
            use_case = raw_u

    try:
        rec = recommend_models(catalog, target=target, use_case=use_case, top=3, host_info=host)
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    best = rec["recommendations"][0]["model"] if rec["recommendations"] else None
    result = {
        "host": {
            "os": host["os"],
            "arch": host["arch"],
            "ram_avail_mb": host["ram_avail_mb"],
            "detected_tier": host["detected_tier"],
        },
        "selected_target": target,
        "selected_use_case": use_case,
        "best_model": best["id"] if best else None,
        "recommendations": rec["recommendations"],
        "next_commands": [
            f"./scripts/asmie-up pull {best['id']}" if best else "./scripts/asmie-up pull demo-micro",
            "./scripts/asmie-up run demo-micro --prompt 'Hello ASMIE' --max-tokens 16",
            "./scripts/asmie-up serve demo-micro --port 11434",
        ],
    }

    if args.json:
        print(json.dumps(result, indent=2))
        return 0

    print(f"ASMIE Wizard Recommendation (target={target}, use_case={use_case}):")
    if best:
        print(f"  Best Fit : {best['id']} ({best['name']}, {best['quant']}, {best['params']})")
        print(f"  Summary  : {best['summary']}")
    print("  Next Commands:")
    for c in result["next_commands"]:
        print(f"    {c}")
    return 0


# ============================================================================
# Offline Deterministic Self-Test (--selftest)
# ============================================================================

def run_selftest():
    checks = 0

    def assert_ok(cond, label):
        nonlocal checks
        if not cond:
            raise AssertionError(f"selftest failed: {label}")
        checks += 1

    # 1. Validate catalog structure, 18 models, all 5 tiers, all 8 use-cases, zero em/en-dashes
    raw_txt = open(CATALOG_PATH, "r", encoding="utf-8").read()
    assert_ok("\u2014" not in raw_txt and "\u2013" not in raw_txt, "catalog zero em/en-dashes")
    catalog = load_catalog()
    assert_ok(catalog.get("version") == ASMIE_UP_VERSION, f"catalog version {ASMIE_UP_VERSION}")
    assert_ok(len(catalog["models"]) == 18, f"catalog has 18 models (got {len(catalog['models'])})")
    seen_tiers = {m["tier"] for m in catalog["models"]}
    assert_ok(set(VALID_TIERS).issubset(seen_tiers), "all 5 tiers represented")
    seen_ucs = set()
    seen_ids = set()
    for m in catalog["models"]:
        assert_ok(m["id"] not in seen_ids, f"unique id {m['id']}")
        seen_ids.add(m["id"])
        assert_ok(m["ram_mb"] > 0 and m["disk_mb"] > 0, f"positive budgets {m['id']}")
        assert_ok(m["upstream_url"].startswith(("https://", "builtin://")), f"valid url {m['id']}")
        seen_ucs.update(m["use_cases"])
    assert_ok(set(VALID_USE_CASES).issubset(seen_ucs), "all 8 use-cases represented")
    for frontier_id in (
        "qwen3-0.6b-q4k",
        "qwen3-next-80b-a3b-q4k",
        "gemma-3-4b-q4k",
        "llama-4-scout-17b-16e-q4k",
        "gpt-oss-20b-mxfp4",
    ):
        assert_ok(frontier_id in seen_ids, f"frontier 2026 model present: {frontier_id}")

    # 2. Doctor probe
    host = probe_host()
    assert_ok(host["cpu_cores"] >= 1 and host["ram_total_mb"] > 0, "doctor host probe")
    assert_ok(host["detected_tier"] in VALID_TIERS, "doctor tier valid")
    if host["isa"]["source"] == "asmie-cli":
        assert_ok(host["isa"]["backend"] != "unknown", "doctor parsed active_backend")
        assert_ok(len(host["isa"]["features"]) >= 1, "doctor parsed isa_features")

    # 3. Recommendations across all 5 tiers + v0.4.0 TurboQuant/MXFP4/vision hints
    for tier in VALID_TIERS:
        rec = recommend_models(catalog, target=tier, top=3, host_info=host)
        assert_ok(len(rec["recommendations"]) >= 1, f"recommend for {tier}")
    rec_nano = recommend_models(catalog, target="nano-mcu", use_case="mcu", top=1, host_info=host)
    assert_ok(rec_nano["recommendations"][0]["model"]["id"] == "asmie-nano-tiny", "nano-mcu picks asmie-nano-tiny")
    rec_iot = recommend_models(catalog, target="cellular-iot-modem", use_case="iot", top=1, host_info=host)
    assert_ok(rec_iot["recommendations"][0]["model"]["id"] == "asmie-mcu-micro-42k", "iot modem picks mcu-micro-42k")
    rec_reason = recommend_models(catalog, target="laptop-edge", use_case="reasoning", top=2, host_info=host)
    assert_ok("reasoning" in rec_reason["recommendations"][0]["model"]["use_cases"], "reasoning use-case match")
    rec_vision = recommend_models(catalog, target="laptop-edge", use_case="vision", top=1, host_info=host)
    assert_ok(rec_vision["recommendations"][0]["model"]["id"] == "gemma-3-4b-q4k", "vision picks gemma-3-4b-q4k")
    assert_ok(any("TurboQuant" in h for h in rec_vision["recommendations"][0]["hints"]), "TurboQuant hint emitted")
    rec_mxfp4 = recommend_models(catalog, target="server-moe", use_case="reasoning", ram_mb=16384, top=1, host_info=host)
    assert_ok(rec_mxfp4["recommendations"][0]["model"]["id"] == "gpt-oss-20b-mxfp4", "16GB server reasoning picks gpt-oss-20b-mxfp4")
    assert_ok(any("MXFP4" in h for h in rec_mxfp4["recommendations"][0]["hints"]), "MXFP4 hint emitted")

    # 4. Offline pull + SHA-256 + local GGUF -> .asmie conversion
    with tempfile.TemporaryDirectory(prefix="asmie_up_self_") as tmpd:
        res_demo = pull_model("demo-micro", catalog, out_dir=tmpd, convert_asmie=False, include_sha256=True)
        assert_ok(os.path.isfile(res_demo["path"]), "pull demo-micro created file")
        assert_ok(sha256_file(res_demo["path"]) == res_demo["sha256"], "pull demo-micro sha256 match")

        # Generate full 5-format test dir and convert local GGUF via pull --convert-asmie --sha256
        gen_dir = os.path.join(tmpd, "gen")
        gen_script = os.path.join(TOOLS_DIR, "gen_test_models.py")
        gproc = subprocess.run([sys.executable, gen_script, "--out-dir", gen_dir], capture_output=True, text=True, check=False)
        assert_ok(gproc.returncode == 0, "gen_test_models succeeded")
        gguf_path = os.path.join(gen_dir, "tiny_llama.gguf")
        res_conv = pull_model(gguf_path, catalog, out_dir=tmpd, convert_asmie=True, dtype="q8_0", include_sha256=True)
        assert_ok(os.path.isfile(res_conv["path"]) and res_conv["converted"], "local GGUF pull+convert")
        data = open(res_conv["path"], "rb").read()
        assert_ok(data[:4] == b"ASMI", "converted magic ASMI")
        assert_ok(hashlib.sha256(data[:-32]).digest() == data[-32:], "converted trailing SHA-256 valid")

        # 4b. Offline pull asmie-nano-tiny -> ASMN blob with valid header & CRC32
        res_nano = pull_model("asmie-nano-tiny", catalog, out_dir=tmpd)
        assert_ok(os.path.isfile(res_nano["path"]) and res_nano["format"] == "asmn", "pull asmie-nano-tiny -> ASMN")
        ndata = open(res_nano["path"], "rb").read()
        assert_ok(len(ndata) > 32 and ndata[:4] == b"ASMN", "ASMN magic valid")
        import struct, zlib
        n_data_bytes, n_crc = struct.unpack_from("<II", ndata, 24)
        assert_ok(32 + n_data_bytes == len(ndata), "ASMN data_bytes exact")
        assert_ok((zlib.crc32(ndata[32:]) & 0xFFFFFFFF) == n_crc, "ASMN CRC32 valid")

        # 5. Security guards: reject file:// URL, path traversal, and HTTPS->HTTP redirects
        rejected_file = False
        try:
            pull_model("file:///etc/passwd", catalog, out_dir=tmpd)
        except ValueError:
            rejected_file = True
        assert_ok(rejected_file, "reject file:// scheme")

        rejected_trav = False
        try:
            pull_model("../../etc/passwd", catalog, out_dir=tmpd)
        except ValueError:
            rejected_trav = True
        assert_ok(rejected_trav, "reject path traversal model id")

        redir_handler = _HttpsOnlyRedirectHandler()
        base_req = urllib.request.Request("https://huggingface.co/owner/repo/resolve/main/m.gguf")
        rejected_http_redir = False
        try:
            redir_handler.redirect_request(base_req, None, 302, "Found", {}, "http://downgrade.example/m.gguf")
        except ValueError:
            rejected_http_redir = True
        assert_ok(rejected_http_redir, "reject https -> http redirect downgrade")

        rejected_file_redir = False
        try:
            redir_handler.redirect_request(base_req, None, 302, "Found", {}, "file:///etc/passwd")
        except ValueError:
            rejected_file_redir = True
        assert_ok(rejected_file_redir, "reject https -> file:// redirect")

        ok_redir = redir_handler.redirect_request(
            base_req, None, 302, "Found", {}, "https://cdn-lfs.huggingface.co/m.gguf"
        )
        assert_ok(ok_redir is not None and ok_redir.full_url.startswith("https://"), "allow https -> https redirect")

        # 6. Non-interactive wizard & serve --dry-run
        w_proc = subprocess.run(
            [sys.executable, os.path.abspath(__file__), "wizard", "--yes", "--json"],
            capture_output=True,
            text=True,
            check=False,
        )
        assert_ok(w_proc.returncode == 0, "wizard --yes --json exit 0")
        w_json = json.loads(w_proc.stdout)
        assert_ok(bool(w_json.get("best_model")), "wizard selected best_model")

        s_proc = subprocess.run(
            [
                sys.executable,
                os.path.abspath(__file__),
                "serve",
                res_demo["path"],
                "--port",
                "11434",
                "--dry-run",
                "--json",
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        assert_ok(s_proc.returncode == 0, "serve --dry-run --json exit 0")
        s_json = json.loads(s_proc.stdout)
        assert_ok(s_json["port"] == 11434, "serve port propagated")

        # 7. Live asmie-cli execution via 'run' if built
        cli = find_asmie_cli()
        if cli:
            r_proc = subprocess.run(
                [
                    sys.executable,
                    os.path.abspath(__file__),
                    "run",
                    res_demo["path"],
                    "--prompt",
                    "hello",
                    "--max-tokens",
                    "6",
                    "--verify-sha256",
                    "embedded",
                    "--zeroize",
                    "--json",
                ],
                capture_output=True,
                text=True,
                check=False,
            )
            assert_ok(r_proc.returncode == 0, f"live run via asmie-cli: {r_proc.stderr}")
            r_json = json.loads(r_proc.stdout)
            assert_ok("tokens_generated" in r_json or "output" in r_json or "text" in r_json, "live run JSON valid")

    print(f"[asmie-up selftest] {checks}/{checks} PASS")
    return 0


# ============================================================================
# Argument Parser & Main Entrypoint
# ============================================================================

def build_parser():
    p = argparse.ArgumentParser(
        prog="asmie-up",
        description="ASMIE Zero-Dependency Model Picker, Hardware Advisor & Launcher",
    )
    p.add_argument("--version", action="version", version=f"asmie-up {ASMIE_UP_VERSION}")
    p.add_argument("--selftest", action="store_true", help="Run offline deterministic self-test suite")
    sub = p.add_subparsers(dest="command")

    # doctor
    p_doc = sub.add_parser("doctor", help="Probe host CPU/ISA/RAM/toolchains and suggest optimal tier")
    p_doc.add_argument("--json", action="store_true", help="Emit structured JSON output")

    # catalog
    p_cat = sub.add_parser("catalog", help="List curated ASMIE models across all 5 hardware tiers")
    p_cat.add_argument("--tier", choices=VALID_TIERS, default=None, help="Filter by hardware tier")
    p_cat.add_argument("--use-case", choices=VALID_USE_CASES, default=None, help="Filter by use-case")
    p_cat.add_argument("--json", action="store_true", help="Emit structured JSON output")

    # recommend
    p_rec = sub.add_parser("recommend", help="Recommend best-fit models for host or target hardware")
    p_rec.add_argument("--target", default="auto", help="Target tier (auto, nano-mcu, cellular-iot-modem, embedded-sbc, laptop-edge, server-moe)")
    p_rec.add_argument("--use-case", default=None, help="Target use-case (mcu, iot, chat, code, agent, rag, reasoning, vision)")
    p_rec.add_argument("--ram-mb", type=float, default=None, help="Override available RAM budget in MB")
    p_rec.add_argument("--max-disk-mb", type=float, default=None, help="Maximum storage footprint in MB")
    p_rec.add_argument("--top", type=int, default=3, help="Number of recommendations to display (default: 3)")
    p_rec.add_argument("--json", action="store_true", help="Emit structured JSON output")

    # pull
    p_pull = sub.add_parser("pull", help="Generate offline demo model or download/convert remote checkpoint")
    p_pull.add_argument("model", help="Catalog ID, demo-micro, nano-mcu, hf://owner/repo/file, https://..., or local path")
    p_pull.add_argument("--out-dir", default=None, help="Destination directory (default: ASMIE cache dir)")
    p_pull.add_argument("--convert-asmie", action="store_true", help="Convert model to native .asmie v1 format")
    p_pull.add_argument("--dtype", choices=("f32", "f16", "q8_0", "q4_0", "tq1_58", "mxfp4"), default="q4_0", help="Target dtype when converting (default: q4_0)")
    p_pull.add_argument("--sha256", action="store_true", help="Append trailing 32B SHA-256 digest (ASMIE_FILE_FLAG_HAS_SHA256)")
    p_pull.add_argument("--json", action="store_true", help="Emit structured JSON output")

    # run
    p_run = sub.add_parser("run", help="Run inference via asmie-cli (auto-bootstraps demo-micro)")
    p_run.add_argument("model", help="Catalog ID, demo-micro, nano-mcu, or local model path")
    p_run.add_argument("--prompt", "-p", default="Hello ASMIE", help="Input prompt")
    p_run.add_argument("--max-tokens", "-n", type=int, default=32, help="Max tokens to generate")
    p_run.add_argument("--json-mode", action="store_true", help="Enable zero-malloc RFC 8259 JSON constrained decoding")
    p_run.add_argument("--sandbox", action="store_true", help="Enable opt-in Linux Landlock+seccomp sandbox")
    p_run.add_argument("--zeroize", action="store_true", help="Zeroize KV cache and activations on exit")
    p_run.add_argument("--profile", action="store_true", help="Enable per-op cycle profiling")
    p_run.add_argument("--verify-sha256", default=None, help="Verify SHA-256 ('embedded' or 64-char hex)")
    p_run.add_argument("--isa", default=None, help="Explicit ISA override")
    p_run.add_argument("--kv-type", choices=("f32", "f16", "i8", "turboquant"), default=None, help="KV cache format (e.g. turboquant for 3-bit FWHT)")
    p_run.add_argument("--lora", default=None, help="Optional hot-swap .asml LoRA adapter path")
    p_run.add_argument("--cache-dir", default=None, help="Override cache directory")
    p_run.add_argument("--json", action="store_true", help="Emit structured JSON from asmie-cli")

    # serve
    p_srv = sub.add_parser("serve", help="Launch OpenAI + Ollama compatible HTTP sidecar server")
    p_srv.add_argument("model", help="Catalog ID, demo-micro, or local model path")
    p_srv.add_argument("--host", default="127.0.0.1", help="Bind host (default: 127.0.0.1)")
    p_srv.add_argument("--port", type=int, default=11434, help="Bind port (default: 11434)")
    p_srv.add_argument("--sandbox", action="store_true", help="Enable opt-in sandbox mode")
    p_srv.add_argument("--cache-dir", default=None, help="Override cache directory")
    p_srv.add_argument("--dry-run", action="store_true", help="Print resolved launch command without starting server")
    p_srv.add_argument("--json", action="store_true", help="Emit JSON for --dry-run")

    # wizard
    p_wiz = sub.add_parser("wizard", help="Guided hardware + use-case model picker")
    p_wiz.add_argument("--yes", "-y", action="store_true", help="Non-interactive mode using auto-detected defaults")
    p_wiz.add_argument("--target", default=None, help="Override target tier")
    p_wiz.add_argument("--use-case", default=None, help="Override use-case")
    p_wiz.add_argument("--json", action="store_true", help="Emit structured JSON output")

    # selftest subcommand alias
    sub.add_parser("selftest", help="Run offline deterministic self-test suite")

    return p


def main(argv=None):
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.selftest or args.command == "selftest":
        return run_selftest()

    if not args.command:
        parser.print_help()
        return 0

    catalog = load_catalog()
    dispatch = {
        "doctor": cmd_doctor,
        "catalog": cmd_catalog,
        "recommend": cmd_recommend,
        "pull": cmd_pull,
        "run": cmd_run,
        "serve": cmd_serve,
        "wizard": cmd_wizard,
    }
    return dispatch[args.command](args, catalog)


if __name__ == "__main__":
    sys.exit(main())
