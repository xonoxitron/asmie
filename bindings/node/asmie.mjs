/**
 * ASMIE - Assembly Inference Engine (v0.5.0)
 * bindings/node/asmie.mjs - Zero-Dependency Node.js / Bun / Deno ESM SDK,
 * v0.5.0 Acceleration / Benchmark Bridge & WASM SIMD128 Kernels
 *
 * Strictly zero external npm dependencies (100% standard Node/Web built-ins):
 *   1. Typed async CLI bridge over `asmie-cli --json` (hostFeatures, info, verifyModel,
 *      exportAsmie, generate, stream async iterator, embed, nanoBench, LoRA,
 *      TurboQuant KV, prefix save/restore, N-gram speculative decoding).
 *   2. Direct WebAssembly SIMD128 microkernel bridge loading ASMIE's real
 *      `src/kernels/wasm/wasm_simd128.wat` (WASM32) and
 *      `src/kernels/wasm/wasm64_simd128.wat` (WASM64 Memory64) via an embedded
 *      pure-JS spec-exact WAT-to-WASM assembler.
 *   3. Pure-JS zero-dep v0.4.0 frontier & multimodal primitives matching
 *      `include/asmie/asmie_frontier.h` & `include/asmie/asmie_multimodal.h`
 *      (FWHT, TurboQuant 3-bit KV, OCP MXFP4, Gated DeltaNet, Whisper Mel
 *      spectrogram, SigLIP vision patch embedding, cross-modal projector).
 */

import { Buffer } from "node:buffer";
import { spawn } from "node:child_process";
import { createHash } from "node:crypto";
import fs from "node:fs";
import path from "node:path";
import process from "node:process";
import { fileURLToPath } from "node:url";

export const VERSION = "0.5.0";

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);
const REPO_ROOT = path.resolve(__dirname, "../..");
const DEFAULT_WAT32_PATH = path.resolve(REPO_ROOT, "src/kernels/wasm/wasm_simd128.wat");
const DEFAULT_WAT64_PATH = path.resolve(REPO_ROOT, "src/kernels/wasm/wasm64_simd128.wat");

/* ============================================================================
 * 1. Structured Error & Path Discovery
 * ============================================================================ */

export class AsmieError extends Error {
  constructor(message, details = {}) {
    super(message);
    this.name = "AsmieError";
    this.code = details.code ?? "ASMIE_ERROR";
    this.exitCode = details.exitCode ?? null;
    this.stderr = details.stderr ?? "";
    this.missingMask = details.missingMask ?? null;
    this.missingFeatures = details.missingFeatures ?? null;
  }
}

export function resolveCliPath(explicitPath) {
  if (explicitPath) {
    return explicitPath;
  }
  const envCli = process.env.ASMIE_CLI_PATH || process.env.ASMIE_CLI;
  if (envCli) {
    return envCli;
  }
  const exe = process.platform === "win32" ? "asmie-cli.exe" : "asmie-cli";
  const candidates = [
    path.resolve(REPO_ROOT, "build/native", exe),
    path.resolve(REPO_ROOT, "build/release", exe),
    path.resolve(process.cwd(), "build/native", exe),
  ];
  for (const candidate of candidates) {
    if (fs.existsSync(candidate)) {
      return candidate;
    }
  }
  return exe;
}

export function resolveWatPaths(options = {}) {
  return {
    wat32: options.wat32Path ?? DEFAULT_WAT32_PATH,
    wat64: options.wat64Path ?? DEFAULT_WAT64_PATH,
  };
}

function sha256FileHex(filePath) {
  return new Promise((resolve, reject) => {
    const hash = createHash("sha256");
    const rs = fs.createReadStream(filePath);
    rs.on("error", reject);
    rs.on("data", (chunk) => hash.update(chunk));
    rs.on("end", () => resolve(hash.digest("hex")));
  });
}

function parseCliError(stderr, exitCode, fallbackMsg) {
  const trimmed = (stderr || "").trim();
  if (trimmed.startsWith("{")) {
    try {
      const parsed = JSON.parse(trimmed);
      if (parsed && typeof parsed.error === "string") {
        return new AsmieError(
          `${fallbackMsg}: ${parsed.error}`,
          {
            code: parsed.error.toUpperCase(),
            exitCode,
            stderr: trimmed,
            missingMask: parsed.missing_mask ?? null,
            missingFeatures: Array.isArray(parsed.missing_features) ? parsed.missing_features : null,
          }
        );
      }
    } catch {
      // Fall through to plain text error message.
    }
  }
  const msg = trimmed ? `${fallbackMsg}: ${trimmed}` : `${fallbackMsg} (exit code ${exitCode})`;
  return new AsmieError(msg, {
    code: exitCode === 2 ? "USAGE_ERROR" : "RUNTIME_ERROR",
    exitCode,
    stderr: trimmed,
  });
}

function parseStatsFromStderr(stderr) {
  const stats = {};
  if (!stderr) return stats;
  const lines = stderr.split(/\r?\n/);
  for (const line of lines) {
    if (!line.includes("[asmie]")) continue;
    const backendMatch = line.match(/backend=([^\s|]+)/);
    if (backendMatch) stats.backend = backendMatch[1];
    const tokMatch = line.match(/tokens=(\d+)/);
    if (tokMatch) stats.tokens_generated = Number(tokMatch[1]);
    const ttftMatch = line.match(/ttft=([0-9.]+)\s*ms/);
    if (ttftMatch) stats.ttft_ms = Number(ttftMatch[1]);
    const preMatch = line.match(/prefill=([0-9.]+)\s*tok\/s/);
    if (preMatch) stats.prefill_tok_s = Number(preMatch[1]);
    const decMatch = line.match(/decode=([0-9.]+)\s*tok\/s/);
    if (decMatch) stats.decode_tok_s = Number(decMatch[1]);
    const wallMatch = line.match(/wall=([0-9.]+)\s*s/);
    if (wallMatch) stats.wall_s = Number(wallMatch[1]);
    const ramMatch = line.match(/peak_ram=([0-9.]+)\s*KB/);
    if (ramMatch) stats.peak_ram_kb = Number(ramMatch[1]);
  }
  return stats;
}

function buildCommonCliArgs(options, args) {
  if (options.model) {
    args.push("--model", String(options.model));
  }
  if (options.config) {
    args.push("--config", String(options.config));
  }
  if (options.tokenizer) {
    args.push("--tokenizer", String(options.tokenizer));
  }
  if (options.verifySha256) {
    args.push("--verify-sha256", String(options.verifySha256));
  }
  if (options.noMmap) {
    args.push("--no-mmap");
  }
  if (options.streamLayers) {
    args.push("--stream");
  }
  if (options.threads !== undefined && options.threads !== null) {
    args.push("--threads", String(options.threads));
  }
  if (options.isa) {
    args.push("--isa", String(options.isa));
  }
  if (options.kvDtype) {
    args.push("--kv-dtype", String(options.kvDtype));
  }
  if (options.kvType) {
    args.push("--kv-type", String(options.kvType));
  } else if (options.turboquantKv) {
    args.push("--kv-type", "turboquant");
  }
  if (options.lora) {
    args.push("--lora", String(options.lora));
  }
  if (options.loraSha256) {
    args.push("--lora-sha256", String(options.loraSha256));
  }
  if (options.prefixSave) {
    args.push("--prefix-save", String(options.prefixSave));
  }
  if (options.prefixLoad) {
    args.push("--prefix-load", String(options.prefixLoad));
  }
  if (options.sinkLen !== undefined && options.sinkLen !== null) {
    args.push("--sink-len", String(options.sinkLen));
  }
  if (options.ringCap !== undefined && options.ringCap !== null) {
    args.push("--ring-cap", String(options.ringCap));
  }
  if (options.noFused) {
    args.push("--no-fused");
  }
  if (options.repack) {
    args.push("--repack");
  }
  if (options.adaptiveKv) {
    args.push("--adaptive-kv");
  }
}

function buildGenerateCliArgs(options, jsonModeFlag) {
  if (!options || !options.model) {
    throw new AsmieError("generate() / stream() requires options.model", { code: "INVALID_ARG" });
  }
  const args = [];
  buildCommonCliArgs(options, args);

  if (options.prompt !== undefined && options.prompt !== null) {
    args.push("--prompt", String(options.prompt));
  }
  if (options.maxTokens !== undefined && options.maxTokens !== null) {
    args.push("--max-tokens", String(options.maxTokens));
  }
  if (options.temperature !== undefined && options.temperature !== null) {
    args.push("--temp", String(options.temperature));
  }
  if (options.topK !== undefined && options.topK !== null) {
    args.push("--top-k", String(options.topK));
  }
  if (options.topP !== undefined && options.topP !== null) {
    args.push("--top-p", String(options.topP));
  }
  if (options.minP !== undefined && options.minP !== null) {
    args.push("--min-p", String(options.minP));
  }
  if (options.repeatPenalty !== undefined && options.repeatPenalty !== null) {
    args.push("--repeat-penalty", String(options.repeatPenalty));
  }
  if (options.seed !== undefined && options.seed !== null) {
    args.push("--seed", String(options.seed));
  }
  if (options.jsonMode) {
    args.push("--json-mode");
  }
  if (options.speculative) {
    args.push("--speculative", String(options.speculative));
  }
  if (options.specNgram) {
    args.push("--spec-ngram");
  }
  if (options.specTree) {
    args.push("--spec-tree");
  }
  if (options.dryMult !== undefined && options.dryMult !== null) {
    args.push("--dry-mult", String(options.dryMult));
  }
  if (options.xtcProb !== undefined && options.xtcProb !== null) {
    args.push("--xtc-prob", String(options.xtcProb));
  }
  if (options.topNsigma !== undefined && options.topNsigma !== null) {
    args.push("--top-nsigma", String(options.topNsigma));
  }
  if (options.draftModel) {
    args.push("--draft-model", String(options.draftModel));
  }
  if (options.draftK !== undefined && options.draftK !== null) {
    args.push("--draft-k", String(options.draftK));
  }
  if (options.draftLayer !== undefined && options.draftLayer !== null) {
    args.push("--draft-layer", String(options.draftLayer));
  }
  if (options.sandbox) {
    args.push("--sandbox");
  }
  if (options.zeroize) {
    args.push("--zeroize");
  }
  if (options.profile) {
    args.push("--profile");
  }
  if (options.receipt) {
    args.push("--receipt", String(options.receipt));
  }
  if (options.receiptKey) {
    args.push("--receipt-key", String(options.receiptKey));
  }
  if (jsonModeFlag) {
    args.push("--json");
  }
  return args;
}

/* ============================================================================
 * 2. Async CLI Client (`asmie-cli --json` & Live Streaming)
 * ============================================================================ */

export class AsmieClient {
  constructor(options = {}) {
    this._cliPath = resolveCliPath(options.cliPath);
    this._cwd = options.cwd ?? undefined;
    this._env = options.env ? { ...process.env, ...options.env } : process.env;
    this._timeoutMs = options.timeoutMs ?? 120_000;
  }

  get cliPath() {
    return this._cliPath;
  }

  _exec(args, runOptions = {}) {
    const timeoutMs = runOptions.timeoutMs ?? this._timeoutMs;
    const signal = runOptions.signal ?? null;

    return new Promise((resolve, reject) => {
      if (signal && signal.aborted) {
        reject(new AsmieError("ASMIE command aborted", { code: "ABORTED" }));
        return;
      }

      const child = spawn(this._cliPath, args, {
        cwd: this._cwd,
        env: this._env,
        stdio: ["ignore", "pipe", "pipe"],
      });

      const outChunks = [];
      const errChunks = [];
      let settled = false;
      let timer = null;

      const cleanup = () => {
        if (timer !== null) {
          clearTimeout(timer);
          timer = null;
        }
        if (signal) {
          signal.removeEventListener("abort", onAbort);
        }
      };

      const onAbort = () => {
        if (!settled) {
          settled = true;
          cleanup();
          child.kill("SIGTERM");
          reject(new AsmieError("ASMIE command aborted", { code: "ABORTED" }));
        }
      };

      if (signal) {
        signal.addEventListener("abort", onAbort, { once: true });
      }

      if (timeoutMs > 0) {
        timer = setTimeout(() => {
          if (!settled) {
            settled = true;
            cleanup();
            child.kill("SIGKILL");
            reject(
              new AsmieError(`ASMIE CLI timed out after ${timeoutMs} ms`, {
                code: "TIMEOUT",
                stderr: Buffer.concat(errChunks).toString("utf8"),
              })
            );
          }
        }, timeoutMs);
      }

      child.stdout.on("data", (chunk) => outChunks.push(chunk));
      child.stderr.on("data", (chunk) => errChunks.push(chunk));

      child.on("error", (err) => {
        if (!settled) {
          settled = true;
          cleanup();
          reject(
            new AsmieError(`Failed to spawn '${this._cliPath}': ${err.message}`, {
              code: err.code === "ENOENT" ? "CLI_NOT_FOUND" : "SPAWN_ERROR",
            })
          );
        }
      });

      child.on("close", (code) => {
        if (settled) return;
        settled = true;
        cleanup();
        const stdout = Buffer.concat(outChunks).toString("utf8");
        const stderr = Buffer.concat(errChunks).toString("utf8");
        if (code !== 0) {
          reject(parseCliError(stderr, code, "asmie-cli failed"));
          return;
        }
        resolve({ stdout, stderr, exitCode: code });
      });
    });
  }

  async _execJson(args, runOptions = {}) {
    const { stdout, stderr } = await this._exec(args, runOptions);
    try {
      return JSON.parse(stdout);
    } catch (err) {
      throw new AsmieError(`Failed to parse JSON from asmie-cli: ${err.message}`, {
        code: "JSON_PARSE_ERROR",
        stderr,
      });
    }
  }

  async version(runOptions = {}) {
    const { stdout } = await this._exec(["--version"], runOptions);
    return stdout.trim();
  }

  async hostFeatures(options = {}) {
    const args = ["--host-features", "--json"];
    if (options.isa) {
      args.push("--isa", String(options.isa));
    }
    return this._execJson(args, options);
  }

  async info(modelPath = null, options = {}) {
    const args = ["--info", "--json"];
    const merged = modelPath ? { ...options, model: modelPath } : { ...options };
    buildCommonCliArgs(merged, args);
    return this._execJson(args, options);
  }

  async verifyModel(modelPath, expectedSha256 = "embedded", options = {}) {
    if (!modelPath) {
      throw new AsmieError("verifyModel() requires modelPath", { code: "INVALID_ARG" });
    }
    const mode = expectedSha256 === "embedded" ? "embedded" : "pinned";
    const info = await this.info(modelPath, {
      ...options,
      verifySha256: expectedSha256,
    });
    const sha256 = await sha256FileHex(modelPath);
    return {
      verified: true,
      mode,
      sha256,
      file_bytes: info.model ? info.model.file_bytes : fs.statSync(modelPath).size,
      info,
    };
  }

  async exportAsmie(modelPath, outPath, options = {}) {
    if (!modelPath || !outPath) {
      throw new AsmieError("exportAsmie() requires modelPath and outPath", { code: "INVALID_ARG" });
    }
    const args = ["--model", String(modelPath), "--export-asmie", String(outPath), "--json"];
    if (options.sha256) {
      args.push("--export-sha256");
    }
    if (options.config) {
      args.push("--config", String(options.config));
    }
    if (options.tokenizer) {
      args.push("--tokenizer", String(options.tokenizer));
    }
    return this._execJson(args, options);
  }

  async generate(options) {
    const args = buildGenerateCliArgs(options, true);
    return this._execJson(args, options);
  }

  async *stream(options) {
    const args = buildGenerateCliArgs(options, false);
    const signal = options.signal ?? null;
    const includePrompt = Boolean(options.includePrompt);
    const promptStr = options.prompt ? String(options.prompt) : "";

    if (signal && signal.aborted) {
      throw new AsmieError("ASMIE stream aborted", { code: "ABORTED" });
    }

    const child = spawn(this._cliPath, args, {
      cwd: this._cwd,
      env: this._env,
      stdio: ["ignore", "pipe", "pipe"],
    });

    const errChunks = [];
    child.stderr.on("data", (c) => errChunks.push(c));

    let spawnError = null;
    child.on("error", (err) => {
      spawnError = err;
    });

    const exitPromise = new Promise((resolve) => {
      child.on("close", (code) => resolve(code));
    });

    const onAbort = () => {
      child.kill("SIGINT");
    };
    if (signal) {
      signal.addEventListener("abort", onAbort, { once: true });
    }

    const decoder = new TextDecoder("utf-8", { fatal: false });
    let pendingPrefix = !includePrompt && promptStr.length > 0 ? promptStr : "";
    let fullText = "";
    let trailingNewlineBuffered = false;

    try {
      for await (const rawChunk of child.stdout) {
        let piece = decoder.decode(rawChunk, { stream: true });
        if (pendingPrefix.length > 0) {
          if (piece.length <= pendingPrefix.length && pendingPrefix.startsWith(piece)) {
            pendingPrefix = pendingPrefix.slice(piece.length);
            continue;
          }
          if (piece.startsWith(pendingPrefix)) {
            piece = piece.slice(pendingPrefix.length);
            pendingPrefix = "";
          } else {
            pendingPrefix = "";
          }
        }

        if (trailingNewlineBuffered) {
          piece = "\n" + piece;
          trailingNewlineBuffered = false;
        }
        if (piece.endsWith("\n")) {
          piece = piece.slice(0, -1);
          trailingNewlineBuffered = true;
        }
        if (piece.length > 0) {
          fullText += piece;
          yield { chunk: piece, text: fullText, done: false };
        }
      }

      const tail = decoder.decode();
      if (tail.length > 0) {
        let piece = trailingNewlineBuffered ? "\n" + tail : tail;
        trailingNewlineBuffered = false;
        if (piece.endsWith("\n")) {
          piece = piece.slice(0, -1);
        }
        if (piece.length > 0) {
          fullText += piece;
          yield { chunk: piece, text: fullText, done: false };
        }
      }

      const exitCode = await exitPromise;
      const stderr = Buffer.concat(errChunks).toString("utf8");

      if (spawnError) {
        throw new AsmieError(`Failed to spawn '${this._cliPath}': ${spawnError.message}`, {
          code: spawnError.code === "ENOENT" ? "CLI_NOT_FOUND" : "SPAWN_ERROR",
        });
      }
      if (signal && signal.aborted) {
        throw new AsmieError("ASMIE stream aborted", { code: "ABORTED", stderr });
      }
      if (exitCode !== 0) {
        throw parseCliError(stderr, exitCode, "asmie-cli stream failed");
      }

      yield {
        chunk: "",
        text: fullText,
        done: true,
        stats: parseStatsFromStderr(stderr),
      };
    } finally {
      if (signal) {
        signal.removeEventListener("abort", onAbort);
      }
      if (child.exitCode === null) {
        child.kill("SIGTERM");
      }
    }
  }

  async embed(options) {
    if (!options || !options.model) {
      throw new AsmieError("embed() requires options.model", { code: "INVALID_ARG" });
    }
    const args = [];
    buildCommonCliArgs(options, args);
    args.push("--embed", "--json");
    if (options.prompt !== undefined && options.prompt !== null) {
      args.push("--prompt", String(options.prompt));
    }
    if (options.sandbox) {
      args.push("--sandbox");
    }
    if (options.zeroize) {
      args.push("--zeroize");
    }
    return this._execJson(args, options);
  }

  async nanoBench(options = {}) {
    const args = ["--nano-bench", "--json"];
    if (options.tokens !== undefined && options.tokens !== null) {
      args.push("--max-tokens", String(options.tokens));
    }
    if (options.seed !== undefined && options.seed !== null) {
      args.push("--seed", String(options.seed));
    }
    if (options.zeroize) {
      args.push("--zeroize");
    }
    return this._execJson(args, options);
  }

  async prefixSave(options) {
    if (!options || !options.model || !options.prefixSave) {
      throw new AsmieError("prefixSave() requires options.model and options.prefixSave", {
        code: "INVALID_ARG",
      });
    }
    return this.generate({ maxTokens: 0, temperature: 0, ...options });
  }

  async prefixRestore(options) {
    if (!options || !options.model || !options.prefixLoad) {
      throw new AsmieError("prefixRestore() requires options.model and options.prefixLoad", {
        code: "INVALID_ARG",
      });
    }
    return this.generate(options);
  }

  async specNgram(options) {
    if (!options || !options.model) {
      throw new AsmieError("specNgram() requires options.model", { code: "INVALID_ARG" });
    }
    return this.generate({ ...options, specNgram: true });
  }

  async lora(options) {
    if (!options || !options.model || !options.lora) {
      throw new AsmieError("lora() requires options.model and options.lora", {
        code: "INVALID_ARG",
      });
    }
    return this.generate(options);
  }

  async evalEmbedding(options) {
    return this.embed(options);
  }

  async bench(options = {}) {
    const args = ["bench", "--json"];
    if (options.suite) {
      args.push("--suite", String(options.suite));
    }
    if (options.quick) {
      args.push("--quick");
    }
    if (options.runs !== undefined && options.runs !== null) {
      args.push("--runs", String(options.runs));
    }
    if (options.threads !== undefined && options.threads !== null) {
      args.push("--threads", String(options.threads));
    }
    if (options.isa) {
      args.push("--isa", String(options.isa));
    }
    if (options.model) {
      args.push("--model", String(options.model));
    }
    return this._execJson(args, options);
  }
}

const defaultClient = new AsmieClient();

export function hostFeatures(options) {
  return defaultClient.hostFeatures(options);
}

export function info(modelPath, options) {
  return defaultClient.info(modelPath, options);
}

export function verifyModel(modelPath, expectedSha256, options) {
  return defaultClient.verifyModel(modelPath, expectedSha256, options);
}

export function exportAsmie(modelPath, outPath, options) {
  return defaultClient.exportAsmie(modelPath, outPath, options);
}

export function generate(options) {
  return defaultClient.generate(options);
}

export function stream(options) {
  return defaultClient.stream(options);
}

export function embed(options) {
  return defaultClient.embed(options);
}

export function evalEmbedding(options) {
  return defaultClient.evalEmbedding(options);
}

export function nanoBench(options) {
  return defaultClient.nanoBench(options);
}

export function prefixSave(options) {
  return defaultClient.prefixSave(options);
}

export function prefixRestore(options) {
  return defaultClient.prefixRestore(options);
}

export function specNgram(options) {
  return defaultClient.specNgram(options);
}

export function lora(options) {
  return defaultClient.lora(options);
}

export function bench(options) {
  return defaultClient.bench(options);
}

/** v0.5.0 Adaptive TurboQuant packed byte count for bits in {2,3,4} + optional 1-bit QJL residual. */
export function turboquantPackedBytesNBits(d, bits = 3, flags = 0) {
  const dim = Number(d);
  const b = Number(bits);
  if (!Number.isInteger(dim) || dim <= 0 || (b !== 2 && b !== 3 && b !== 4)) {
    return 0;
  }
  let total = 2 + Math.floor((dim * b + 7) / 8);
  if ((Number(flags) & 1) !== 0) {
    total += 2 + Math.floor((dim + 7) / 8);
  }
  return total;
}

/* ============================================================================
 * 3. Zero-Dependency Spec-Exact WAT -> WASM32 / WASM64 + SIMD128 Assembler
 * ============================================================================ */

function uleb128(v) {
  const out = [];
  let n = BigInt(v);
  do {
    let b = Number(n & 0x7fn);
    n >>= 7n;
    if (n !== 0n) b |= 0x80;
    out.push(b);
  } while (n !== 0n);
  return out;
}

function sleb128(v) {
  const out = [];
  let n = BigInt(v);
  let more = true;
  while (more) {
    let b = Number(n & 0x7fn);
    n >>= 7n;
    if ((n === 0n && (b & 0x40) === 0) || (n === -1n && (b & 0x40) !== 0)) {
      more = false;
    } else {
      b |= 0x80;
    }
    out.push(b);
  }
  return out;
}

function encodeF32(v) {
  const ab = new ArrayBuffer(4);
  new DataView(ab).setFloat32(0, v, true);
  return Array.from(new Uint8Array(ab));
}

function encodeStr(s) {
  const b = new TextEncoder().encode(s);
  return [...uleb128(b.length), ...b];
}

function makeSection(id, payload) {
  return [id, ...uleb128(payload.length), ...payload];
}

const VALTYPE = { i32: 0x7f, i64: 0x7e, f32: 0x7d, f64: 0x7c, v128: 0x7b };

const SCALAR_OPS = {
  "i32.eqz": 0x45,
  "i32.eq": 0x46,
  "i32.ne": 0x47,
  "i32.lt_u": 0x49,
  "i32.gt_u": 0x4b,
  "i32.ge_u": 0x4f,
  "i64.eqz": 0x50,
  "i64.eq": 0x51,
  "i64.ne": 0x52,
  "i64.lt_u": 0x54,
  "i64.gt_u": 0x56,
  "i64.ge_u": 0x5a,
  "f32.lt": 0x5d,
  "f32.le": 0x5f,
  "i32.add": 0x6a,
  "i32.sub": 0x6b,
  "i32.mul": 0x6c,
  "i32.and": 0x71,
  "i32.or": 0x72,
  "i32.shl": 0x74,
  "i32.shr_u": 0x76,
  "i64.add": 0x7c,
  "i64.sub": 0x7d,
  "i64.mul": 0x7e,
  "i64.and": 0x83,
  "i64.or": 0x84,
  "i64.shl": 0x86,
  "i64.shr_u": 0x88,
  "f32.neg": 0x8c,
  "f32.sqrt": 0x91,
  "f32.add": 0x92,
  "f32.sub": 0x93,
  "f32.mul": 0x94,
  "f32.div": 0x95,
  "i32.wrap_i64": 0xa7,
  "f32.convert_i32_s": 0xb2,
  "f32.convert_i32_u": 0xb3,
  "f32.convert_i64_s": 0xb4,
  "f32.convert_i64_u": 0xb5,
  "f32.reinterpret_i32": 0xbe,
};

const SIMD_SIMPLE_OPS = {
  "i8x16.swizzle": 0x0e,
  "f32x4.splat": 0x13,
  "f32x4.lt": 0x43,
  "v128.and": 0x4e,
  "v128.andnot": 0x4f,
  "f32x4.nearest": 0x6a,
  "i8x16.shr_u": 0x6d,
  "i8x16.sub": 0x71,
  "i16x8.extend_low_i8x16_s": 0x87,
  "i16x8.extend_high_i8x16_s": 0x88,
  "i16x8.add": 0x8e,
  "i32x4.shl": 0xab,
  "i32x4.add": 0xae,
  "i32x4.min_s": 0xb6,
  "i32x4.max_s": 0xb8,
  "i32x4.dot_i16x8_s": 0xba,
  "f32x4.neg": 0xe1,
  "f32x4.add": 0xe4,
  "f32x4.sub": 0xe5,
  "f32x4.mul": 0xe6,
  "f32x4.div": 0xe7,
  "f32x4.pmin": 0xea,
  "f32x4.pmax": 0xeb,
  "i32x4.trunc_sat_f32x4_s": 0xf8,
};

const SIMD_LANE_OPS = {
  "i16x8.extract_lane_s": 0x18,
  "i32x4.extract_lane": 0x1b,
  "f32x4.extract_lane": 0x1f,
};

const MEM_OPS = {
  "f32.load": { op: [0x2a], align: 2 },
  "i32.load16_u": { op: [0x2f], align: 1 },
  "f32.store": { op: [0x38], align: 2 },
  "v128.load": { op: [0xfd, 0x00], align: 0 },
  "v128.store": { op: [0xfd, 0x0b], align: 0 },
};

function tokenizeWat(src) {
  const tokens = [];
  let i = 0;
  const n = src.length;
  while (i < n) {
    const ch = src[i];
    if (ch === ";" && src[i + 1] === ";") {
      while (i < n && src[i] !== "\n") i++;
    } else if (/\s/.test(ch)) {
      i++;
    } else if (ch === "(" || ch === ")") {
      tokens.push(ch);
      i++;
    } else if (ch === '"') {
      let s = '"';
      i++;
      while (i < n && src[i] !== '"') {
        if (src[i] === "\\" && i + 1 < n) {
          s += src[i] + src[i + 1];
          i += 2;
        } else {
          s += src[i++];
        }
      }
      s += '"';
      i++;
      tokens.push(s);
    } else {
      let tok = "";
      while (i < n && !/[\s()"]/.test(src[i])) {
        if (src[i] === ";" && src[i + 1] === ";") break;
        tok += src[i++];
      }
      tokens.push(tok);
    }
  }
  return tokens;
}

function parseSexps(tokens) {
  let pos = 0;
  function parseOne() {
    const tok = tokens[pos++];
    if (tok === "(") {
      const list = [];
      while (pos < tokens.length && tokens[pos] !== ")") {
        list.push(parseOne());
      }
      if (tokens[pos] !== ")") {
        throw new AsmieError("Unclosed S-expression in WAT source", { code: "WAT_PARSE_ERROR" });
      }
      pos++;
      return list;
    }
    return tok;
  }
  return parseOne();
}

function parseIntLit(tok) {
  if (tok.startsWith("0x") || tok.startsWith("0X")) return parseInt(tok, 16) | 0;
  if (tok.startsWith("-0x") || tok.startsWith("-0X")) return (-parseInt(tok.slice(1), 16)) | 0;
  return parseInt(tok, 10) | 0;
}

function parseBigIntLit(tok) {
  return BigInt(tok);
}

function unquote(tok) {
  return tok.slice(1, -1);
}

function encodeMemLimits(is64, minPages, maxPages) {
  const hasMax = maxPages !== null && maxPages !== undefined;
  const flag = (is64 ? 0x04 : 0x00) | (hasMax ? 0x01 : 0x00);
  const bytes = [flag, ...uleb128(minPages)];
  if (hasMax) bytes.push(...uleb128(maxPages));
  return bytes;
}

export function assembleWatToWasm(watSource) {
  const ast = parseSexps(tokenizeWat(watSource));
  if (!Array.isArray(ast) || ast[0] !== "module") {
    throw new AsmieError("Expected top-level (module ...) in WAT source", { code: "WAT_PARSE_ERROR" });
  }

  const imports = [];
  const memories = [];
  const memExports = [];
  const funcs = [];
  const funcNameToIdx = new Map();

  for (let i = 1; i < ast.length; i++) {
    const node = ast[i];
    if (!Array.isArray(node)) continue;
    if (node[0] === "import") {
      imports.push(node);
    } else if (node[0] === "memory") {
      const memIdx = memories.length;
      let k = 1;
      if (typeof node[k] === "string" && node[k].startsWith("$")) k++;
      if (Array.isArray(node[k]) && node[k][0] === "export") {
        memExports.push({ name: unquote(node[k][1]), idx: memIdx });
        k++;
      }
      let is64 = false;
      if (node[k] === "i64") {
        is64 = true;
        k++;
      } else if (node[k] === "i32") {
        k++;
      }
      const minPages = BigInt(node[k++]);
      const maxPages = k < node.length ? BigInt(node[k++]) : null;
      memories.push({ is64, minPages, maxPages });
    } else if (node[0] === "func") {
      const idx = funcs.length;
      const fn = {
        idx,
        name: null,
        exportName: null,
        params: [],
        results: [],
        locals: [],
        body: [],
      };
      let k = 1;
      if (typeof node[k] === "string" && node[k].startsWith("$")) {
        fn.name = node[k++];
        funcNameToIdx.set(fn.name, idx);
      }
      while (k < node.length && Array.isArray(node[k])) {
        const sub = node[k];
        if (sub[0] === "export") {
          fn.exportName = unquote(sub[1]);
          k++;
        } else if (sub[0] === "param") {
          if (sub.length === 3 && sub[1].startsWith("$")) {
            fn.params.push({ name: sub[1], type: sub[2] });
          } else {
            for (let p = 1; p < sub.length; p++) fn.params.push({ name: null, type: sub[p] });
          }
          k++;
        } else if (sub[0] === "result") {
          for (let r = 1; r < sub.length; r++) fn.results.push(sub[r]);
          k++;
        } else if (sub[0] === "local") {
          if (sub.length === 3 && sub[1].startsWith("$")) {
            fn.locals.push({ name: sub[1], type: sub[2] });
          } else {
            for (let l = 1; l < sub.length; l++) fn.locals.push({ name: null, type: sub[l] });
          }
          k++;
        } else {
          break;
        }
      }
      fn.body = node.slice(k);
      funcs.push(fn);
    }
  }

  const types = [];
  const typeKeyToIdx = new Map();
  const funcTypeIdxs = [];
  for (const fn of funcs) {
    const key = `${fn.params.map((p) => p.type).join(",")}->${fn.results.join(",")}`;
    let tid = typeKeyToIdx.get(key);
    if (tid === undefined) {
      tid = types.length;
      typeKeyToIdx.set(key, tid);
      types.push({
        params: fn.params.map((p) => VALTYPE[p.type]),
        results: fn.results.map((r) => VALTYPE[r]),
      });
    }
    funcTypeIdxs.push(tid);
  }

  function emitFuncBody(fn) {
    const localMap = new Map();
    let lidx = 0;
    for (const p of fn.params) {
      if (p.name) localMap.set(p.name, lidx);
      lidx++;
    }
    for (const l of fn.locals) {
      if (l.name) localMap.set(l.name, lidx);
      lidx++;
    }

    const code = [];
    const labelStack = [];

    function resolveLabel(lbl) {
      if (typeof lbl === "string" && lbl.startsWith("$")) {
        for (let d = 0; d < labelStack.length; d++) {
          if (labelStack[labelStack.length - 1 - d] === lbl) return d;
        }
        throw new AsmieError(`Unknown label ${lbl} in ${fn.name}`, { code: "WAT_PARSE_ERROR" });
      }
      return parseInt(lbl, 10);
    }

    function resolveLocal(tok) {
      if (localMap.has(tok)) return localMap.get(tok);
      const n = parseInt(tok, 10);
      if (!Number.isNaN(n)) return n;
      throw new AsmieError(`Unknown local ${tok} in ${fn.name}`, { code: "WAT_PARSE_ERROR" });
    }

    function emitExpr(expr) {
      if (!Array.isArray(expr)) {
        throw new AsmieError(`Unexpected bare token '${expr}' in ${fn.name}`, { code: "WAT_PARSE_ERROR" });
      }
      const op = expr[0];

      if (op === "block" || op === "loop") {
        let idx = 1;
        let lbl = null;
        if (typeof expr[idx] === "string" && expr[idx].startsWith("$")) {
          lbl = expr[idx++];
        }
        code.push(op === "block" ? 0x02 : 0x03, 0x40);
        labelStack.push(lbl);
        for (; idx < expr.length; idx++) emitExpr(expr[idx]);
        labelStack.pop();
        code.push(0x0b);
        return;
      }

      if (op === "if") {
        let idx = 1;
        let blockType = 0x40;
        if (Array.isArray(expr[idx]) && expr[idx][0] === "result") {
          blockType = VALTYPE[expr[idx][1]];
          idx++;
        }
        const cond = expr[idx++];
        const thenNode = expr[idx++];
        const elseNode = idx < expr.length ? expr[idx] : null;
        emitExpr(cond);
        code.push(0x04, blockType);
        labelStack.push(null);
        for (let t = 1; t < thenNode.length; t++) emitExpr(thenNode[t]);
        if (elseNode && elseNode[0] === "else") {
          code.push(0x05);
          for (let e = 1; e < elseNode.length; e++) emitExpr(elseNode[e]);
        }
        labelStack.pop();
        code.push(0x0b);
        return;
      }

      if (op === "br") {
        code.push(0x0c, ...uleb128(resolveLabel(expr[1])));
        return;
      }
      if (op === "br_if") {
        emitExpr(expr[2]);
        code.push(0x0d, ...uleb128(resolveLabel(expr[1])));
        return;
      }
      if (op === "return") {
        for (let k = 1; k < expr.length; k++) emitExpr(expr[k]);
        code.push(0x0f);
        return;
      }
      if (op === "call") {
        const target = funcNameToIdx.get(expr[1]);
        if (target === undefined) {
          throw new AsmieError(`Unknown function ${expr[1]}`, { code: "WAT_PARSE_ERROR" });
        }
        for (let k = 2; k < expr.length; k++) emitExpr(expr[k]);
        code.push(0x10, ...uleb128(target));
        return;
      }
      if (op === "local.get") {
        code.push(0x20, ...uleb128(resolveLocal(expr[1])));
        return;
      }
      if (op === "local.set") {
        emitExpr(expr[2]);
        code.push(0x21, ...uleb128(resolveLocal(expr[1])));
        return;
      }
      if (op === "i32.const") {
        code.push(0x41, ...sleb128(parseIntLit(expr[1])));
        return;
      }
      if (op === "i64.const") {
        code.push(0x42, ...sleb128(parseBigIntLit(expr[1])));
        return;
      }
      if (op === "f32.const") {
        code.push(0x43, ...encodeF32(parseFloat(expr[1])));
        return;
      }
      if (op === "v128.const") {
        const shape = expr[1];
        const ab = new ArrayBuffer(16);
        const dv = new DataView(ab);
        if (shape === "i8x16") {
          for (let lane = 0; lane < 16; lane++) dv.setInt8(lane, parseIntLit(expr[2 + lane]));
        } else if (shape === "i16x8") {
          for (let lane = 0; lane < 8; lane++) dv.setInt16(lane * 2, parseIntLit(expr[2 + lane]), true);
        } else if (shape === "i32x4") {
          for (let lane = 0; lane < 4; lane++) dv.setInt32(lane * 4, parseIntLit(expr[2 + lane]), true);
        } else if (shape === "f32x4") {
          for (let lane = 0; lane < 4; lane++) dv.setFloat32(lane * 4, parseFloat(expr[2 + lane]), true);
        } else {
          throw new AsmieError(`Unsupported v128.const shape ${shape}`, { code: "WAT_PARSE_ERROR" });
        }
        code.push(0xfd, 0x0c, ...new Uint8Array(ab));
        return;
      }
      if (op === "i8x16.shuffle") {
        const lanes = [];
        for (let lane = 0; lane < 16; lane++) lanes.push(parseInt(expr[1 + lane], 10) & 0x1f);
        emitExpr(expr[17]);
        emitExpr(expr[18]);
        code.push(0xfd, 0x0d, ...lanes);
        return;
      }
      if (op in MEM_OPS) {
        const info = MEM_OPS[op];
        let offset = 0n;
        let align = info.align;
        let idx = 1;
        while (idx < expr.length && typeof expr[idx] === "string") {
          if (expr[idx].startsWith("offset=")) {
            offset = BigInt(expr[idx].slice(7));
          } else if (expr[idx].startsWith("align=")) {
            align = Math.round(Math.log2(parseInt(expr[idx].slice(6), 10)));
          }
          idx++;
        }
        for (; idx < expr.length; idx++) emitExpr(expr[idx]);
        code.push(...info.op, ...uleb128(align), ...uleb128(offset));
        return;
      }
      if (op in SIMD_LANE_OPS) {
        const lane = parseInt(expr[1], 10);
        emitExpr(expr[2]);
        code.push(0xfd, ...uleb128(SIMD_LANE_OPS[op]), lane);
        return;
      }
      if (op in SIMD_SIMPLE_OPS) {
        for (let k = 1; k < expr.length; k++) emitExpr(expr[k]);
        code.push(0xfd, ...uleb128(SIMD_SIMPLE_OPS[op]));
        return;
      }
      if (op in SCALAR_OPS) {
        for (let k = 1; k < expr.length; k++) emitExpr(expr[k]);
        code.push(SCALAR_OPS[op]);
        return;
      }
      throw new AsmieError(`Unsupported WAT instruction '${op}' in ${fn.name}`, {
        code: "WAT_PARSE_ERROR",
      });
    }

    for (const stmt of fn.body) emitExpr(stmt);
    code.push(0x0b);

    const localGroups = [];
    for (const l of fn.locals) {
      const vt = VALTYPE[l.type];
      if (localGroups.length > 0 && localGroups[localGroups.length - 1][1] === vt) {
        localGroups[localGroups.length - 1][0]++;
      } else {
        localGroups.push([1, vt]);
      }
    }
    const localDecl = [...uleb128(localGroups.length)];
    for (const [cnt, vt] of localGroups) localDecl.push(...uleb128(cnt), vt);
    const bodyBytes = [...localDecl, ...code];
    return [...uleb128(bodyBytes.length), ...bodyBytes];
  }

  const sections = [];

  const typePayload = [...uleb128(types.length)];
  for (const t of types) {
    typePayload.push(0x60, ...uleb128(t.params.length), ...t.params, ...uleb128(t.results.length), ...t.results);
  }
  sections.push(...makeSection(1, typePayload));

  if (imports.length > 0) {
    const importPayload = [...uleb128(imports.length)];
    for (const imp of imports) {
      const modName = unquote(imp[1]);
      const fieldName = unquote(imp[2]);
      const desc = imp[3];
      if (desc[0] !== "memory") {
        throw new AsmieError("Only memory imports supported in WAT assembler", { code: "WAT_PARSE_ERROR" });
      }
      let dk = 1;
      let is64 = false;
      if (desc[dk] === "i64") {
        is64 = true;
        dk++;
      } else if (desc[dk] === "i32") {
        dk++;
      }
      const minP = BigInt(desc[dk++]);
      const maxP = dk < desc.length ? BigInt(desc[dk++]) : null;
      importPayload.push(...encodeStr(modName), ...encodeStr(fieldName), 0x02, ...encodeMemLimits(is64, minP, maxP));
    }
    sections.push(...makeSection(2, importPayload));
  }

  const funcPayload = [...uleb128(funcTypeIdxs.length)];
  for (const tid of funcTypeIdxs) funcPayload.push(...uleb128(tid));
  sections.push(...makeSection(3, funcPayload));

  if (memories.length > 0) {
    const memPayload = [...uleb128(memories.length)];
    for (const m of memories) {
      memPayload.push(...encodeMemLimits(m.is64, m.minPages, m.maxPages));
    }
    sections.push(...makeSection(5, memPayload));
  }

  const fnExports = funcs.filter((f) => f.exportName !== null);
  const totalExports = memExports.length + fnExports.length;
  const exportPayload = [...uleb128(totalExports)];
  for (const me of memExports) exportPayload.push(...encodeStr(me.name), 0x02, ...uleb128(me.idx));
  for (const f of fnExports) exportPayload.push(...encodeStr(f.exportName), 0x00, ...uleb128(f.idx));
  sections.push(...makeSection(7, exportPayload));

  const codePayload = [...uleb128(funcs.length)];
  for (const f of funcs) codePayload.push(...emitFuncBody(f));
  sections.push(...makeSection(10, codePayload));

  return new Uint8Array([0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00, ...sections]);
}

/* ============================================================================
 * 4. Quantization Helpers & Direct WebAssembly SIMD128 Kernel Bridge
 * ============================================================================ */

export function f32ToF16(val) {
  const ab = new ArrayBuffer(4);
  const dv = new DataView(ab);
  dv.setFloat32(0, val, true);
  const bits = dv.getUint32(0, true);
  const sign = (bits >>> 16) & 0x8000;
  const exp = (bits >>> 23) & 0xff;
  const mant = bits & 0x007fffff;
  if (exp === 0xff) return sign | 0x7c00 | (mant ? 0x0200 : 0);
  let newExp = exp - 112;
  if (newExp >= 31) return sign | 0x7c00;
  if (newExp <= 0) {
    if (newExp < -10) return sign;
    const m = mant | 0x00800000;
    const shift = 14 - newExp;
    const half = 1 << (shift - 1);
    const roundTie = (m >>> shift) & 1;
    return sign | ((m + (half - 1) + roundTie) >>> shift);
  }
  let rounded = mant + 0x0fff + ((mant >>> 13) & 1);
  if ((rounded & 0x00800000) !== 0) {
    rounded = 0;
    newExp += 1;
    if (newExp >= 31) return sign | 0x7c00;
  }
  return sign | (newExp << 10) | (rounded >>> 13);
}

export function f16ToF32(h) {
  const sign = (h & 0x8000) ? -1 : 1;
  const exp = (h >>> 10) & 0x1f;
  const mant = h & 0x03ff;
  if (exp === 0) return sign * Math.pow(2, -14) * (mant / 1024);
  if (exp === 31) return mant ? NaN : sign * Infinity;
  return sign * Math.pow(2, exp - 15) * (1 + mant / 1024);
}

export function quantizeRowQ8_0(src) {
  if (src.length % 32 !== 0) {
    throw new AsmieError(`quantizeRowQ8_0 requires length divisible by 32, got ${src.length}`, {
      code: "INVALID_ARG",
    });
  }
  const nb = src.length / 32;
  const out = new Uint8Array(nb * 34);
  const dv = new DataView(out.buffer);
  for (let b = 0; b < nb; b++) {
    let amax = 0;
    const base = b * 32;
    for (let j = 0; j < 32; j++) {
      const v = Math.abs(src[base + j]);
      if (v > amax) amax = v;
    }
    const d = amax / 127.0;
    const invD = d > 0 ? 1.0 / d : 0;
    const off = b * 34;
    dv.setUint16(off, f32ToF16(d), true);
    for (let j = 0; j < 32; j++) {
      const q = Math.max(-127, Math.min(127, Math.round(src[base + j] * invD)));
      dv.setInt8(off + 2 + j, q);
    }
  }
  return out;
}

export function quantizeRowQ4_0(src) {
  if (src.length % 32 !== 0) {
    throw new AsmieError(`quantizeRowQ4_0 requires length divisible by 32, got ${src.length}`, {
      code: "INVALID_ARG",
    });
  }
  const nb = src.length / 32;
  const out = new Uint8Array(nb * 18);
  const dv = new DataView(out.buffer);
  for (let b = 0; b < nb; b++) {
    let amax = 0;
    const base = b * 32;
    for (let j = 0; j < 32; j++) {
      const v = Math.abs(src[base + j]);
      if (v > amax) amax = v;
    }
    const d = amax / 7.0;
    const invD = d > 0 ? 1.0 / d : 0;
    const off = b * 18;
    dv.setUint16(off, f32ToF16(d), true);
    for (let j = 0; j < 16; j++) {
      const q0 = Math.max(-8, Math.min(7, Math.round(src[base + j] * invD))) + 8;
      const q1 = Math.max(-8, Math.min(7, Math.round(src[base + j + 16] * invD))) + 8;
      out[off + 2 + j] = (q0 & 0x0f) | ((q1 & 0x0f) << 4);
    }
  }
  return out;
}

export function buildTq158Lut(src) {
  if (src.length % 128 !== 0) {
    throw new AsmieError(`buildTq158Lut requires length divisible by 128, got ${src.length}`, {
      code: "INVALID_ARG",
    });
  }
  const nb = src.length / 128;
  const out = new Uint8Array(nb * 1056);
  const dv = new DataView(out.buffer);
  const q = new Int8Array(128);
  for (let b = 0; b < nb; b++) {
    const base = b * 128;
    let amax = 0;
    for (let i = 0; i < 128; i++) {
      const v = Math.abs(src[base + i]);
      if (v > amax) amax = v;
    }
    const d = amax / 63.0;
    const invD = d > 0 ? 1.0 / d : 0;
    let sumX = 0;
    for (let i = 0; i < 128; i++) {
      const qi = Math.max(-63, Math.min(63, Math.round(src[base + i] * invD)));
      q[i] = qi;
      sumX += qi;
    }
    const lp = b * 1056;
    for (let p = 0; p < 64; p++) {
      const a = q[2 * p];
      const bv = q[2 * p + 1];
      const tbl = [-a - bv, -a, -a + bv, -bv, 0, bv, a - bv, a, a + bv, 0, 0, 0, 0, 0, 0, 0];
      for (let e = 0; e < 16; e++) {
        dv.setInt8(lp + p * 16 + e, tbl[e]);
      }
    }
    dv.setFloat32(lp + 1024, d, true);
    dv.setFloat32(lp + 1028, sumX, true);
  }
  return out;
}

// Minimal spec-valid WASM probe modules for runtime feature detection.
const PROBE_SIMD128_WASM = new Uint8Array([
  0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00,
  0x01, 0x05, 0x01, 0x60, 0x00, 0x01, 0x7b,
  0x03, 0x02, 0x01, 0x00,
  0x0a, 0x16, 0x01, 0x14, 0x00, 0xfd, 0x0c,
  0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
  0x0b,
]);

const PROBE_MEMORY64_WASM = new Uint8Array([
  0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00,
  0x05, 0x04, 0x01, 0x05, 0x01, 0x02,
]);

export function supportsWasmSimd128() {
  return typeof WebAssembly === "object" && WebAssembly.validate(PROBE_SIMD128_WASM);
}

export function supportsWasm64() {
  return typeof WebAssembly === "object" && WebAssembly.validate(PROBE_MEMORY64_WASM);
}

function alignUp(v, align) {
  return (v + (align - 1)) & ~(align - 1);
}

function growWasmMemory(memory, deltaPages, isMemory64) {
  if (isMemory64) {
    try {
      memory.grow(BigInt(deltaPages));
      return;
    } catch (err) {
      if (!(err instanceof TypeError)) throw err;
    }
  }
  memory.grow(Number(deltaPages));
}

export class WasmKernels {
  constructor(instance, memory, isMemory64, wasmBytes, watPath) {
    this.instance = instance;
    this.exports = instance.exports;
    this.memory = memory;
    this.isMemory64 = isMemory64;
    this.wasmBytes = wasmBytes;
    this.wasmByteLength = wasmBytes.byteLength;
    this.watPath = watPath;
  }

  _ptr(offset) {
    return this.isMemory64 ? BigInt(offset) : offset;
  }

  ensureBytes(requiredBytes) {
    const curBytes = this.memory.buffer.byteLength;
    if (requiredBytes <= curBytes) return;
    const neededPages = Math.ceil((requiredBytes - curBytes) / 65536);
    growWasmMemory(this.memory, neededPages, this.isMemory64);
  }

  vecDotF32(w, x) {
    const n = w.length;
    if (x.length !== n) {
      throw new AsmieError(`vecDotF32 length mismatch: ${n} vs ${x.length}`, { code: "INVALID_ARG" });
    }
    const outOff = 64;
    const wOff = 128;
    const xOff = alignUp(wOff + n * 4, 64);
    this.ensureBytes(xOff + n * 4 + 64);

    const f32 = new Float32Array(this.memory.buffer);
    f32.set(w, wOff / 4);
    f32.set(x, xOff / 4);
    this.exports.asmie_vec_dot_f32_wasm(this._ptr(outOff), this._ptr(wOff), this._ptr(xOff), this._ptr(n));
    return new DataView(this.memory.buffer).getFloat32(outOff, true);
  }

  gemvF32(w, x, m, k) {
    if (w.length !== m * k || x.length !== k) {
      throw new AsmieError(`gemvF32 shape mismatch: w=${w.length}, x=${x.length}, m=${m}, k=${k}`, {
        code: "INVALID_ARG",
      });
    }
    const yOff = 64;
    const xOff = alignUp(yOff + m * 4, 64);
    const wOff = alignUp(xOff + k * 4, 64);
    this.ensureBytes(wOff + m * k * 4 + 64);

    const f32 = new Float32Array(this.memory.buffer);
    f32.set(x, xOff / 4);
    f32.set(w, wOff / 4);
    this.exports.asmie_gemv_f32_wasm(
      this._ptr(yOff),
      this._ptr(wOff),
      this._ptr(xOff),
      this._ptr(m),
      this._ptr(k)
    );
    return new Float32Array(this.memory.buffer, yOff, m).slice();
  }

  vecDotQ8_0(wBlocks, xBlocks, n) {
    if (n % 32 !== 0) {
      throw new AsmieError(`vecDotQ8_0 requires n divisible by 32, got ${n}`, { code: "INVALID_ARG" });
    }
    const need = (n / 32) * 34;
    if (wBlocks.byteLength < need || xBlocks.byteLength < need) {
      throw new AsmieError(`vecDotQ8_0 buffer too small: need ${need} bytes`, { code: "INVALID_ARG" });
    }
    const outOff = 64;
    const wOff = 128;
    const xOff = alignUp(wOff + need, 64);
    this.ensureBytes(xOff + need + 64);

    const u8 = new Uint8Array(this.memory.buffer);
    u8.set(wBlocks.subarray(0, need), wOff);
    u8.set(xBlocks.subarray(0, need), xOff);
    this.exports.asmie_vec_dot_q8_0_q8_0_wasm(
      this._ptr(outOff),
      this._ptr(wOff),
      this._ptr(xOff),
      this._ptr(n)
    );
    return new DataView(this.memory.buffer).getFloat32(outOff, true);
  }

  vecDotQ4_0(wBlocks, xBlocks, n) {
    if (n % 32 !== 0) {
      throw new AsmieError(`vecDotQ4_0 requires n divisible by 32, got ${n}`, { code: "INVALID_ARG" });
    }
    const needW = (n / 32) * 18;
    const needX = (n / 32) * 34;
    if (wBlocks.byteLength < needW || xBlocks.byteLength < needX) {
      throw new AsmieError(`vecDotQ4_0 buffer too small`, { code: "INVALID_ARG" });
    }
    const outOff = 64;
    const wOff = 128;
    const xOff = alignUp(wOff + needW, 64);
    this.ensureBytes(xOff + needX + 64);

    const u8 = new Uint8Array(this.memory.buffer);
    u8.set(wBlocks.subarray(0, needW), wOff);
    u8.set(xBlocks.subarray(0, needX), xOff);
    this.exports.asmie_vec_dot_q4_0_q8_0_wasm(
      this._ptr(outOff),
      this._ptr(wOff),
      this._ptr(xOff),
      this._ptr(n)
    );
    return new DataView(this.memory.buffer).getFloat32(outOff, true);
  }

  gemvTq158Lut(tiles, lut, m, k) {
    if (m % 16 !== 0 || k % 128 !== 0) {
      throw new AsmieError(`gemvTq158Lut requires 16|m and 128|k, got m=${m}, k=${k}`, {
        code: "INVALID_ARG",
      });
    }
    const needTiles = (m / 16) * (k / 128) * 544;
    const needLut = (k / 128) * 1056;
    if (tiles.byteLength < needTiles || lut.byteLength < needLut) {
      throw new AsmieError(`gemvTq158Lut buffer too small`, { code: "INVALID_ARG" });
    }
    const yOff = 64;
    const lutOff = alignUp(yOff + m * 4, 64);
    const tileOff = alignUp(lutOff + needLut, 64);
    this.ensureBytes(tileOff + needTiles + 64);

    const u8 = new Uint8Array(this.memory.buffer);
    u8.set(lut.subarray(0, needLut), lutOff);
    u8.set(tiles.subarray(0, needTiles), tileOff);
    this.exports.asmie_gemv_tq1_58_lut_wasm(
      this._ptr(yOff),
      this._ptr(tileOff),
      this._ptr(lutOff),
      this._ptr(m),
      this._ptr(k)
    );
    return new Float32Array(this.memory.buffer, yOff, m).slice();
  }

  rmsnormF32(x, weight, eps = 1e-5) {
    const n = x.length;
    if (weight.length !== n) {
      throw new AsmieError(`rmsnormF32 length mismatch: ${n} vs ${weight.length}`, {
        code: "INVALID_ARG",
      });
    }
    const outOff = 64;
    const xOff = alignUp(outOff + n * 4, 64);
    const wOff = alignUp(xOff + n * 4, 64);
    this.ensureBytes(wOff + n * 4 + 64);

    const f32 = new Float32Array(this.memory.buffer);
    f32.set(x, xOff / 4);
    f32.set(weight, wOff / 4);
    this.exports.asmie_rmsnorm_f32_wasm(
      this._ptr(outOff),
      this._ptr(xOff),
      this._ptr(wOff),
      this._ptr(n),
      eps
    );
    return new Float32Array(this.memory.buffer, outOff, n).slice();
  }

  swigluF32(gate, up) {
    const n = gate.length;
    if (up.length !== n) {
      throw new AsmieError(`swigluF32 length mismatch: ${n} vs ${up.length}`, {
        code: "INVALID_ARG",
      });
    }
    const outOff = 64;
    const gOff = alignUp(outOff + n * 4, 64);
    const uOff = alignUp(gOff + n * 4, 64);
    this.ensureBytes(uOff + n * 4 + 64);

    const f32 = new Float32Array(this.memory.buffer);
    f32.set(gate, gOff / 4);
    f32.set(up, uOff / 4);
    this.exports.asmie_swiglu_f32_wasm(
      this._ptr(outOff),
      this._ptr(gOff),
      this._ptr(uOff),
      this._ptr(n)
    );
    return new Float32Array(this.memory.buffer, outOff, n).slice();
  }
}

export function loadWasmKernels(options = {}) {
  let use64 = false;
  if (options.memory64 === "auto") {
    use64 = supportsWasm64();
  } else {
    use64 = Boolean(options.memory64);
  }

  if (use64 && !supportsWasm64()) {
    throw new AsmieError("WASM64 Memory64 is not supported by this JavaScript runtime", {
      code: "WASM64_UNSUPPORTED",
    });
  }
  if (!supportsWasmSimd128()) {
    throw new AsmieError("WebAssembly SIMD128 is not supported by this JavaScript runtime", {
      code: "WASM_SIMD_UNSUPPORTED",
    });
  }

  const watPath = options.watPath ?? (use64 ? DEFAULT_WAT64_PATH : DEFAULT_WAT32_PATH);
  let wasmBytes = options.wasmBytes ?? null;
  let watSource = options.watSource ?? null;

  if (!wasmBytes) {
    if (!watSource) {
      if (!fs.existsSync(watPath)) {
        throw new AsmieError(`WASM WAT kernel source not found: ${watPath}`, {
          code: "WAT_NOT_FOUND",
        });
      }
      watSource = fs.readFileSync(watPath, "utf8");
    }
    wasmBytes = assembleWatToWasm(watSource);
  }

  if (!WebAssembly.validate(wasmBytes)) {
    throw new AsmieError(
      `WebAssembly.validate() rejected ${use64 ? "WASM64" : "WASM32"} kernel module`,
      { code: "WASM_INVALID" }
    );
  }

  const initialPages = Math.max(1, options.initialPages ?? 32);
  let memory = null;
  let importsObj = {};
  if (watSource && watSource.includes('(import "env" "memory"')) {
    memory = new WebAssembly.Memory(
      use64 ? { initial: BigInt(initialPages), index: "i64" } : { initial: initialPages }
    );
    importsObj = { env: { memory } };
  }

  const module = new WebAssembly.Module(wasmBytes);
  const instance = new WebAssembly.Instance(module, importsObj);
  if (!memory) {
    memory = instance.exports.memory;
    const curPages = memory.buffer.byteLength / 65536;
    if (initialPages > curPages) {
      const delta = initialPages - curPages;
      growWasmMemory(memory, delta, use64);
    }
  }

  return new WasmKernels(instance, memory, use64, wasmBytes, watPath);
}

/* ============================================================================
 * 5. v0.4.0 Frontier & Multimodal Primitives (Zero-Dep JS / WASM Bridge)
 * ============================================================================ */

const TURBOQUANT_CENTROIDS_3BIT = new Float32Array([
  -2.1520, -1.3440, -0.7560, -0.2451,
   0.2451,  0.7560,  1.3440,  2.1520,
]);

const FP4_E2M1_TABLE = new Float32Array([
   0.0,  0.5,  1.0,  1.5,  2.0,  3.0,  4.0,  6.0,
  -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
]);

export function frontierBackendName() {
  if (supportsWasm64()) {
    return "js-wasm64-simd128-frontier";
  }
  if (supportsWasmSimd128()) {
    return "js-wasm32-simd128-frontier";
  }
  return "js-scalar-frontier";
}

function splitmix64Next(stateObj) {
  stateObj.s = (stateObj.s + 0x9e3779b97f4a7c15n) & 0xffffffffffffffffn;
  let z = stateObj.s;
  z = ((z ^ (z >> 30n)) * 0xbf58476d1ce4e5b9n) & 0xffffffffffffffffn;
  z = ((z ^ (z >> 27n)) * 0x94d049bb133111ebn) & 0xffffffffffffffffn;
  return z ^ (z >> 31n);
}

function rademacherSigns(n, seed) {
  const signs = new Int8Array(n);
  if (seed === 0n) {
    signs.fill(1);
    return signs;
  }
  const st = { s: seed & 0xffffffffffffffffn };
  let bits = 0n;
  for (let i = 0; i < n; i++) {
    if ((i & 63) === 0) {
      bits = splitmix64Next(st);
    }
    signs[i] = ((bits >> BigInt(i & 63)) & 1n) === 1n ? -1 : 1;
  }
  return signs;
}

/**
 * Orthonormal randomized Fast Walsh-Hadamard Transform (power-of-2 length).
 * Applies symmetric D * (H / sqrt(n)) * D so fwhtF32(fwhtF32(x, seed), seed) == x.
 * Modifies `x` in-place and returns `x`.
 */
export function fwhtF32(x, seed = 0n) {
  const n = x.length;
  if (n === 0 || (n & (n - 1)) !== 0) {
    throw new AsmieError(`fwhtF32 requires power-of-2 length > 0, got ${n}`, {
      code: "INVALID_ARG",
    });
  }
  const seedBig = typeof seed === "bigint" ? seed : BigInt(seed >>> 0);
  const signs = rademacherSigns(n, seedBig);

  if (seedBig !== 0n) {
    for (let i = 0; i < n; i++) {
      x[i] *= signs[i];
    }
  }
  for (let len = 1; len < n; len <<= 1) {
    const step = len << 1;
    for (let i = 0; i < n; i += step) {
      for (let j = 0; j < len; j++) {
        const a = x[i + j];
        const b = x[i + j + len];
        x[i + j] = a + b;
        x[i + j + len] = a - b;
      }
    }
  }
  const invSqrt = 1.0 / Math.sqrt(n);
  if (seedBig !== 0n) {
    for (let i = 0; i < n; i++) {
      x[i] *= invSqrt * signs[i];
    }
  } else {
    for (let i = 0; i < n; i++) {
      x[i] *= invSqrt;
    }
  }
  return x;
}

export function turboquantPackedBytes(d) {
  if (!Number.isInteger(d) || d <= 0) {
    return 0;
  }
  return 2 + Math.floor((d * 3 + 7) / 8);
}

export function turboquantPack3Bit(srcRotated) {
  const d = srcRotated.length;
  if (d === 0) {
    throw new AsmieError("turboquantPack3Bit requires non-empty input", { code: "INVALID_ARG" });
  }
  const out = new Uint8Array(turboquantPackedBytes(d));
  let normSq = 0;
  for (let i = 0; i < d; i++) {
    normSq += srcRotated[i] * srcRotated[i];
  }
  const norm = Math.sqrt(normSq);
  const dv = new DataView(out.buffer);
  dv.setUint16(0, f32ToF16(norm), true);
  if (norm === 0) {
    return out;
  }
  const invScale = Math.sqrt(d) / norm;
  for (let i = 0; i < d; i++) {
    const v = srcRotated[i] * invScale;
    let bestCode = 0;
    let bestErr = Math.abs(v - TURBOQUANT_CENTROIDS_3BIT[0]);
    for (let c = 1; c < 8; c++) {
      const err = Math.abs(v - TURBOQUANT_CENTROIDS_3BIT[c]);
      if (err < bestErr) {
        bestErr = err;
        bestCode = c;
      }
    }
    const bitPos = i * 3;
    const byteIdx = 2 + (bitPos >>> 3);
    const bitOff = bitPos & 7;
    out[byteIdx] |= (bestCode << bitOff) & 0xff;
    if (bitOff > 5) {
      out[byteIdx + 1] |= bestCode >>> (8 - bitOff);
    }
  }
  return out;
}

export function turboquantUnpack3Bit(srcPacked, d) {
  const need = turboquantPackedBytes(d);
  if (need === 0 || srcPacked.byteLength < need) {
    throw new AsmieError(`turboquantUnpack3Bit buffer too small for d=${d}`, {
      code: "INVALID_ARG",
    });
  }
  const out = new Float32Array(d);
  const dv = new DataView(srcPacked.buffer, srcPacked.byteOffset, srcPacked.byteLength);
  const norm = f16ToF32(dv.getUint16(0, true));
  if (norm === 0) {
    return out;
  }
  const scale = norm / Math.sqrt(d);
  for (let i = 0; i < d; i++) {
    const bitPos = i * 3;
    const byteIdx = 2 + (bitPos >>> 3);
    const bitOff = bitPos & 7;
    let code = (srcPacked[byteIdx] >>> bitOff) & 0x07;
    if (bitOff > 5) {
      code |= (srcPacked[byteIdx + 1] << (8 - bitOff)) & 0x07;
    }
    out[i] = TURBOQUANT_CENTROIDS_3BIT[code] * scale;
  }
  return out;
}

export function turboquantDot3Bit(qRotated, kPacked, d = qRotated.length) {
  const need = turboquantPackedBytes(d);
  if (need === 0 || qRotated.length < d || kPacked.byteLength < need) {
    throw new AsmieError(`turboquantDot3Bit invalid args for d=${d}`, { code: "INVALID_ARG" });
  }
  const dv = new DataView(kPacked.buffer, kPacked.byteOffset, kPacked.byteLength);
  const norm = f16ToF32(dv.getUint16(0, true));
  if (norm === 0) {
    return 0;
  }
  let acc = 0;
  for (let i = 0; i < d; i++) {
    const bitPos = i * 3;
    const byteIdx = 2 + (bitPos >>> 3);
    const bitOff = bitPos & 7;
    let code = (kPacked[byteIdx] >>> bitOff) & 0x07;
    if (bitOff > 5) {
      code |= (kPacked[byteIdx + 1] << (8 - bitOff)) & 0x07;
    }
    acc += qRotated[i] * TURBOQUANT_CENTROIDS_3BIT[code];
  }
  return acc * (norm / Math.sqrt(d));
}

export function e8m0ToF32(e) {
  const u = e & 0xff;
  if (u === 0) return Math.pow(2, -127);
  if (u === 0xff) return NaN;
  return Math.pow(2, u - 127);
}

export function fp4E2m1ToF32(nibble) {
  return FP4_E2M1_TABLE[nibble & 0x0f];
}

function quantizeSingleFp4E2m1(val) {
  const sign = val < 0 ? 8 : 0;
  const a = Math.abs(val);
  let mag = 0;
  if (a < 0.25) mag = 0;
  else if (a < 0.75) mag = 1;
  else if (a < 1.25) mag = 2;
  else if (a < 1.75) mag = 3;
  else if (a < 2.5) mag = 4;
  else if (a < 3.5) mag = 5;
  else if (a < 5.0) mag = 6;
  else mag = 7;
  return sign | mag;
}

export function quantizeRowMxfp4(src) {
  if (src.length === 0 || src.length % 32 !== 0) {
    throw new AsmieError(`quantizeRowMxfp4 requires length divisible by 32, got ${src.length}`, {
      code: "INVALID_ARG",
    });
  }
  const nb = src.length / 32;
  const out = new Uint8Array(nb * 17);
  for (let b = 0; b < nb; b++) {
    const base = b * 32;
    let amax = 0;
    for (let j = 0; j < 32; j++) {
      const v = Math.abs(src[base + j]);
      if (v > amax) amax = v;
    }
    let e = 0;
    let invScale = 0;
    if (amax > 0) {
      const expRaw = Math.floor(Math.log2(amax / 6.0)) + 1;
      const eClamped = Math.max(-126, Math.min(127, expRaw));
      e = (eClamped + 127) & 0xff;
      invScale = Math.pow(2, -eClamped);
    }
    const off = b * 17;
    out[off] = e;
    for (let j = 0; j < 16; j++) {
      const lo = quantizeSingleFp4E2m1(src[base + j] * invScale);
      const hi = quantizeSingleFp4E2m1(src[base + j + 16] * invScale);
      out[off + 1 + j] = (lo & 0x0f) | ((hi & 0x0f) << 4);
    }
  }
  return out;
}

export function dequantizeRowMxfp4(srcBlocks, n) {
  if (n === 0 || n % 32 !== 0) {
    throw new AsmieError(`dequantizeRowMxfp4 requires n divisible by 32, got ${n}`, {
      code: "INVALID_ARG",
    });
  }
  const nb = n / 32;
  if (srcBlocks.byteLength < nb * 17) {
    throw new AsmieError("dequantizeRowMxfp4 buffer too small", { code: "INVALID_ARG" });
  }
  const out = new Float32Array(n);
  for (let b = 0; b < nb; b++) {
    const off = b * 17;
    const scale = e8m0ToF32(srcBlocks[off]);
    const base = b * 32;
    for (let j = 0; j < 16; j++) {
      const packed = srcBlocks[off + 1 + j];
      out[base + j] = FP4_E2M1_TABLE[packed & 0x0f] * scale;
      out[base + j + 16] = FP4_E2M1_TABLE[packed >>> 4] * scale;
    }
  }
  return out;
}

export function vecDotMxfp4F32(wBlocks, x, k = x.length) {
  if (k === 0 || k % 32 !== 0 || x.length < k) {
    throw new AsmieError(`vecDotMxfp4F32 invalid k=${k}`, { code: "INVALID_ARG" });
  }
  const nb = k / 32;
  if (wBlocks.byteLength < nb * 17) {
    throw new AsmieError("vecDotMxfp4F32 weight buffer too small", { code: "INVALID_ARG" });
  }
  let sum = 0;
  for (let b = 0; b < nb; b++) {
    const off = b * 17;
    const scale = e8m0ToF32(wBlocks[off]);
    const base = b * 32;
    let bsum = 0;
    for (let j = 0; j < 16; j++) {
      const packed = wBlocks[off + 1 + j];
      bsum += FP4_E2M1_TABLE[packed & 0x0f] * x[base + j];
      bsum += FP4_E2M1_TABLE[packed >>> 4] * x[base + j + 16];
    }
    sum += bsum * scale;
  }
  return sum;
}

export function gemvMxfp4F32(wBlocks, x, m, k) {
  if (m <= 0 || k <= 0 || k % 32 !== 0 || x.length < k) {
    throw new AsmieError(`gemvMxfp4F32 invalid dims m=${m}, k=${k}`, { code: "INVALID_ARG" });
  }
  const rowBytes = (k / 32) * 17;
  if (wBlocks.byteLength < m * rowBytes) {
    throw new AsmieError("gemvMxfp4F32 weight buffer too small", { code: "INVALID_ARG" });
  }
  const y = new Float32Array(m);
  for (let r = 0; r < m; r++) {
    const rowView = wBlocks.subarray(r * rowBytes, (r + 1) * rowBytes);
    y[r] = vecDotMxfp4F32(rowView, x, k);
  }
  return y;
}

export function deltanetStepF32(state, q, k, v, gate, alpha, beta, dK, dV) {
  if (dK <= 0 || dV <= 0 || state.length < dK * dV || q.length < dK || k.length < dK || v.length < dV) {
    throw new AsmieError("deltanetStepF32 invalid dimensions", { code: "INVALID_ARG" });
  }
  if (gate !== null && gate !== undefined && gate.length < dV) {
    throw new AsmieError("deltanetStepF32 gate length < dV", { code: "INVALID_ARG" });
  }
  // 1. Decay state S <- alpha * S
  for (let idx = 0; idx < dK * dV; idx++) {
    state[idx] *= alpha;
  }
  // 2. pred[j] = sum_i S[i, j] * k[i]
  const pred = new Float32Array(dV);
  for (let i = 0; i < dK; i++) {
    const ki = k[i];
    const row = i * dV;
    for (let j = 0; j < dV; j++) {
      pred[j] += state[row + j] * ki;
    }
  }
  // 3. Delta rule update: S[i, j] += beta * k[i] * (v[j] - pred[j])
  for (let i = 0; i < dK; i++) {
    const bki = beta * k[i];
    const row = i * dV;
    for (let j = 0; j < dV; j++) {
      state[row + j] += bki * (v[j] - pred[j]);
    }
  }
  // 4. Query readout y[j] = sum_i S[i, j] * q[i] and optional SiLU output gate
  const out = new Float32Array(dV);
  for (let i = 0; i < dK; i++) {
    const qi = q[i];
    const row = i * dV;
    for (let j = 0; j < dV; j++) {
      out[j] += state[row + j] * qi;
    }
  }
  if (gate !== null && gate !== undefined) {
    for (let j = 0; j < dV; j++) {
      const g = gate[j];
      const silu = g / (1.0 + Math.exp(-g));
      out[j] *= silu;
    }
  }
  return out;
}

export function audioMelFrames(nSamples, cfg) {
  if (!cfg || !cfg.nFft || !cfg.hopLength || !cfg.nMels || !cfg.sampleRate) {
    return 0;
  }
  if ((cfg.nFft & (cfg.nFft - 1)) !== 0 || nSamples < cfg.nFft) {
    return 0;
  }
  return Math.floor((nSamples - cfg.nFft) / cfg.hopLength) + 1;
}

function hzToMel(hz) {
  return 2595.0 * Math.log10(1.0 + hz / 700.0);
}

function melToHz(mel) {
  return 700.0 * (Math.pow(10.0, mel / 2595.0) - 1.0);
}

function radix2FftInPlace(re, im) {
  const n = re.length;
  for (let i = 1, j = 0; i < n; i++) {
    let bit = n >>> 1;
    for (; (j & bit) !== 0; bit >>>= 1) {
      j ^= bit;
    }
    j ^= bit;
    if (i < j) {
      const tr = re[i];
      re[i] = re[j];
      re[j] = tr;
      const ti = im[i];
      im[i] = im[j];
      im[j] = ti;
    }
  }
  for (let len = 2; len <= n; len <<= 1) {
    const half = len >>> 1;
    const ang = (-2.0 * Math.PI) / len;
    const wRe = Math.cos(ang);
    const wIm = Math.sin(ang);
    for (let i = 0; i < n; i += len) {
      let curRe = 1.0;
      let curIm = 0.0;
      for (let j = 0; j < half; j++) {
        const uRe = re[i + j];
        const uIm = im[i + j];
        const vRe = re[i + j + half] * curRe - im[i + j + half] * curIm;
        const vIm = re[i + j + half] * curIm + im[i + j + half] * curRe;
        re[i + j] = uRe + vRe;
        im[i + j] = uIm + vIm;
        re[i + j + half] = uRe - vRe;
        im[i + j + half] = uIm - vIm;
        const nextRe = curRe * wRe - curIm * wIm;
        curIm = curRe * wIm + curIm * wRe;
        curRe = nextRe;
      }
    }
  }
}

export function audioMelSpectrogram(pcmF32, cfg) {
  const frames = audioMelFrames(pcmF32.length, cfg);
  if (frames === 0) {
    throw new AsmieError("audioMelSpectrogram invalid config or insufficient samples", {
      code: "INVALID_ARG",
    });
  }
  const nFft = cfg.nFft;
  const hop = cfg.hopLength;
  const nMels = cfg.nMels;
  const sr = cfg.sampleRate;
  const fMin = cfg.fMin ?? 0.0;
  const fMax = cfg.fMax && cfg.fMax > 0 ? cfg.fMax : sr / 2.0;
  const nBins = (nFft >>> 1) + 1;

  const hann = new Float32Array(nFft);
  for (let i = 0; i < nFft; i++) {
    hann[i] = 0.5 * (1.0 - Math.cos((2.0 * Math.PI * i) / nFft));
  }

  const melMin = hzToMel(fMin);
  const melMax = hzToMel(fMax);
  const binFreqs = new Float32Array(nMels + 2);
  for (let m = 0; m < nMels + 2; m++) {
    const mel = melMin + ((melMax - melMin) * m) / (nMels + 1);
    binFreqs[m] = melToHz(mel);
  }

  const filters = new Float32Array(nMels * nBins);
  for (let m = 0; m < nMels; m++) {
    const fLeft = binFreqs[m];
    const fCenter = binFreqs[m + 1];
    const fRight = binFreqs[m + 2];
    for (let b = 0; b < nBins; b++) {
      const freq = (sr * b) / nFft;
      let w = 0.0;
      if (freq >= fLeft && freq <= fCenter && fCenter > fLeft) {
        w = (freq - fLeft) / (fCenter - fLeft);
      } else if (freq > fCenter && freq <= fRight && fRight > fCenter) {
        w = (fRight - freq) / (fRight - fCenter);
      }
      filters[m * nBins + b] = w;
    }
  }

  const re = new Float32Array(nFft);
  const im = new Float32Array(nFft);
  const power = new Float32Array(nBins);
  const data = new Float32Array(frames * nMels);

  for (let f = 0; f < frames; f++) {
    const start = f * hop;
    for (let i = 0; i < nFft; i++) {
      re[i] = pcmF32[start + i] * hann[i];
      im[i] = 0.0;
    }
    radix2FftInPlace(re, im);
    for (let b = 0; b < nBins; b++) {
      power[b] = re[b] * re[b] + im[b] * im[b];
    }
    for (let m = 0; m < nMels; m++) {
      let energy = 0.0;
      const fOff = m * nBins;
      for (let b = 0; b < nBins; b++) {
        energy += filters[fOff + b] * power[b];
      }
      data[f * nMels + m] = Math.log10(Math.max(energy, 1e-10));
    }
  }
  return { frames, nMels, data };
}

export function audioMelSpectrogramPcm16(pcm16, cfg) {
  const f32 = new Float32Array(pcm16.length);
  for (let i = 0; i < pcm16.length; i++) {
    f32[i] = pcm16[i] / 32768.0;
  }
  return audioMelSpectrogram(f32, cfg);
}

export function visionPatchEmbed(rgb888, srcW, srcH, cfg, projW, projB = null) {
  if (!cfg || !cfg.width || !cfg.height || !cfg.patchSize || !cfg.embedDim) {
    throw new AsmieError("visionPatchEmbed invalid VisionConfig", { code: "INVALID_ARG" });
  }
  if (cfg.width % cfg.patchSize !== 0 || cfg.height % cfg.patchSize !== 0) {
    throw new AsmieError("visionPatchEmbed width/height must be divisible by patchSize", {
      code: "INVALID_ARG",
    });
  }
  if (srcW <= 0 || srcH <= 0 || rgb888.byteLength < srcW * srcH * 3) {
    throw new AsmieError("visionPatchEmbed invalid RGB888 source image", { code: "INVALID_ARG" });
  }
  const mean = cfg.mean ?? [0.5, 0.5, 0.5];
  const std = cfg.std ?? [0.5, 0.5, 0.5];
  const dstW = cfg.width;
  const dstH = cfg.height;
  const ps = cfg.patchSize;
  const embedDim = cfg.embedDim;
  const patchFloats = ps * ps * 3;
  const gridX = dstW / ps;
  const gridY = dstH / ps;
  const nPatches = gridX * gridY;
  if (projW.length < embedDim * patchFloats) {
    throw new AsmieError("visionPatchEmbed projW buffer too small", { code: "INVALID_ARG" });
  }

  // Bilinear resize + channel normalization
  const resized = new Float32Array(dstW * dstH * 3);
  for (let y = 0; y < dstH; y++) {
    const sy = ((y + 0.5) * srcH) / dstH - 0.5;
    const y0 = Math.max(0, Math.min(srcH - 1, Math.floor(sy)));
    const y1 = Math.max(0, Math.min(srcH - 1, y0 + 1));
    const wy = Math.max(0, Math.min(1, sy - y0));
    for (let x = 0; x < dstW; x++) {
      const sx = ((x + 0.5) * srcW) / dstW - 0.5;
      const x0 = Math.max(0, Math.min(srcW - 1, Math.floor(sx)));
      const x1 = Math.max(0, Math.min(srcW - 1, x0 + 1));
      const wx = Math.max(0, Math.min(1, sx - x0));
      for (let c = 0; c < 3; c++) {
        const p00 = rgb888[(y0 * srcW + x0) * 3 + c] / 255.0;
        const p01 = rgb888[(y0 * srcW + x1) * 3 + c] / 255.0;
        const p10 = rgb888[(y1 * srcW + x0) * 3 + c] / 255.0;
        const p11 = rgb888[(y1 * srcW + x1) * 3 + c] / 255.0;
        const val = (p00 * (1 - wx) + p01 * wx) * (1 - wy) + (p10 * (1 - wx) + p11 * wx) * wy;
        resized[(y * dstW + x) * 3 + c] = (val - mean[c]) / std[c];
      }
    }
  }

  const data = new Float32Array(nPatches * embedDim);
  const patchVec = new Float32Array(patchFloats);
  let pIdx = 0;
  for (let py = 0; py < gridY; py++) {
    for (let px = 0; px < gridX; px++) {
      let k = 0;
      for (let dy = 0; dy < ps; dy++) {
        for (let dx = 0; dx < ps; dx++) {
          const base = ((py * ps + dy) * dstW + (px * ps + dx)) * 3;
          patchVec[k++] = resized[base];
          patchVec[k++] = resized[base + 1];
          patchVec[k++] = resized[base + 2];
        }
      }
      const outOff = pIdx * embedDim;
      for (let d = 0; d < embedDim; d++) {
        let s = projB ? projB[d] : 0.0;
        const wOff = d * patchFloats;
        for (let i = 0; i < patchFloats; i++) {
          s += projW[wOff + i] * patchVec[i];
        }
        // Add 2D sinusoidal positional embedding
        const half = Math.max(1, embedDim >>> 1);
        const dimIdx = d < half ? d : d - half;
        const freq = Math.pow(10000.0, -(2.0 * Math.floor(dimIdx / 2)) / half);
        const coord = d < half ? px : py;
        const posVal = (dimIdx & 1) === 0 ? Math.sin(coord * freq) : Math.cos(coord * freq);
        data[outOff + d] = s + posVal;
      }
      // Per-patch LayerNorm
      let meanVal = 0.0;
      for (let d = 0; d < embedDim; d++) meanVal += data[outOff + d];
      meanVal /= embedDim;
      let varVal = 0.0;
      for (let d = 0; d < embedDim; d++) {
        const diff = data[outOff + d] - meanVal;
        varVal += diff * diff;
      }
      const invStd = 1.0 / Math.sqrt(varVal / embedDim + 1e-5);
      for (let d = 0; d < embedDim; d++) {
        data[outOff + d] = (data[outOff + d] - meanVal) * invStd;
      }
      pIdx++;
    }
  }
  return { nPatches, embedDim, data };
}

export function linearProjectF32(input, weight, bias, nTokens, inDim, outDim) {
  if (
    nTokens <= 0 ||
    inDim <= 0 ||
    outDim <= 0 ||
    input.length < nTokens * inDim ||
    weight.length < outDim * inDim
  ) {
    throw new AsmieError("linearProjectF32 invalid dimensions", { code: "INVALID_ARG" });
  }
  const out = new Float32Array(nTokens * outDim);
  for (let t = 0; t < nTokens; t++) {
    const inBase = t * inDim;
    const outBase = t * outDim;
    for (let o = 0; o < outDim; o++) {
      let s = bias ? bias[o] : 0.0;
      const wBase = o * inDim;
      for (let i = 0; i < inDim; i++) {
        s += input[inBase + i] * weight[wBase + i];
      }
      out[outBase + o] = s;
    }
  }
  return out;
}
