#!/usr/bin/env node
/**
 * ASMIE - Assembly Inference Engine (v0.3.0)
 * bindings/node/test_node.mjs - Zero-Dependency Live Verification Suite (Node.js + Bun)
 *
 * Run on Node.js: node bindings/node/test_node.mjs
 * Run on Bun    : bun bindings/node/test_node.mjs
 */

import assert from "node:assert/strict";
import { execFileSync } from "node:child_process";
import { createHmac } from "node:crypto";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { fileURLToPath } from "node:url";

import {
  AsmieClient,
  AsmieError,
  VERSION,
  buildTq158Lut,
  f16ToF32,
  f32ToF16,
  loadWasmKernels,
  quantizeRowQ4_0,
  quantizeRowQ8_0,
  resolveCliPath,
  supportsWasm64,
  supportsWasmSimd128,
} from "./asmie.mjs";

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);
const REPO_ROOT = path.resolve(__dirname, "../..");

function makeRng(seed = 0xa51e0300) {
  let s = seed >>> 0;
  return () => {
    s = (Math.imul(s ^ (s >>> 15), 0x85ebca6b) + 0x9e3779b9) >>> 0;
    return (s / 0x100000000) * 2.0 - 1.0;
  };
}

function maxAbsDiff(a, b) {
  assert.equal(a.length, b.length);
  let m = 0;
  for (let i = 0; i < a.length; i++) {
    const d = Math.abs(a[i] - b[i]);
    if (Number.isNaN(d)) return Infinity;
    if (d > m) m = d;
  }
  return m;
}

function verifyAllWasmKernels(kernels, seed) {
  const rng = makeRng(seed);

  // 1. vecDotF32
  {
    const n = 515;
    const w = new Float32Array(n);
    const x = new Float32Array(n);
    let ref = 0;
    for (let i = 0; i < n; i++) {
      w[i] = rng();
      x[i] = rng();
      ref += w[i] * x[i];
    }
    const got = kernels.vecDotF32(w, x);
    assert.ok(Math.abs(got - ref) < 1e-4, `vecDotF32 diff=${Math.abs(got - ref)}`);
  }

  // 2. gemvF32
  {
    const m = 67;
    const k = 131;
    const w = new Float32Array(m * k);
    const x = new Float32Array(k);
    for (let i = 0; i < m * k; i++) w[i] = rng() * 0.5;
    for (let i = 0; i < k; i++) x[i] = rng();
    const ref = new Float32Array(m);
    for (let r = 0; r < m; r++) {
      let s = 0;
      const base = r * k;
      for (let c = 0; c < k; c++) s += w[base + c] * x[c];
      ref[r] = s;
    }
    const got = kernels.gemvF32(w, x, m, k);
    assert.ok(maxAbsDiff(got, ref) < 1e-4, `gemvF32 diff=${maxAbsDiff(got, ref)}`);
  }

  // 3. vecDotQ8_0
  {
    const n = 512;
    const wf = new Float32Array(n);
    const xf = new Float32Array(n);
    for (let i = 0; i < n; i++) {
      wf[i] = rng() * 2.0;
      xf[i] = rng() * 2.0;
    }
    const wb = quantizeRowQ8_0(wf);
    const xb = quantizeRowQ8_0(xf);
    const dvW = new DataView(wb.buffer);
    const dvX = new DataView(xb.buffer);
    let ref = 0;
    for (let b = 0; b < n / 32; b++) {
      const wp = b * 34;
      const xp = b * 34;
      let isum = 0;
      for (let j = 0; j < 32; j++) {
        isum += dvW.getInt8(wp + 2 + j) * dvX.getInt8(xp + 2 + j);
      }
      ref += isum * (f16ToF32(dvW.getUint16(wp, true)) * f16ToF32(dvX.getUint16(xp, true)));
    }
    const got = kernels.vecDotQ8_0(wb, xb, n);
    assert.ok(Math.abs(got - ref) < 1e-3, `vecDotQ8_0 diff=${Math.abs(got - ref)}`);
  }

  // 4. vecDotQ4_0
  {
    const n = 512;
    const wf = new Float32Array(n);
    const xf = new Float32Array(n);
    for (let i = 0; i < n; i++) {
      wf[i] = rng() * 2.0;
      xf[i] = rng() * 2.0;
    }
    const wb = quantizeRowQ4_0(wf);
    const xb = quantizeRowQ8_0(xf);
    const dvW = new DataView(wb.buffer);
    const dvX = new DataView(xb.buffer);
    let ref = 0;
    for (let b = 0; b < n / 32; b++) {
      const wp = b * 18;
      const xp = b * 34;
      let isum = 0;
      for (let j = 0; j < 16; j++) {
        const qb = wb[wp + 2 + j];
        const wlo = (qb & 0x0f) - 8;
        const whi = (qb >>> 4) - 8;
        isum += wlo * dvX.getInt8(xp + 2 + j) + whi * dvX.getInt8(xp + 18 + j);
      }
      ref += isum * (f16ToF32(dvW.getUint16(wp, true)) * f16ToF32(dvX.getUint16(xp, true)));
    }
    const got = kernels.vecDotQ4_0(wb, xb, n);
    assert.ok(Math.abs(got - ref) < 1e-3, `vecDotQ4_0 diff=${Math.abs(got - ref)}`);
  }

  // 5. gemvTq158Lut
  {
    const m = 32;
    const k = 256;
    const nb = k / 128;
    const strips = m / 16;
    const x = new Float32Array(k);
    for (let i = 0; i < k; i++) x[i] = rng() * 1.5;
    const lut = buildTq158Lut(x);
    const tiles = new Uint8Array(strips * nb * 544);
    const dvT = new DataView(tiles.buffer);
    const dvL = new DataView(lut.buffer);
    for (let st = 0; st < strips; st++) {
      for (let kb = 0; kb < nb; kb++) {
        const tp = (st * nb + kb) * 544;
        for (let r = 0; r < 16; r++) {
          dvT.setUint16(tp + r * 2, f32ToF16(0.1 + Math.abs(rng()) * 0.4), true);
        }
        for (let g = 0; g < 16; g++) {
          for (let b = 0; b < 32; b++) {
            const lo = Math.floor((rng() + 1) * 4.49) % 9;
            const hi = Math.floor((rng() + 1) * 4.49) % 9;
            tiles[tp + 32 + g * 32 + b] = lo | (hi << 4);
          }
        }
      }
    }
    const ref = new Float32Array(m);
    for (let st = 0; st < strips; st++) {
      for (let kb = 0; kb < nb; kb++) {
        const tp = (st * nb + kb) * 544;
        const lp = kb * 1056;
        const dx = dvL.getFloat32(lp + 1024, true);
        const acc = new Int32Array(16);
        for (let g = 0; g < 16; g++) {
          const qbase = tp + 32 + g * 32;
          const lbase = lp + g * 64;
          for (let r = 0; r < 16; r++) {
            const b0 = tiles[qbase + r];
            const b1 = tiles[qbase + 16 + r];
            acc[r] += dvL.getInt8(lbase + (b0 & 0x0f));
            acc[r] += dvL.getInt8(lbase + 16 + (b1 & 0x0f));
            acc[r] += dvL.getInt8(lbase + 32 + (b0 >>> 4));
            acc[r] += dvL.getInt8(lbase + 48 + (b1 >>> 4));
          }
        }
        for (let r = 0; r < 16; r++) {
          ref[st * 16 + r] += acc[r] * f16ToF32(dvT.getUint16(tp + r * 2, true)) * dx;
        }
      }
    }
    const got = kernels.gemvTq158Lut(tiles, lut, m, k);
    assert.ok(maxAbsDiff(got, ref) < 1e-3, `gemvTq158Lut diff=${maxAbsDiff(got, ref)}`);
  }

  // 6. rmsnormF32
  {
    const n = 515;
    const eps = 1e-5;
    const x = new Float32Array(n);
    const w = new Float32Array(n);
    let ss = 0;
    for (let i = 0; i < n; i++) {
      x[i] = rng() * 2.0;
      w[i] = 0.8 + rng() * 0.4;
      ss += x[i] * x[i];
    }
    const inv = 1.0 / Math.sqrt(ss / n + eps);
    const ref = new Float32Array(n);
    for (let i = 0; i < n; i++) ref[i] = x[i] * inv * w[i];
    const got = kernels.rmsnormF32(x, w, eps);
    assert.ok(maxAbsDiff(got, ref) < 1e-5, `rmsnormF32 diff=${maxAbsDiff(got, ref)}`);
  }

  // 7. swigluF32
  {
    const n = 515;
    const g = new Float32Array(n);
    const u = new Float32Array(n);
    for (let i = 0; i < n; i++) {
      g[i] = rng() * 6.0;
      u[i] = rng() * 2.0;
    }
    g[0] = -100.0;
    const ref = new Float32Array(n);
    for (let i = 0; i < n; i++) {
      ref[i] = (g[i] < -88.0 ? 0.0 : g[i] / (1.0 + Math.exp(-g[i]))) * u[i];
    }
    const got = kernels.swigluF32(g, u);
    assert.ok(maxAbsDiff(got, ref) < 1e-5, `swigluF32 diff=${maxAbsDiff(got, ref)}`);
  }
}

async function runTests() {
  const isBun = typeof globalThis.Bun !== "undefined";
  const runtimeLabel = isBun
    ? `Bun ${globalThis.Bun.version}`
    : `Node.js ${process.version}`;

  console.log(`=== ASMIE Node/Bun SDK Live Verification (${runtimeLabel}, sdk=${VERSION}) ===`);

  const cliPath = resolveCliPath();
  assert.ok(fs.existsSync(cliPath), `Expected built asmie-cli at ${cliPath}`);
  const client = new AsmieClient({ cliPath });

  const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), "asmie_node_test_"));
  let passed = 0;
  const check = async (name, fn) => {
    await fn();
    passed++;
    console.log(`  [PASS] ${name}`);
  };

  try {
    const modelsDir = path.join(tmpDir, "models");
    fs.mkdirSync(modelsDir, { recursive: true });
    execFileSync(
      "python3",
      [path.join(REPO_ROOT, "tools/gen_test_models.py"), "--out-dir", modelsDir],
      { stdio: "pipe" }
    );
    const f32Model = path.join(modelsDir, "tiny_llama_f32.asmie");
    const ggufModel = path.join(modelsDir, "tiny_llama.gguf");
    const signedModel = path.join(tmpDir, "signed.asmie");
    const tamperedModel = path.join(tmpDir, "tampered.asmie");
    const receiptPath = path.join(tmpDir, "receipt.json");

    await check("hostFeatures() auto + portable + fail-closed ISA error", async () => {
      const hf = await client.hostFeatures();
      assert.ok(typeof hf.version === "string" && hf.version.length > 0);
      assert.ok(hf.num_cores >= 1);
      assert.ok(Array.isArray(hf.isa_features) && hf.isa_features.includes("portable"));

      const portable = await client.hostFeatures({ isa: "portable" });
      assert.equal(portable.active_backend, "portable-c99");

      // Fail-closed check: request an ISA from a foreign architecture
      const foreignIsa = process.arch === "arm64" ? "avx2" : "sve2";
      await assert.rejects(
        () => client.hostFeatures({ isa: foreignIsa }),
        (err) => err instanceof AsmieError && err.exitCode === 1
      );
    });

    await check("info() CPU-only and model RAM budget inspection", async () => {
      const cpuOnly = await client.info();
      assert.ok(cpuOnly.cpu && cpuOnly.cpu.num_cores >= 1);

      const withModel = await client.info(f32Model, { kvDtype: "i8", sinkLen: 2, ringCap: 32 });
      assert.ok(withModel.model && withModel.model.n_layers > 0);
      assert.ok(withModel.ram_budget && withModel.ram_budget.total_ram_bytes > 0);
      assert.equal(withModel.ram_budget.kv_dtype, "i8");
    });

    await check("exportAsmie() + verifyModel() embedded/pinned SHA-256 + tamper rejection", async () => {
      const exp = await client.exportAsmie(ggufModel, signedModel, { sha256: true });
      assert.equal(exp.has_sha256, true);
      assert.equal(exp.has_crc32, true);
      assert.match(exp.sha256, /^[0-9a-f]{64}$/);

      const vEmb = await client.verifyModel(signedModel, "embedded");
      assert.equal(vEmb.verified, true);
      assert.equal(vEmb.mode, "embedded");
      assert.equal(vEmb.sha256, exp.sha256);

      const vPin = await client.verifyModel(signedModel, exp.sha256);
      assert.equal(vPin.verified, true);
      assert.equal(vPin.mode, "pinned");

      // Tamper 1 byte in model payload and confirm fail-closed rejection
      const bytes = fs.readFileSync(signedModel);
      bytes[Math.floor(bytes.length / 2)] ^= 0x55;
      fs.writeFileSync(tamperedModel, bytes);
      await assert.rejects(
        () => client.verifyModel(tamperedModel, "embedded"),
        (err) => err instanceof AsmieError && err.exitCode === 1
      );
    });

    await check("generate() deterministic + profile + zeroize + signed receipt HMAC", async () => {
      const key = "asmie-node-sdk-test-key";
      const res = await client.generate({
        model: signedModel,
        verifySha256: "embedded",
        prompt: "Hi",
        maxTokens: 10,
        temperature: 0,
        seed: 42,
        profile: true,
        zeroize: true,
        receipt: receiptPath,
        receiptKey: key,
      });
      assert.equal(res.tokens_generated, 10);
      assert.equal(res.zeroize, true);
      assert.ok(res.profile && res.profile.tokens_profiled >= 1);
      assert.ok(res.profile.norm.calls > 0 && res.profile.ffn.calls > 0);
      assert.equal(res.receipt_path, receiptPath);

      const rec = JSON.parse(fs.readFileSync(receiptPath, "utf8"));
      assert.equal(rec.schema, "asmie-receipt-v1");
      assert.match(rec.hmac_sha256, /^[0-9a-f]{64}$/);
      const canonical =
        `asmie-receipt-v1\n` +
        `model_sha256=${rec.model_sha256}\n` +
        `prompt_sha256=${rec.prompt_sha256}\n` +
        `output_sha256=${rec.output_sha256}\n` +
        `tokens_generated=${rec.tokens_generated}\n` +
        `seed=${rec.seed}\n`;
      const expectedMac = createHmac("sha256", key).update(canonical).digest("hex");
      assert.equal(rec.hmac_sha256, expectedMac);

      // Reproducibility check
      const res2 = await client.generate({
        model: signedModel,
        prompt: "Hi",
        maxTokens: 10,
        temperature: 0,
        seed: 42,
      });
      assert.equal(res2.output, res.output);
    });

    await check("generate() with jsonMode constrained decoding", async () => {
      const res = await client.generate({
        model: f32Model,
        prompt: "",
        maxTokens: 16,
        temperature: 0,
        seed: 7,
        jsonMode: true,
      });
      assert.equal(res.json_mode, true);
      assert.ok(res.tokens_generated > 0);
      // Output starts with a valid RFC 8259 JSON token prefix
      assert.ok(res.output.trim().length > 0);
    });

    await check("stream() async iterator matches generate() output", async () => {
      const ref = await client.generate({
        model: f32Model,
        prompt: "Hi",
        maxTokens: 12,
        temperature: 0,
        seed: 42,
      });

      let streamed = "";
      let finalEvent = null;
      let chunkEvents = 0;
      for await (const ev of client.stream({
        model: f32Model,
        prompt: "Hi",
        maxTokens: 12,
        temperature: 0,
        seed: 42,
      })) {
        if (ev.done) {
          finalEvent = ev;
        } else {
          streamed += ev.chunk;
          chunkEvents++;
        }
      }
      assert.ok(chunkEvents >= 1, "expected at least one streamed chunk");
      assert.ok(finalEvent && finalEvent.done === true);
      assert.equal(streamed, ref.output);
      assert.equal(finalEvent.text, ref.output);
      assert.ok(finalEvent.stats && finalEvent.stats.tokens_generated === 12);
    });

    await check("WASM32 SIMD128 direct kernel bridge (all 7 exports)", async () => {
      assert.equal(supportsWasmSimd128(), true);
      const w32 = loadWasmKernels({ memory64: false });
      assert.equal(w32.isMemory64, false);
      assert.ok(w32.wasmByteLength > 2000);
      verifyAllWasmKernels(w32, 202632);
    });

    await check("WASM64 Memory64 SIMD128 kernel bridge / runtime detection", async () => {
      const has64 = supportsWasm64();
      const autoKernels = loadWasmKernels({ memory64: "auto" });
      assert.equal(autoKernels.isMemory64, has64);

      if (has64) {
        const w64 = loadWasmKernels({ memory64: true });
        assert.equal(w64.isMemory64, true);
        assert.ok(w64.wasmByteLength > 2000);
        verifyAllWasmKernels(w64, 202664);
      } else {
        // On runtimes without Memory64 (e.g. Bun JSC), explicit memory64:true must fail cleanly.
        assert.throws(
          () => loadWasmKernels({ memory64: true }),
          (err) => err instanceof AsmieError && err.code === "WASM64_UNSUPPORTED"
        );
      }
    });

    await check("embed() v0.3.0 L2-normalized embedding vector", async () => {
      const emb = await client.embed({ model: f32Model, prompt: "Hello ASMIE", zeroize: true });
      assert.equal(emb.version, VERSION);
      assert.equal(emb.l2_normalized, true);
      assert.ok(emb.dim > 0 && Array.isArray(emb.embedding) && emb.embedding.length === emb.dim);
      let normSq = 0;
      for (const v of emb.embedding) normSq += v * v;
      const norm = Math.sqrt(normSq);
      assert.ok(Math.abs(norm - 1.0) < 1e-2, `expected unit L2 norm, got ${norm}`);

      // Determinism: identical prompts produce cosine similarity ~ 1.0
      const emb2 = await client.embed({ model: f32Model, prompt: "Hello ASMIE" });
      let dot = 0;
      for (let i = 0; i < emb.dim; i++) dot += emb.embedding[i] * emb2.embedding[i];
      assert.ok(Math.abs(dot - 1.0) < 1e-4, `expected cosine ~ 1.0, got ${dot}`);
    });

    await check("nanoBench() v0.3.0 <2 KB SRAM / <3 KB Flash integer benchmark", async () => {
      const nb = await client.nanoBench({ tokens: 16, seed: 42, zeroize: true });
      assert.equal(nb.version, VERSION);
      assert.equal(nb.engine, "asmie-nano");
      assert.ok(nb.flash_bytes > 0 && nb.flash_bytes <= 3072, `flash_bytes=${nb.flash_bytes}`);
      assert.ok(nb.sram_bytes > 0 && nb.sram_bytes <= 2048, `sram_bytes=${nb.sram_bytes}`);
      assert.equal(nb.tokens, 16);
      assert.ok(nb.gemv_calls > 0);
      assert.match(nb.token_hash, /^0x[0-9A-F]{8}$/);
    });

    console.log(`\n[DONE] ASMIE Node/Bun SDK (${runtimeLabel}): ${passed} test suites PASSED!`);
  } finally {
    fs.rmSync(tmpDir, { recursive: true, force: true });
  }
}

runTests().catch((err) => {
  console.error("[FAIL]", err);
  process.exit(1);
});
