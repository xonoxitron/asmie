#!/usr/bin/env node
/**
 * ASMIE - Assembly Inference Engine
 * Example 12a: Zero-Dependency Node.js WebAssembly SIMD128 Kernel Runner & Verifier
 *
 * Reads ASMIE's real `src/kernels/wasm/wasm_simd128.wat` directly from disk,
 * assembles it into a spec-compliant WebAssembly 2.0 SIMD128 binary in pure JS
 * (ZERO npm packages, ZERO external wat2wasm binary needed!), validates it with
 * V8's `WebAssembly.validate()`, and executes ALL 6 exported SIMD128 microkernels
 * live against JS FP64 reference implementations:
 *   1. asmie_vec_dot_f32_wasm         (f32x4 2x unrolled dot product)
 *   2. asmie_gemv_f32_wasm            (4-row unrolled f32x4 GEMV + tail rows)
 *   3. asmie_vec_dot_q8_0_q8_0_wasm   (i32x4.dot_i16x8_s exact int8 dot)
 *   4. asmie_gemv_tq1_58_lut_wasm     (16x128 T-MAC LUT via i8x16.swizzle!)
 *   5. asmie_rmsnorm_f32_wasm         (2-pass f32x4 RMSNorm)
 *   6. asmie_swiglu_f32_wasm          (4-wide Cody-Waite degree-6 expf SwiGLU)
 *
 * Run:
 *   node examples/12_wasm_browser_node/run_wasm_simd.mjs
 */

import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { performance } from "node:perf_hooks";

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);
const DEFAULT_WAT = path.resolve(__dirname, "../../src/kernels/wasm/wasm_simd128.wat");

/* ============================================================================
 * 1. Zero-Dependency Spec-Exact WAT -> WebAssembly 2.0 SIMD128 Binary Assembler
 * ============================================================================ */

function uleb128(v) {
  const out = [];
  let n = v >>> 0;
  do {
    let b = n & 0x7f;
    n >>>= 7;
    if (n !== 0) b |= 0x80;
    out.push(b);
  } while (n !== 0);
  return out;
}

function sleb128(v) {
  const out = [];
  let n = v | 0;
  let more = true;
  while (more) {
    let b = n & 0x7f;
    n >>= 7;
    if ((n === 0 && (b & 0x40) === 0) || (n === -1 && (b & 0x40) !== 0)) {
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
  const b = Buffer.from(s, "utf8");
  return [...uleb128(b.length), ...b];
}

function makeSection(id, payload) {
  return [id, ...uleb128(payload.length), ...payload];
}

const VALTYPE = { i32: 0x7f, i64: 0x7e, f32: 0x7d, f64: 0x7c, v128: 0x7b };

const SCALAR_OPS = {
  "i32.eqz": 0x45,
  "i32.eq": 0x46,
  "i32.lt_u": 0x49,
  "i32.gt_u": 0x4b,
  "i32.ge_u": 0x4f,
  "f32.lt": 0x5d,
  "f32.le": 0x5f,
  "i32.add": 0x6a,
  "i32.sub": 0x6b,
  "i32.mul": 0x6c,
  "i32.and": 0x71,
  "i32.or": 0x72,
  "i32.shl": 0x74,
  "i32.shr_u": 0x76,
  "f32.neg": 0x8c,
  "f32.sqrt": 0x91,
  "f32.add": 0x92,
  "f32.sub": 0x93,
  "f32.mul": 0x94,
  "f32.div": 0x95,
  "f32.convert_i32_s": 0xb2,
  "f32.convert_i32_u": 0xb3,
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
      if (tokens[pos] !== ")") throw new Error("Unclosed S-expression");
      pos++;
      return list;
    }
    return tok;
  }
  return parseOne();
}

function parseIntLit(tok) {
  if (tok.startsWith("0x") || tok.startsWith("0X")) {
    return parseInt(tok, 16) | 0;
  }
  if (tok.startsWith("-0x") || tok.startsWith("-0X")) {
    return (-parseInt(tok.slice(1), 16)) | 0;
  }
  return parseInt(tok, 10) | 0;
}

function unquote(tok) {
  return tok.slice(1, -1);
}

export function assembleWatToWasm(watSource) {
  const ast = parseSexps(tokenizeWat(watSource));
  if (!Array.isArray(ast) || ast[0] !== "module") {
    throw new Error("Expected top-level (module ...)");
  }

  const imports = [];
  const funcs = [];
  const funcNameToIdx = new Map();

  for (let i = 1; i < ast.length; i++) {
    const node = ast[i];
    if (!Array.isArray(node)) continue;
    if (node[0] === "import") {
      imports.push(node);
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
            for (let p = 1; p < sub.length; p++) {
              fn.params.push({ name: null, type: sub[p] });
            }
          }
          k++;
        } else if (sub[0] === "result") {
          for (let r = 1; r < sub.length; r++) fn.results.push(sub[r]);
          k++;
        } else if (sub[0] === "local") {
          if (sub.length === 3 && sub[1].startsWith("$")) {
            fn.locals.push({ name: sub[1], type: sub[2] });
          } else {
            for (let l = 1; l < sub.length; l++) {
              fn.locals.push({ name: null, type: sub[l] });
            }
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

  // Deduplicate function signatures in Type section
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
        throw new Error(`Unknown label ${lbl} in ${fn.name}`);
      }
      return parseInt(lbl, 10);
    }

    function resolveLocal(tok) {
      if (localMap.has(tok)) return localMap.get(tok);
      const n = parseInt(tok, 10);
      if (!Number.isNaN(n)) return n;
      throw new Error(`Unknown local ${tok} in ${fn.name}`);
    }

    function emitExpr(expr) {
      if (!Array.isArray(expr)) {
        throw new Error(`Unexpected bare token '${expr}' in ${fn.name}`);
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
        if (target === undefined) throw new Error(`Unknown function ${expr[1]}`);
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
      if (op === "f32.const") {
        code.push(0x43, ...encodeF32(parseFloat(expr[1])));
        return;
      }
      if (op === "v128.const") {
        const shape = expr[1];
        const ab = new ArrayBuffer(16);
        const dv = new DataView(ab);
        if (shape === "i8x16") {
          for (let lane = 0; lane < 16; lane++) {
            dv.setInt8(lane, parseIntLit(expr[2 + lane]));
          }
        } else if (shape === "i16x8") {
          for (let lane = 0; lane < 8; lane++) {
            dv.setInt16(lane * 2, parseIntLit(expr[2 + lane]), true);
          }
        } else if (shape === "i32x4") {
          for (let lane = 0; lane < 4; lane++) {
            dv.setInt32(lane * 4, parseIntLit(expr[2 + lane]), true);
          }
        } else if (shape === "f32x4") {
          for (let lane = 0; lane < 4; lane++) {
            dv.setFloat32(lane * 4, parseFloat(expr[2 + lane]), true);
          }
        } else {
          throw new Error(`Unsupported v128.const shape ${shape}`);
        }
        code.push(0xfd, 0x0c, ...new Uint8Array(ab));
        return;
      }
      if (op === "i8x16.shuffle") {
        const lanes = [];
        for (let lane = 0; lane < 16; lane++) {
          lanes.push(parseInt(expr[1 + lane], 10) & 0x1f);
        }
        emitExpr(expr[17]);
        emitExpr(expr[18]);
        code.push(0xfd, 0x0d, ...lanes);
        return;
      }
      if (op in MEM_OPS) {
        const info = MEM_OPS[op];
        let offset = 0;
        let align = info.align;
        let idx = 1;
        while (idx < expr.length && typeof expr[idx] === "string") {
          if (expr[idx].startsWith("offset=")) {
            offset = parseInt(expr[idx].slice(7), 10);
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
      throw new Error(`Unsupported WAT instruction '${op}' in ${fn.name}`);
    }

    for (const stmt of fn.body) emitExpr(stmt);
    code.push(0x0b); // function end

    // Compress consecutive locals of the same type into (count, valtype) groups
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
    for (const [cnt, vt] of localGroups) {
      localDecl.push(...uleb128(cnt), vt);
    }
    const bodyBytes = [...localDecl, ...code];
    return [...uleb128(bodyBytes.length), ...bodyBytes];
  }

  // Section 1: Type
  const typePayload = [...uleb128(types.length)];
  for (const t of types) {
    typePayload.push(
      0x60,
      ...uleb128(t.params.length),
      ...t.params,
      ...uleb128(t.results.length),
      ...t.results
    );
  }

  // Section 2: Import (memory)
  const importPayload = [...uleb128(imports.length)];
  for (const imp of imports) {
    const modName = unquote(imp[1]);
    const fieldName = unquote(imp[2]);
    const desc = imp[3];
    if (desc[0] !== "memory") throw new Error("Only memory imports supported");
    const minPages = parseInt(desc[1], 10);
    importPayload.push(
      ...encodeStr(modName),
      ...encodeStr(fieldName),
      0x02, // memory
      0x00, // limits: min only
      ...uleb128(minPages)
    );
  }

  // Section 3: Function
  const funcPayload = [...uleb128(funcTypeIdxs.length)];
  for (const tid of funcTypeIdxs) funcPayload.push(...uleb128(tid));

  // Section 7: Export
  const exportsList = funcs.filter((f) => f.exportName !== null);
  const exportPayload = [...uleb128(exportsList.length)];
  for (const f of exportsList) {
    exportPayload.push(...encodeStr(f.exportName), 0x00, ...uleb128(f.idx));
  }

  // Section 10: Code
  const codePayload = [...uleb128(funcs.length)];
  for (const f of funcs) {
    codePayload.push(...emitFuncBody(f));
  }

  return new Uint8Array([
    0x00, 0x61, 0x73, 0x6d, // "\0asm"
    0x01, 0x00, 0x00, 0x00, // version 1
    ...makeSection(1, typePayload),
    ...makeSection(2, importPayload),
    ...makeSection(3, funcPayload),
    ...makeSection(7, exportPayload),
    ...makeSection(10, codePayload),
  ]);
}

/* ============================================================================
 * 2. IEEE-754 F16 / Deterministic PRNG / Reference Math Helpers
 * ============================================================================ */

function f32ToF16(val) {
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
    return sign | ((m + (1 << (shift - 1))) >>> shift);
  }
  return sign | (newExp << 10) | ((mant + 0x0fff) >>> 13);
}

function f16ToF32(h) {
  const sign = (h & 0x8000) ? -1 : 1;
  const exp = (h >>> 10) & 0x1f;
  const mant = h & 0x03ff;
  if (exp === 0) return sign * Math.pow(2, -14) * (mant / 1024);
  if (exp === 31) return mant ? NaN : sign * Infinity;
  return sign * Math.pow(2, exp - 15) * (1 + mant / 1024);
}

function makeRng(seed = 0xa51e1234) {
  let s = seed >>> 0;
  return () => {
    s = (Math.imul(s ^ (s >>> 15), 0x85ebca6b) + 0x9e3779b9) >>> 0;
    return (s / 0x100000000) * 2.0 - 1.0;
  };
}

function maxAbsDiff(a, b) {
  let m = 0;
  for (let i = 0; i < a.length; i++) {
    const d = Math.abs(a[i] - b[i]);
    if (Number.isNaN(d)) return Infinity;
    if (d > m) m = d;
  }
  return m;
}

/* ============================================================================
 * 3. Live V8 WebAssembly SIMD128 Verification & Benchmark Runner
 * ============================================================================ */

function main() {
  const args = process.argv.slice(2);
  let watPath = DEFAULT_WAT;
  let emitPath = null;
  let iters = 200;

  for (let i = 0; i < args.length; i++) {
    if (args[i] === "-h" || args[i] === "--help") {
      console.log(
        "ASMIE Example 12: Live WebAssembly SIMD128 Kernel Verifier & Benchmark\n\n" +
          "Usage: node examples/12_wasm_browser_node/run_wasm_simd.mjs [options]\n\n" +
          "Options:\n" +
          "  --wat <path>         Path to wasm_simd128.wat (default: src/kernels/wasm/wasm_simd128.wat)\n" +
          "  --emit-wasm <path>   Optional path to write assembled .wasm binary\n" +
          "  --iters <N>          Benchmark iterations per kernel (default: 200)\n" +
          "  -h, --help           Show this help message"
      );
      return 0;
    } else if (args[i] === "--wat" && i + 1 < args.length) {
      watPath = args[++i];
    } else if (args[i] === "--emit-wasm" && i + 1 < args.length) {
      emitPath = args[++i];
    } else if (args[i] === "--iters" && i + 1 < args.length) {
      iters = Math.max(1, parseInt(args[++i], 10));
    }
  }

  const watSource = fs.readFileSync(watPath, "utf8");
  const wasmBytes = assembleWatToWasm(watSource);
  const valid = WebAssembly.validate(wasmBytes);
  if (!valid) {
    console.error("[FAIL] WebAssembly.validate() rejected assembled wasm_simd128.wat!");
    return 1;
  }
  if (emitPath) {
    fs.writeFileSync(emitPath, wasmBytes);
  }

  const memory = new WebAssembly.Memory({ initial: 32 }); // 2 MiB linear memory
  const instance = new WebAssembly.Instance(new WebAssembly.Module(wasmBytes), {
    env: { memory },
  });
  const ex = instance.exports;
  const u8 = new Uint8Array(memory.buffer);
  const f32 = new Float32Array(memory.buffer);
  const dv = new DataView(memory.buffer);
  const rng = makeRng(202612);

  console.log("=== ASMIE WebAssembly SIMD128 Live Node.js V8 Verification ===");
  console.log(
    `  Source  : ${path.relative(process.cwd(), watPath)} -> ${wasmBytes.length} B WASM (WebAssembly.validate=PASS)`
  );
  console.log(`  Runtime : Node.js ${process.version} | V8 ${process.versions.v8} | iters=${iters}\n`);
  console.log(
    "Kernel                       | Dims          | MaxAbsErr | JS (us)   | WASM (us) | Speedup | Status"
  );
  console.log(
    "-----------------------------+---------------+-----------+-----------+-----------+---------+-------"
  );

  let allPass = true;

  function report(name, dims, err, jsUs, wasmUs, tol) {
    const ok = err <= tol;
    if (!ok) allPass = false;
    const sp = wasmUs > 0 ? jsUs / wasmUs : 1.0;
    console.log(
      `${name.padEnd(28)} | ${dims.padEnd(13)} | ${err.toExponential(2).padStart(9)} | ` +
        `${jsUs.toFixed(2).padStart(9)} | ${wasmUs.toFixed(2).padStart(9)} | ` +
        `${sp.toFixed(2).padStart(6)}x | ${ok ? "PASS" : "FAIL"}`
    );
  }

  // 1. vec_dot_f32 (N=1027 -> exercises 8-wide, 4-wide, and scalar tail!)
  {
    const N = 1027;
    const outOff = 64, wOff = 256, xOff = 8192;
    const wArr = new Float32Array(N);
    const xArr = new Float32Array(N);
    for (let i = 0; i < N; i++) {
      wArr[i] = rng();
      xArr[i] = rng();
    }
    f32.set(wArr, wOff / 4);
    f32.set(xArr, xOff / 4);

    let refDot = 0;
    const t0 = performance.now();
    for (let it = 0; it < iters; it++) {
      let s = 0;
      for (let i = 0; i < N; i++) s += wArr[i] * xArr[i];
      refDot = s;
    }
    const t1 = performance.now();
    for (let it = 0; it < iters; it++) {
      ex.asmie_vec_dot_f32_wasm(outOff, wOff, xOff, N);
    }
    const t2 = performance.now();
    const got = dv.getFloat32(outOff, true);
    report(
      "asmie_vec_dot_f32_wasm",
      `N=${N}`,
      Math.abs(got - refDot),
      ((t1 - t0) * 1000) / iters,
      ((t2 - t1) * 1000) / iters,
      1e-4
    );
  }

  // 2. gemv_f32 (M=131, K=259 -> exercises 4-row unroll + tail rows + K tail!)
  {
    const M = 131, K = 259;
    const yOff = 64, xOff = 4096, wOff = 8192;
    const wArr = new Float32Array(M * K);
    const xArr = new Float32Array(K);
    const yRef = new Float32Array(M);
    for (let i = 0; i < M * K; i++) wArr[i] = rng() * 0.5;
    for (let i = 0; i < K; i++) xArr[i] = rng();
    f32.set(wArr, wOff / 4);
    f32.set(xArr, xOff / 4);

    const t0 = performance.now();
    for (let it = 0; it < iters; it++) {
      for (let r = 0; r < M; r++) {
        let s = 0;
        const base = r * K;
        for (let c = 0; c < K; c++) s += wArr[base + c] * xArr[c];
        yRef[r] = s;
      }
    }
    const t1 = performance.now();
    for (let it = 0; it < iters; it++) {
      ex.asmie_gemv_f32_wasm(yOff, wOff, xOff, M, K);
    }
    const t2 = performance.now();
    const yGot = f32.subarray(yOff / 4, yOff / 4 + M);
    report(
      "asmie_gemv_f32_wasm",
      `${M}x${K}`,
      maxAbsDiff(yGot, yRef),
      ((t1 - t0) * 1000) / iters,
      ((t2 - t1) * 1000) / iters,
      1e-4
    );
  }

  // 3. vec_dot_q8_0_q8_0 (N=1024 -> 32 blocks x 34B, i32x4.dot_i16x8_s)
  {
    const N = 1024, nb = N / 32;
    const outOff = 64, wOff = 256, xOff = 4096;
    for (let b = 0; b < nb; b++) {
      const wp = wOff + b * 34;
      const xp = xOff + b * 34;
      dv.setUint16(wp, f32ToF16(0.05 + Math.abs(rng()) * 0.2), true);
      dv.setUint16(xp, f32ToF16(0.05 + Math.abs(rng()) * 0.2), true);
      for (let j = 0; j < 32; j++) {
        dv.setInt8(wp + 2 + j, Math.round(rng() * 120));
        dv.setInt8(xp + 2 + j, Math.round(rng() * 120));
      }
    }

    let refDot = 0;
    const t0 = performance.now();
    for (let it = 0; it < iters; it++) {
      let sum = 0;
      for (let b = 0; b < nb; b++) {
        const wp = wOff + b * 34;
        const xp = xOff + b * 34;
        let isum = 0;
        for (let j = 0; j < 32; j++) isum += dv.getInt8(wp + 2 + j) * dv.getInt8(xp + 2 + j);
        sum += isum * (f16ToF32(dv.getUint16(wp, true)) * f16ToF32(dv.getUint16(xp, true)));
      }
      refDot = sum;
    }
    const t1 = performance.now();
    for (let it = 0; it < iters; it++) {
      ex.asmie_vec_dot_q8_0_q8_0_wasm(outOff, wOff, xOff, N);
    }
    const t2 = performance.now();
    const got = dv.getFloat32(outOff, true);
    report(
      "asmie_vec_dot_q8_0_q8_0_wasm",
      `N=${N}`,
      Math.abs(got - refDot),
      ((t1 - t0) * 1000) / iters,
      ((t2 - t1) * 1000) / iters,
      1e-3
    );
  }

  // 4. gemv_tq1_58_lut (M=64, K=512 -> T-MAC 16x128 register-LUT via i8x16.swizzle!)
  {
    const M = 64, K = 512, nb = K / 128, strips = M / 16;
    const yOff = 64, lutOff = 4096, tileOff = 16384;

    // Build activation LUT blocks (1056B each)
    for (let kb = 0; kb < nb; kb++) {
      const lp = lutOff + kb * 1056;
      const q = new Int8Array(128);
      for (let i = 0; i < 128; i++) q[i] = Math.round(rng() * 60);
      dv.setFloat32(lp + 1024, 0.04 + Math.abs(rng()) * 0.1, true);
      for (let p = 0; p < 64; p++) {
        const a = q[2 * p], b = q[2 * p + 1];
        const tbl = [-a - b, -a, -a + b, -b, 0, b, a - b, a, a + b, 0, 0, 0, 0, 0, 0, 0];
        for (let e = 0; e < 16; e++) dv.setInt8(lp + p * 16 + e, tbl[e]);
      }
    }

    // Build pre-packed 16x128 tiles (544B each)
    for (let st = 0; st < strips; st++) {
      for (let kb = 0; kb < nb; kb++) {
        const tp = tileOff + (st * nb + kb) * 544;
        for (let r = 0; r < 16; r++) {
          dv.setUint16(tp + r * 2, f32ToF16(0.1 + Math.abs(rng()) * 0.4), true);
        }
        for (let g = 0; g < 16; g++) {
          for (let b = 0; b < 32; b++) {
            const lo = Math.floor((rng() + 1) * 4.49) % 9;
            const hi = Math.floor((rng() + 1) * 4.49) % 9;
            u8[tp + 32 + g * 32 + b] = lo | (hi << 4);
          }
        }
      }
    }

    const yRef = new Float32Array(M);
    const t0 = performance.now();
    for (let it = 0; it < iters; it++) {
      yRef.fill(0);
      for (let st = 0; st < strips; st++) {
        for (let kb = 0; kb < nb; kb++) {
          const tp = tileOff + (st * nb + kb) * 544;
          const lp = lutOff + kb * 1056;
          const dx = dv.getFloat32(lp + 1024, true);
          const acc = new Int32Array(16);
          for (let g = 0; g < 16; g++) {
            const qbase = tp + 32 + g * 32;
            const lbase = lp + g * 64;
            for (let r = 0; r < 16; r++) {
              const b0 = u8[qbase + r];
              const b1 = u8[qbase + 16 + r];
              acc[r] += dv.getInt8(lbase + 0 + (b0 & 0x0f));
              acc[r] += dv.getInt8(lbase + 16 + (b1 & 0x0f));
              acc[r] += dv.getInt8(lbase + 32 + (b0 >>> 4));
              acc[r] += dv.getInt8(lbase + 48 + (b1 >>> 4));
            }
          }
          for (let r = 0; r < 16; r++) {
            yRef[st * 16 + r] += acc[r] * f16ToF32(dv.getUint16(tp + r * 2, true)) * dx;
          }
        }
      }
    }
    const t1 = performance.now();
    for (let it = 0; it < iters; it++) {
      ex.asmie_gemv_tq1_58_lut_wasm(yOff, tileOff, lutOff, M, K);
    }
    const t2 = performance.now();
    const yGot = f32.subarray(yOff / 4, yOff / 4 + M);
    report(
      "asmie_gemv_tq1_58_lut_wasm",
      `${M}x${K}`,
      maxAbsDiff(yGot, yRef),
      ((t1 - t0) * 1000) / iters,
      ((t2 - t1) * 1000) / iters,
      1e-3
    );
  }

  // 5. rmsnorm_f32 (N=1027 -> exercises 4-wide SIMD + tail!)
  {
    const N = 1027;
    const outOff = 64, xOff = 8192, wOff = 16384;
    const xArr = new Float32Array(N);
    const wArr = new Float32Array(N);
    const oRef = new Float32Array(N);
    for (let i = 0; i < N; i++) {
      xArr[i] = rng() * 2.0;
      wArr[i] = 0.8 + rng() * 0.4;
    }
    f32.set(xArr, xOff / 4);
    f32.set(wArr, wOff / 4);

    const eps = 1e-5;
    const t0 = performance.now();
    for (let it = 0; it < iters; it++) {
      let ss = 0;
      for (let i = 0; i < N; i++) ss += xArr[i] * xArr[i];
      const inv = 1.0 / Math.sqrt(ss / N + eps);
      for (let i = 0; i < N; i++) oRef[i] = xArr[i] * inv * wArr[i];
    }
    const t1 = performance.now();
    for (let it = 0; it < iters; it++) {
      ex.asmie_rmsnorm_f32_wasm(outOff, xOff, wOff, N, eps);
    }
    const t2 = performance.now();
    const oGot = f32.subarray(outOff / 4, outOff / 4 + N);
    report(
      "asmie_rmsnorm_f32_wasm",
      `N=${N}`,
      maxAbsDiff(oGot, oRef),
      ((t1 - t0) * 1000) / iters,
      ((t2 - t1) * 1000) / iters,
      1e-5
    );
  }

  // 6. swiglu_f32 (N=1027 -> exercises 4-wide Cody-Waite degree-6 expf + tail!)
  {
    const N = 1027;
    const outOff = 64, gOff = 8192, uOff = 16384;
    const gArr = new Float32Array(N);
    const uArr = new Float32Array(N);
    const oRef = new Float32Array(N);
    for (let i = 0; i < N; i++) {
      gArr[i] = rng() * 6.0;
      uArr[i] = rng() * 2.0;
    }
    gArr[0] = -100.0; // Underflow flush check
    f32.set(gArr, gOff / 4);
    f32.set(uArr, uOff / 4);

    const t0 = performance.now();
    for (let it = 0; it < iters; it++) {
      for (let i = 0; i < N; i++) {
        const g = gArr[i];
        const s = g < -88.0 ? 0.0 : g / (1.0 + Math.exp(-g));
        oRef[i] = s * uArr[i];
      }
    }
    const t1 = performance.now();
    for (let it = 0; it < iters; it++) {
      ex.asmie_swiglu_f32_wasm(outOff, gOff, uOff, N);
    }
    const t2 = performance.now();
    const oGot = f32.subarray(outOff / 4, outOff / 4 + N);
    report(
      "asmie_swiglu_f32_wasm",
      `N=${N}`,
      maxAbsDiff(oGot, oRef),
      ((t1 - t0) * 1000) / iters,
      ((t2 - t1) * 1000) / iters,
      1e-5
    );
  }

  console.log(
    `\n[DONE] WebAssembly SIMD128 verification: ${allPass ? "ALL 6 EXPORTS PASSED!" : "FAILED"}`
  );
  return allPass ? 0 : 1;
}

if (process.argv[1] && path.resolve(process.argv[1]) === __filename) {
  process.exit(main());
}
