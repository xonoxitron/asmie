#!/usr/bin/env node
/**
 * ASMIE - Assembly Inference Engine
 * Example 12a: Zero-Dependency Node.js WebAssembly SIMD128 (WASM32 + WASM64 Memory64) Runner
 *
 * Reads ASMIE's real `src/kernels/wasm/wasm_simd128.wat` (WASM32 bounded 4 GiB) AND
 * `src/kernels/wasm/wasm64_simd128.wat` (Memory64 i64 8 GiB) directly from disk,
 * assembles both into spec-compliant WebAssembly binaries in pure ES JavaScript
 * (ZERO npm packages, ZERO external wat2wasm/wasm-tools needed!), validates both
 * with V8's `WebAssembly.validate()`, and executes ALL 7 exported SIMD128 kernels
 * on BOTH WASM32 and WASM64 live against JS FP64 reference implementations:
 *   1. asmie_vec_dot_f32_wasm         (4-wide f32x4 2x unrolled dot product)
 *   2. asmie_gemv_f32_wasm            (4-row unrolled f32x4 GEMV + tail rows)
 *   3. asmie_vec_dot_q8_0_q8_0_wasm   (i32x4.dot_i16x8_s exact int8 dot)
 *   4. asmie_vec_dot_q4_0_q8_0_wasm   (split-half nibble unpack + i32x4.dot_i16x8_s)
 *   5. asmie_gemv_tq1_58_lut_wasm     (16x128 T-MAC LUT via i8x16.swizzle!)
 *   6. asmie_rmsnorm_f32_wasm         (2-pass f32x4 RMSNorm)
 *   7. asmie_swiglu_f32_wasm          (4-wide Cody-Waite degree-6 expf SwiGLU)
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
const DEFAULT_WAT32 = path.resolve(__dirname, "../../src/kernels/wasm/wasm_simd128.wat");
const DEFAULT_WAT64 = path.resolve(__dirname, "../../src/kernels/wasm/wasm64_simd128.wat");

/* ============================================================================
 * 1. Zero-Dependency Spec-Exact WAT -> WASM32 / WASM64 + SIMD128 Assembler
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
      if (tokens[pos] !== ")") throw new Error("Unclosed S-expression");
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
    throw new Error("Expected top-level (module ...)");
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
          throw new Error(`Unsupported v128.const shape ${shape}`);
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
      throw new Error(`Unsupported WAT instruction '${op}' in ${fn.name}`);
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

  // Section 1: Type
  const typePayload = [...uleb128(types.length)];
  for (const t of types) {
    typePayload.push(0x60, ...uleb128(t.params.length), ...t.params, ...uleb128(t.results.length), ...t.results);
  }
  sections.push(...makeSection(1, typePayload));

  // Section 2: Import (optional)
  if (imports.length > 0) {
    const importPayload = [...uleb128(imports.length)];
    for (const imp of imports) {
      const modName = unquote(imp[1]);
      const fieldName = unquote(imp[2]);
      const desc = imp[3];
      if (desc[0] !== "memory") throw new Error("Only memory imports supported");
      let dk = 1;
      let is64 = false;
      if (desc[dk] === "i64") { is64 = true; dk++; }
      else if (desc[dk] === "i32") { dk++; }
      const minP = BigInt(desc[dk++]);
      const maxP = dk < desc.length ? BigInt(desc[dk++]) : null;
      importPayload.push(...encodeStr(modName), ...encodeStr(fieldName), 0x02, ...encodeMemLimits(is64, minP, maxP));
    }
    sections.push(...makeSection(2, importPayload));
  }

  // Section 3: Function
  const funcPayload = [...uleb128(funcTypeIdxs.length)];
  for (const tid of funcTypeIdxs) funcPayload.push(...uleb128(tid));
  sections.push(...makeSection(3, funcPayload));

  // Section 5: Memory (optional)
  if (memories.length > 0) {
    const memPayload = [...uleb128(memories.length)];
    for (const m of memories) {
      memPayload.push(...encodeMemLimits(m.is64, m.minPages, m.maxPages));
    }
    sections.push(...makeSection(5, memPayload));
  }

  // Section 7: Export
  const fnExports = funcs.filter((f) => f.exportName !== null);
  const totalExports = memExports.length + fnExports.length;
  const exportPayload = [...uleb128(totalExports)];
  for (const me of memExports) exportPayload.push(...encodeStr(me.name), 0x02, ...uleb128(me.idx));
  for (const f of fnExports) exportPayload.push(...encodeStr(f.exportName), 0x00, ...uleb128(f.idx));
  sections.push(...makeSection(7, exportPayload));

  // Section 10: Code
  const codePayload = [...uleb128(funcs.length)];
  for (const f of funcs) codePayload.push(...emitFuncBody(f));
  sections.push(...makeSection(10, codePayload));

  return new Uint8Array([0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00, ...sections]);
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
  const newExp = exp - 112;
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
 * 3. Live Suite Runner (Shared Across Both WASM32 and WASM64 Memory64!)
 * ============================================================================ */

function createMemory64(initialPages) {
  const attempts = [
    { initial: BigInt(initialPages), address: "i64" },
    { initial: BigInt(initialPages), index: "i64" },
    { initial: initialPages, index: "i64" },
  ];
  let lastErr = null;
  for (const desc of attempts) {
    try {
      return new WebAssembly.Memory(desc);
    } catch (err) {
      lastErr = err;
    }
  }
  throw lastErr;
}

function growMemoryPages(memory, deltaPages, is64) {
  if (is64) {
    try {
      memory.grow(BigInt(deltaPages));
      return;
    } catch (err) {
      if (!(err instanceof TypeError)) throw err;
    }
  }
  memory.grow(deltaPages);
}

function verifyModule(label, watPath, is64, iters, emitPath) {
  const watSource = fs.readFileSync(watPath, "utf8");
  const wasmBytes = assembleWatToWasm(watSource);
  const valid = WebAssembly.validate(wasmBytes);
  if (!valid) {
    console.error(`[FAIL] ${label}: WebAssembly.validate() rejected ${watPath}!`);
    return false;
  }
  if (emitPath) {
    fs.writeFileSync(emitPath, wasmBytes);
  }

  let memory = null;
  let importsObj = {};
  if (watSource.includes('(import "env" "memory"')) {
    memory = is64 ? createMemory64(32) : new WebAssembly.Memory({ initial: 32 });
    importsObj = { env: { memory } };
  }
  const instance = new WebAssembly.Instance(new WebAssembly.Module(wasmBytes), importsObj);
  const ex = instance.exports;
  if (!memory) {
    memory = ex.memory;
    growMemoryPages(memory, 31, is64); // Grow from 1 page to 32 pages (2 MiB)
  }

  const ptr = is64 ? (v) => BigInt(v) : (v) => v;
  const u8 = new Uint8Array(memory.buffer);
  const f32 = new Float32Array(memory.buffer);
  const dv = new DataView(memory.buffer);
  const rng = makeRng(is64 ? 202664 : 202632);

  console.log(`\n=== ASMIE ${label} Live Node.js V8 Verification ===`);
  console.log(
    `  Source  : ${path.relative(process.cwd(), watPath)} -> ${wasmBytes.length} B WASM (WebAssembly.validate=PASS)`
  );
  console.log(
    `  Runtime : Node.js ${process.version} | V8 ${process.versions.v8} | addr=${is64 ? "Memory64 (i64)" : "WASM32 (i32)"} | iters=${iters}\n`
  );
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

  // 1. vec_dot_f32
  {
    const N = 1027, outOff = 64, wOff = 256, xOff = 8192;
    const wArr = new Float32Array(N), xArr = new Float32Array(N);
    for (let i = 0; i < N; i++) { wArr[i] = rng(); xArr[i] = rng(); }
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
    for (let it = 0; it < iters; it++) ex.asmie_vec_dot_f32_wasm(ptr(outOff), ptr(wOff), ptr(xOff), ptr(N));
    const t2 = performance.now();
    report("asmie_vec_dot_f32_wasm", `N=${N}`, Math.abs(dv.getFloat32(outOff, true) - refDot),
      ((t1 - t0) * 1000) / iters, ((t2 - t1) * 1000) / iters, 1e-4);
  }

  // 2. gemv_f32
  {
    const M = 131, K = 259, yOff = 64, xOff = 4096, wOff = 8192;
    const wArr = new Float32Array(M * K), xArr = new Float32Array(K), yRef = new Float32Array(M);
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
    for (let it = 0; it < iters; it++) ex.asmie_gemv_f32_wasm(ptr(yOff), ptr(wOff), ptr(xOff), ptr(M), ptr(K));
    const t2 = performance.now();
    report("asmie_gemv_f32_wasm", `${M}x${K}`, maxAbsDiff(f32.subarray(yOff / 4, yOff / 4 + M), yRef),
      ((t1 - t0) * 1000) / iters, ((t2 - t1) * 1000) / iters, 1e-4);
  }

  // 3. vec_dot_q8_0_q8_0
  {
    const N = 1024, nb = N / 32, outOff = 64, wOff = 256, xOff = 4096;
    for (let b = 0; b < nb; b++) {
      const wp = wOff + b * 34, xp = xOff + b * 34;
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
        const wp = wOff + b * 34, xp = xOff + b * 34;
        let isum = 0;
        for (let j = 0; j < 32; j++) isum += dv.getInt8(wp + 2 + j) * dv.getInt8(xp + 2 + j);
        sum += isum * (f16ToF32(dv.getUint16(wp, true)) * f16ToF32(dv.getUint16(xp, true)));
      }
      refDot = sum;
    }
    const t1 = performance.now();
    for (let it = 0; it < iters; it++) ex.asmie_vec_dot_q8_0_q8_0_wasm(ptr(outOff), ptr(wOff), ptr(xOff), ptr(N));
    const t2 = performance.now();
    report("asmie_vec_dot_q8_0_q8_0_wasm", `N=${N}`, Math.abs(dv.getFloat32(outOff, true) - refDot),
      ((t1 - t0) * 1000) / iters, ((t2 - t1) * 1000) / iters, 1e-3);
  }

  // 4. vec_dot_q4_0_q8_0 (18B Q4_0 split-half nibble blocks x 34B Q8_0 blocks)
  {
    const N = 1024, nb = N / 32, outOff = 64, wOff = 256, xOff = 4096;
    for (let b = 0; b < nb; b++) {
      const wp = wOff + b * 18, xp = xOff + b * 34;
      dv.setUint16(wp, f32ToF16(0.05 + Math.abs(rng()) * 0.25), true);
      dv.setUint16(xp, f32ToF16(0.05 + Math.abs(rng()) * 0.25), true);
      for (let j = 0; j < 16; j++) {
        const lo = Math.floor((rng() + 1) * 7.99) & 0x0f;
        const hi = Math.floor((rng() + 1) * 7.99) & 0x0f;
        u8[wp + 2 + j] = lo | (hi << 4);
      }
      for (let j = 0; j < 32; j++) {
        dv.setInt8(xp + 2 + j, Math.round(rng() * 120));
      }
    }
    let refDot = 0;
    const t0 = performance.now();
    for (let it = 0; it < iters; it++) {
      let sum = 0;
      for (let b = 0; b < nb; b++) {
        const wp = wOff + b * 18, xp = xOff + b * 34;
        let isum = 0;
        for (let j = 0; j < 16; j++) {
          const qb = u8[wp + 2 + j];
          const wlo = (qb & 0x0f) - 8;
          const whi = (qb >>> 4) - 8;
          isum += wlo * dv.getInt8(xp + 2 + j) + whi * dv.getInt8(xp + 18 + j);
        }
        sum += isum * (f16ToF32(dv.getUint16(wp, true)) * f16ToF32(dv.getUint16(xp, true)));
      }
      refDot = sum;
    }
    const t1 = performance.now();
    for (let it = 0; it < iters; it++) ex.asmie_vec_dot_q4_0_q8_0_wasm(ptr(outOff), ptr(wOff), ptr(xOff), ptr(N));
    const t2 = performance.now();
    report("asmie_vec_dot_q4_0_q8_0_wasm", `N=${N}`, Math.abs(dv.getFloat32(outOff, true) - refDot),
      ((t1 - t0) * 1000) / iters, ((t2 - t1) * 1000) / iters, 1e-3);
  }

  // 5. gemv_tq1_58_lut (i8x16.swizzle T-MAC 16x128 tiles)
  {
    const M = 64, K = 512, nb = K / 128, strips = M / 16;
    const yOff = 64, lutOff = 4096, tileOff = 16384;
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
    for (let st = 0; st < strips; st++) {
      for (let kb = 0; kb < nb; kb++) {
        const tp = tileOff + (st * nb + kb) * 544;
        for (let r = 0; r < 16; r++) dv.setUint16(tp + r * 2, f32ToF16(0.1 + Math.abs(rng()) * 0.4), true);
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
          const tp = tileOff + (st * nb + kb) * 544, lp = lutOff + kb * 1056;
          const dx = dv.getFloat32(lp + 1024, true);
          const acc = new Int32Array(16);
          for (let g = 0; g < 16; g++) {
            const qbase = tp + 32 + g * 32, lbase = lp + g * 64;
            for (let r = 0; r < 16; r++) {
              const b0 = u8[qbase + r], b1 = u8[qbase + 16 + r];
              acc[r] += dv.getInt8(lbase + 0 + (b0 & 0x0f));
              acc[r] += dv.getInt8(lbase + 16 + (b1 & 0x0f));
              acc[r] += dv.getInt8(lbase + 32 + (b0 >>> 4));
              acc[r] += dv.getInt8(lbase + 48 + (b1 >>> 4));
            }
          }
          for (let r = 0; r < 16; r++) yRef[st * 16 + r] += acc[r] * f16ToF32(dv.getUint16(tp + r * 2, true)) * dx;
        }
      }
    }
    const t1 = performance.now();
    for (let it = 0; it < iters; it++) ex.asmie_gemv_tq1_58_lut_wasm(ptr(yOff), ptr(tileOff), ptr(lutOff), ptr(M), ptr(K));
    const t2 = performance.now();
    report("asmie_gemv_tq1_58_lut_wasm", `${M}x${K}`, maxAbsDiff(f32.subarray(yOff / 4, yOff / 4 + M), yRef),
      ((t1 - t0) * 1000) / iters, ((t2 - t1) * 1000) / iters, 1e-3);
  }

  // 6. rmsnorm_f32
  {
    const N = 1027, outOff = 64, xOff = 8192, wOff = 16384, eps = 1e-5;
    const xArr = new Float32Array(N), wArr = new Float32Array(N), oRef = new Float32Array(N);
    for (let i = 0; i < N; i++) { xArr[i] = rng() * 2.0; wArr[i] = 0.8 + rng() * 0.4; }
    f32.set(xArr, xOff / 4);
    f32.set(wArr, wOff / 4);
    const t0 = performance.now();
    for (let it = 0; it < iters; it++) {
      let ss = 0;
      for (let i = 0; i < N; i++) ss += xArr[i] * xArr[i];
      const inv = 1.0 / Math.sqrt(ss / N + eps);
      for (let i = 0; i < N; i++) oRef[i] = xArr[i] * inv * wArr[i];
    }
    const t1 = performance.now();
    for (let it = 0; it < iters; it++) ex.asmie_rmsnorm_f32_wasm(ptr(outOff), ptr(xOff), ptr(wOff), ptr(N), eps);
    const t2 = performance.now();
    report("asmie_rmsnorm_f32_wasm", `N=${N}`, maxAbsDiff(f32.subarray(outOff / 4, outOff / 4 + N), oRef),
      ((t1 - t0) * 1000) / iters, ((t2 - t1) * 1000) / iters, 1e-5);
  }

  // 7. swiglu_f32
  {
    const N = 1027, outOff = 64, gOff = 8192, uOff = 16384;
    const gArr = new Float32Array(N), uArr = new Float32Array(N), oRef = new Float32Array(N);
    for (let i = 0; i < N; i++) { gArr[i] = rng() * 6.0; uArr[i] = rng() * 2.0; }
    gArr[0] = -100.0;
    f32.set(gArr, gOff / 4);
    f32.set(uArr, uOff / 4);
    const t0 = performance.now();
    for (let it = 0; it < iters; it++) {
      for (let i = 0; i < N; i++) {
        const g = gArr[i];
        oRef[i] = (g < -88.0 ? 0.0 : g / (1.0 + Math.exp(-g))) * uArr[i];
      }
    }
    const t1 = performance.now();
    for (let it = 0; it < iters; it++) ex.asmie_swiglu_f32_wasm(ptr(outOff), ptr(gOff), ptr(uOff), ptr(N));
    const t2 = performance.now();
    report("asmie_swiglu_f32_wasm", `N=${N}`, maxAbsDiff(f32.subarray(outOff / 4, outOff / 4 + N), oRef),
      ((t1 - t0) * 1000) / iters, ((t2 - t1) * 1000) / iters, 1e-5);
  }

  return allPass;
}

function runtimeSupportsMemory64() {
  // Minimal 13-byte (module (memory i64 1)) probe
  return WebAssembly.validate(new Uint8Array([0, 97, 115, 109, 1, 0, 0, 0, 5, 3, 1, 4, 1]));
}

function main() {
  const args = process.argv.slice(2);
  let wat32Path = DEFAULT_WAT32;
  let wat64Path = DEFAULT_WAT64;
  let emitPath = null;
  let iters = 150;
  let skipWasm64 = false;

  for (let i = 0; i < args.length; i++) {
    if (args[i] === "-h" || args[i] === "--help") {
      console.log(
        "ASMIE Example 12: Live WebAssembly SIMD128 (WASM32 + WASM64 Memory64) Verifier\n\n" +
          "Usage: node examples/12_wasm_browser_node/run_wasm_simd.mjs [options]\n\n" +
          "Options:\n" +
          "  --wat <path>         Path to WASM32 WAT (default: src/kernels/wasm/wasm_simd128.wat)\n" +
          "  --wat64 <path>       Path to WASM64 WAT (default: src/kernels/wasm/wasm64_simd128.wat)\n" +
          "  --skip-wasm64        Skip Memory64 verification\n" +
          "  --emit-wasm <path>   Optional path to write assembled WASM32 binary\n" +
          "  --iters <N>          Benchmark iterations per kernel (default: 150)\n" +
          "  -h, --help           Show this help message"
      );
      return 0;
    } else if (args[i] === "--wat" && i + 1 < args.length) {
      wat32Path = args[++i];
    } else if (args[i] === "--wat64" && i + 1 < args.length) {
      wat64Path = args[++i];
    } else if (args[i] === "--skip-wasm64") {
      skipWasm64 = true;
    } else if (args[i] === "--emit-wasm" && i + 1 < args.length) {
      emitPath = args[++i];
    } else if (args[i] === "--iters" && i + 1 < args.length) {
      iters = Math.max(1, parseInt(args[++i], 10));
    }
  }

  const pass32 = verifyModule("WASM32 SIMD128", wat32Path, false, iters, emitPath);
  let pass64 = true;
  let ran64 = false;
  if (!skipWasm64 && fs.existsSync(wat64Path)) {
    if (runtimeSupportsMemory64()) {
      ran64 = true;
      pass64 = verifyModule("WASM64 Memory64 SIMD128", wat64Path, true, iters, null);
    } else {
      const wasm64Bytes = assembleWatToWasm(fs.readFileSync(wat64Path, "utf8"));
      console.log(
        `\n[SKIP] WASM64 Memory64 SIMD128: assembled ${wasm64Bytes.length} B, ` +
          `but runtime (${process.version}) does not support WebAssembly Memory64.`
      );
    }
  }

  const ok = pass32 && pass64;
  const label = ran64 ? "WASM32 + WASM64 Memory64" : "WASM32";
  const count = ran64 ? "ALL 14 EXPORTS PASSED!" : "ALL 7 EXPORTS PASSED!";
  console.log(
    `\n[DONE] WebAssembly SIMD128 verification (${label}): ${ok ? count : "FAILED"}`
  );
  return ok ? 0 : 1;
}

if (process.argv[1] && path.resolve(process.argv[1]) === __filename) {
  process.exit(main());
}
