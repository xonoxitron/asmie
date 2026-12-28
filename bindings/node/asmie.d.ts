/**
 * ASMIE - Assembly Inference Engine (v0.5.0)
 * bindings/node/asmie.d.ts - TypeScript Definitions for Zero-Dependency ESM SDK
 */

export declare const VERSION: string;

export type IsaTier =
  | "auto"
  | "portable"
  | "sse2"
  | "avx2"
  | "avx512"
  | "neon"
  | "i8mm"
  | "sve2"
  | "armv7"
  | "rvv"
  | "wasm";

export type KvDtype = "f32" | "f16" | "i8" | "q8_0" | "q4_0";
export type KvType = KvDtype | "turboquant";
export type SpeculativeMode = "off" | "ngram" | "layerskip" | "draft";

export interface AsmieErrorDetails {
  code?: string;
  exitCode?: number | null;
  stderr?: string;
  missingMask?: string | null;
  missingFeatures?: string[] | null;
}

export declare class AsmieError extends Error {
  readonly code: string;
  readonly exitCode: number | null;
  readonly stderr: string;
  readonly missingMask: string | null;
  readonly missingFeatures: string[] | null;
  constructor(message: string, details?: AsmieErrorDetails);
}

export interface ClientOptions {
  cliPath?: string;
  cwd?: string;
  env?: Record<string, string | undefined>;
  timeoutMs?: number;
}

export interface RunOptions {
  timeoutMs?: number;
  signal?: AbortSignal;
}

export interface HostFeaturesOptions extends RunOptions {
  isa?: IsaTier;
}

export interface HostFeaturesResult {
  version: string;
  arch: string;
  num_cores: number;
  l1d_bytes: number;
  l2_bytes: number;
  l3_bytes: number;
  cacheline_bytes: number;
  vlen_bytes: number;
  isa_mask: string;
  isa_features: string[];
  active_backend: string;
  active_isa_mask: string;
}

export interface CommonModelOptions extends RunOptions {
  model?: string;
  config?: string;
  tokenizer?: string;
  verifySha256?: string;
  noMmap?: boolean;
  streamLayers?: boolean;
  threads?: number;
  isa?: IsaTier;
  kvDtype?: KvDtype;
  kvType?: KvType;
  turboquantKv?: boolean;
  lora?: string;
  loraSha256?: string;
  prefixSave?: string;
  prefixLoad?: string;
  sinkLen?: number;
  ringCap?: number;
  noFused?: boolean;
  repack?: boolean;
  adaptiveKv?: boolean;
}

export interface ModelInfo {
  path: string;
  format: string;
  file_bytes: number;
  arch: string;
  norm: string;
  act: string;
  weight_dtype: string;
  n_layers: number;
  hidden_size: number;
  intermediate_size: number;
  n_heads: number;
  n_kv_heads: number;
  head_dim: number;
  vocab_size: number;
  max_seq_len: number;
  rope_freq_base: number;
  n_experts: number;
  kv_lora_rank: number;
}

export interface RamBudget {
  kv_dtype: string;
  kv_sink_len: number;
  activation_peak_bytes: number;
  kv_cache_bytes: number;
  lut_scratch_bytes: number;
  stream_buf_bytes: number;
  total_ram_bytes: number;
}

export interface InfoResult {
  version: string;
  cpu: Omit<HostFeaturesResult, "version">;
  model?: ModelInfo;
  ram_budget?: RamBudget;
}

export interface VerifyModelResult {
  verified: boolean;
  mode: "embedded" | "pinned";
  sha256: string;
  file_bytes: number;
  info: InfoResult;
}

export interface ExportAsmieOptions extends RunOptions {
  sha256?: boolean;
  config?: string;
  tokenizer?: string;
}

export interface ExportAsmieResult {
  version: string;
  exported: string;
  has_crc32: boolean;
  has_sha256: boolean;
  sha256?: string;
}

export interface OpProfileEntry {
  calls: number;
  ns: number;
  cycles: number;
}

export interface OpProfile {
  tokens_profiled: number;
  norm: OpProfileEntry;
  qkv: OpProfileEntry;
  rope: OpProfileEntry;
  attn: OpProfileEntry;
  ffn: OpProfileEntry;
  lm_head: OpProfileEntry;
  sample: OpProfileEntry;
  other: OpProfileEntry;
}

export interface GenerateOptions extends CommonModelOptions {
  model: string;
  prompt?: string;
  maxTokens?: number;
  temperature?: number;
  topK?: number;
  topP?: number;
  minP?: number;
  repeatPenalty?: number;
  seed?: number | bigint;
  jsonMode?: boolean;
  speculative?: SpeculativeMode;
  specNgram?: boolean;
  specTree?: boolean;
  dryMult?: number;
  xtcProb?: number;
  topNsigma?: number;
  draftModel?: string;
  draftK?: number;
  draftLayer?: number;
  sandbox?: boolean;
  zeroize?: boolean;
  profile?: boolean;
  receipt?: string;
  receiptKey?: string;
}

export interface GenerateResult {
  version: string;
  model: string;
  backend: string;
  kv_type?: string;
  prompt: string;
  output: string;
  tokens_generated: number;
  prompt_tokens: number;
  eval_tokens: number;
  ttft_ms: number;
  prefill_tok_s: number;
  decode_tok_s: number;
  wall_s: number;
  peak_ram_bytes: number;
  json_mode: boolean;
  zeroize: boolean;
  sandbox_layers: string[];
  lora_attached?: boolean;
  prefix_saved_bytes?: number;
  spec_drafted?: number;
  spec_accepted?: number;
  receipt_path?: string;
  profile?: OpProfile;
}

export interface StreamOptions extends GenerateOptions {
  includePrompt?: boolean;
}

export interface StreamStats {
  backend?: string;
  tokens_generated?: number;
  ttft_ms?: number;
  prefill_tok_s?: number;
  decode_tok_s?: number;
  wall_s?: number;
  peak_ram_kb?: number;
}

export interface StreamEvent {
  chunk: string;
  text: string;
  done: boolean;
  stats?: StreamStats;
}

export interface EmbedOptions extends CommonModelOptions {
  model: string;
  prompt?: string;
  sandbox?: boolean;
  zeroize?: boolean;
}

export interface EmbedResult {
  version: string;
  model: string;
  backend: string;
  prompt: string;
  prompt_tokens: number;
  dim: number;
  l2_normalized: boolean;
  wall_ms: number;
  embedding: number[];
}

export interface NanoBenchOptions extends RunOptions {
  tokens?: number;
  seed?: number | bigint;
  zeroize?: boolean;
}

export interface NanoBenchResult {
  version: string;
  engine: string;
  backend: string;
  flash_bytes: number;
  sram_bytes: number;
  dim: number;
  hidden: number;
  vocab: number;
  n_layers: number;
  n_heads: number;
  n_kv_heads: number;
  ctx_len: number;
  weight_fmt: string;
  tokens: number;
  gemv_calls: number;
  wall_ms: number;
  tok_s: number;
  cycles_total: number;
  cycles_per_tok: number;
  token_hash: string;
}

export interface BenchOptions extends RunOptions {
  suite?:
    | "all"
    | "roofline"
    | "gemm"
    | "gemv"
    | "quant"
    | "attn"
    | "tokenizer"
    | "grammar"
    | "spec"
    | "radix"
    | "kv"
    | "e2e";
  quick?: boolean;
  runs?: number;
  threads?: number;
  isa?: IsaTier;
  model?: string;
}

export interface BenchRecord {
  name: string;
  category: string;
  isa: string;
  threads: number;
  unit: string;
  cold: number;
  median: number;
  p95: number;
  ci95_low: number;
  ci95_high: number;
  higher_is_better?: boolean;
  output_hash?: string;
}

export interface BenchResult {
  schema: string;
  compat_schema?: string;
  version: string;
  runs: number;
  quick: boolean;
  host: Record<string, unknown>;
  roofline?: Record<string, number>;
  benchmarks: BenchRecord[];
}

export declare class AsmieClient {
  constructor(options?: ClientOptions);
  readonly cliPath: string;
  version(runOptions?: RunOptions): Promise<string>;
  hostFeatures(options?: HostFeaturesOptions): Promise<HostFeaturesResult>;
  info(modelPath?: string | null, options?: CommonModelOptions): Promise<InfoResult>;
  verifyModel(
    modelPath: string,
    expectedSha256?: string,
    options?: CommonModelOptions
  ): Promise<VerifyModelResult>;
  exportAsmie(
    modelPath: string,
    outPath: string,
    options?: ExportAsmieOptions
  ): Promise<ExportAsmieResult>;
  generate(options: GenerateOptions): Promise<GenerateResult>;
  stream(options: StreamOptions): AsyncGenerator<StreamEvent, void, unknown>;
  embed(options: EmbedOptions): Promise<EmbedResult>;
  evalEmbedding(options: EmbedOptions): Promise<EmbedResult>;
  nanoBench(options?: NanoBenchOptions): Promise<NanoBenchResult>;
  prefixSave(options: GenerateOptions & { prefixSave: string }): Promise<GenerateResult>;
  prefixRestore(options: GenerateOptions & { prefixLoad: string }): Promise<GenerateResult>;
  specNgram(options: GenerateOptions): Promise<GenerateResult>;
  lora(options: GenerateOptions & { lora: string }): Promise<GenerateResult>;
  bench(options?: BenchOptions): Promise<BenchResult>;
}

/** Resolve `asmie-cli` path via explicit arg, `ASMIE_CLI_PATH`, `ASMIE_CLI`, or local build dir. */
export declare function resolveCliPath(explicitPath?: string): string;
export declare function resolveWatPaths(options?: {
  wat32Path?: string;
  wat64Path?: string;
}): { wat32: string; wat64: string };

export declare function hostFeatures(options?: HostFeaturesOptions): Promise<HostFeaturesResult>;
export declare function info(modelPath?: string | null, options?: CommonModelOptions): Promise<InfoResult>;
export declare function verifyModel(
  modelPath: string,
  expectedSha256?: string,
  options?: CommonModelOptions
): Promise<VerifyModelResult>;
export declare function exportAsmie(
  modelPath: string,
  outPath: string,
  options?: ExportAsmieOptions
): Promise<ExportAsmieResult>;
export declare function generate(options: GenerateOptions): Promise<GenerateResult>;
export declare function stream(options: StreamOptions): AsyncGenerator<StreamEvent, void, unknown>;
export declare function embed(options: EmbedOptions): Promise<EmbedResult>;
export declare function evalEmbedding(options: EmbedOptions): Promise<EmbedResult>;
export declare function nanoBench(options?: NanoBenchOptions): Promise<NanoBenchResult>;
export declare function prefixSave(
  options: GenerateOptions & { prefixSave: string }
): Promise<GenerateResult>;
export declare function prefixRestore(
  options: GenerateOptions & { prefixLoad: string }
): Promise<GenerateResult>;
export declare function specNgram(options: GenerateOptions): Promise<GenerateResult>;
export declare function lora(options: GenerateOptions & { lora: string }): Promise<GenerateResult>;
export declare function bench(options?: BenchOptions): Promise<BenchResult>;
export declare function turboquantPackedBytesNBits(d: number, bits?: 2 | 3 | 4, flags?: number): number;

/* WebAssembly SIMD128 (WASM32 + Memory64) Kernel Bridge */

export declare function assembleWatToWasm(watSource: string): Uint8Array;
export declare function supportsWasmSimd128(): boolean;
export declare function supportsWasm64(): boolean;

export declare function f32ToF16(val: number): number;
export declare function f16ToF32(bits: number): number;
export declare function quantizeRowQ8_0(src: Float32Array): Uint8Array;
export declare function quantizeRowQ4_0(src: Float32Array): Uint8Array;
export declare function buildTq158Lut(src: Float32Array): Uint8Array;

export interface WasmKernelOptions {
  memory64?: boolean | "auto";
  watPath?: string;
  watSource?: string;
  wasmBytes?: Uint8Array;
  initialPages?: number;
}

export declare class WasmKernels {
  readonly instance: WebAssembly.Instance;
  readonly exports: WebAssembly.Exports;
  readonly memory: WebAssembly.Memory;
  readonly isMemory64: boolean;
  readonly wasmBytes: Uint8Array;
  readonly wasmByteLength: number;
  readonly watPath: string;

  ensureBytes(requiredBytes: number): void;
  vecDotF32(w: Float32Array, x: Float32Array): number;
  gemvF32(w: Float32Array, x: Float32Array, m: number, k: number): Float32Array;
  vecDotQ8_0(wBlocks: Uint8Array, xBlocks: Uint8Array, n: number): number;
  vecDotQ4_0(wBlocks: Uint8Array, xBlocks: Uint8Array, n: number): number;
  gemvTq158Lut(tiles: Uint8Array, lut: Uint8Array, m: number, k: number): Float32Array;
  rmsnormF32(x: Float32Array, weight: Float32Array, eps?: number): Float32Array;
  swigluF32(gate: Float32Array, up: Float32Array): Float32Array;
}

export declare function loadWasmKernels(options?: WasmKernelOptions): WasmKernels;

/* v0.4.0 Frontier & Multimodal Primitives */

export interface MelConfig {
  sampleRate: number;
  nFft: number;
  hopLength: number;
  nMels: number;
  fMin?: number;
  fMax?: number;
}

export interface MelSpectrogramResult {
  frames: number;
  nMels: number;
  data: Float32Array;
}

export interface VisionConfig {
  width: number;
  height: number;
  patchSize: number;
  embedDim: number;
  mean?: [number, number, number];
  std?: [number, number, number];
}

export interface VisionPatchResult {
  nPatches: number;
  embedDim: number;
  data: Float32Array;
}

export declare function frontierBackendName(): string;
export declare function fwhtF32(x: Float32Array, seed?: bigint | number): Float32Array;
export declare function turboquantPackedBytes(d: number): number;
export declare function turboquantPack3Bit(srcRotated: Float32Array): Uint8Array;
export declare function turboquantUnpack3Bit(srcPacked: Uint8Array, d: number): Float32Array;
export declare function turboquantDot3Bit(
  qRotated: Float32Array,
  kPacked: Uint8Array,
  d?: number
): number;

export declare function e8m0ToF32(e: number): number;
export declare function fp4E2m1ToF32(nibble: number): number;
export declare function quantizeRowMxfp4(src: Float32Array): Uint8Array;
export declare function dequantizeRowMxfp4(srcBlocks: Uint8Array, n: number): Float32Array;
export declare function vecDotMxfp4F32(wBlocks: Uint8Array, x: Float32Array, k?: number): number;
export declare function gemvMxfp4F32(
  wBlocks: Uint8Array,
  x: Float32Array,
  m: number,
  k: number
): Float32Array;

export declare function deltanetStepF32(
  state: Float32Array,
  q: Float32Array,
  k: Float32Array,
  v: Float32Array,
  gate: Float32Array | null,
  alpha: number,
  beta: number,
  dK: number,
  dV: number
): Float32Array;

export declare function audioMelFrames(nSamples: number, cfg: MelConfig): number;
export declare function audioMelSpectrogram(
  pcmF32: Float32Array,
  cfg: MelConfig
): MelSpectrogramResult;
export declare function audioMelSpectrogramPcm16(
  pcm16: Int16Array,
  cfg: MelConfig
): MelSpectrogramResult;

export declare function visionPatchEmbed(
  rgb888: Uint8Array,
  srcW: number,
  srcH: number,
  cfg: VisionConfig,
  projW: Float32Array,
  projB?: Float32Array | null
): VisionPatchResult;

export declare function linearProjectF32(
  input: Float32Array,
  weight: Float32Array,
  bias: Float32Array | null,
  nTokens: number,
  inDim: number,
  outDim: number
): Float32Array;
