/*
 * ASMIE - Assembly Inference Engine (v0.5.0)
 * bindings/cpp/asmie.hpp - Header-Only Zero-Dependency C++17/C++20 RAII Wrapper
 *
 * Usage:
 *   #include "asmie.hpp"
 *
 *   auto model = asmie::Model::load_file("model.gguf");
 *   auto ctx   = asmie::Context::create(model);
 *   std::string out = ctx.generate_text("Hello ASMIE", asmie::GenParams{}.max_new_tokens(64));
 *
 * Compile with:
 *   g++ -std=c++17 -O3 -Iinclude -Ibindings/cpp app.cpp build/native/libasmie.a -lm -lpthread
 */

#ifndef ASMIE_HPP
#define ASMIE_HPP

#include <array>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <functional>
#include <memory>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "asmie/asmie.h"

namespace asmie {

/* ============================================================================
 * 1. Error Handling, Platform Introspection, Crypto & Sandbox Helpers
 * ============================================================================ */

class Error : public std::runtime_error {
public:
    Error(asmie_status_t status, const std::string &msg)
        : std::runtime_error(msg), status_(status) {}

    asmie_status_t status() const noexcept { return status_; }

private:
    asmie_status_t status_;
};

inline void check_status(asmie_status_t st, const char *op) {
    if (st != ASMIE_OK) {
        const char *desc = asmie_status_str(st);
        std::string msg = std::string(op ? op : "asmie") + ": " +
                          (desc ? desc : "unknown error") +
                          " (" + std::to_string(static_cast<int>(st)) + ")";
        throw Error(st, msg);
    }
}

inline std::string_view version() noexcept {
    return ASMIE_VERSION_STRING;
}

inline uint64_t detect_isa() noexcept {
    return asmie_cpu_detect_isa();
}

inline bool check_isa(uint64_t requested_isa, uint64_t *missing_out = nullptr) noexcept {
    return asmie_cpu_check_isa(requested_isa, missing_out) == ASMIE_OK;
}

inline asmie_cpu_info_t cpu_info() noexcept {
    asmie_cpu_info_t info{};
    asmie_cpu_get_info(&info);
    return info;
}

inline std::string_view isa_name(uint64_t isa_bit) noexcept {
    const char *s = asmie_isa_name(isa_bit);
    return s ? std::string_view(s) : std::string_view("unknown");
}

inline std::string_view dtype_name(asmie_dtype_t dtype) noexcept {
    const char *s = asmie_dtype_name(dtype);
    return s ? std::string_view(s) : std::string_view("unknown");
}

inline std::string_view format_name(asmie_format_t fmt) noexcept {
    const char *s = asmie_format_name(fmt);
    return s ? std::string_view(s) : std::string_view("unknown");
}

inline void secure_zero(void *ptr, size_t n) noexcept {
    asmie_secure_zero(ptr, n);
}

inline bool ct_memeq(const void *a, const void *b, size_t n) noexcept {
    return asmie_ct_memeq(a, b, n);
}

inline std::array<uint8_t, 32> sha256(const void *data, size_t len) noexcept {
    std::array<uint8_t, 32> digest{};
    asmie_sha256(data, len, digest.data());
    return digest;
}

inline std::array<uint8_t, 32> sha256(std::string_view data) noexcept {
    return sha256(data.data(), data.size());
}

inline std::string sha256_to_hex(const std::array<uint8_t, 32> &digest) {
    char hex[65];
    asmie_sha256_hex(digest.data(), hex);
    return std::string(hex, 64U);
}

inline std::string sha256_hex(const void *data, size_t len) {
    return sha256_to_hex(sha256(data, len));
}

inline std::string sha256_hex(std::string_view data) {
    return sha256_to_hex(sha256(data));
}

inline std::array<uint8_t, 32> hmac_sha256(const void *key, size_t key_len,
                                           const void *data, size_t data_len) noexcept {
    std::array<uint8_t, 32> mac{};
    asmie_hmac_sha256(key, key_len, data, data_len, mac.data());
    return mac;
}

inline std::array<uint8_t, 32> hmac_sha256(std::string_view key,
                                           std::string_view data) noexcept {
    return hmac_sha256(key.data(), key.size(), data.data(), data.size());
}

inline std::array<uint8_t, 32> parse_sha256_hex(std::string_view hex) {
    if (hex.size() != 64U) {
        throw Error(ASMIE_ERR_INVALID_ARG, "SHA-256 hex digest must be exactly 64 hex characters");
    }
    auto nibble = [](char c) -> uint8_t {
        if (c >= '0' && c <= '9') { return static_cast<uint8_t>(c - '0'); }
        if (c >= 'a' && c <= 'f') { return static_cast<uint8_t>(10 + (c - 'a')); }
        if (c >= 'A' && c <= 'F') { return static_cast<uint8_t>(10 + (c - 'A')); }
        throw Error(ASMIE_ERR_INVALID_ARG, "Invalid hex character in SHA-256 digest");
    };
    std::array<uint8_t, 32> out{};
    for (size_t i = 0U; i < 32U; ++i) {
        out[i] = static_cast<uint8_t>((nibble(hex[i * 2U]) << 4U) | nibble(hex[i * 2U + 1U]));
    }
    return out;
}

class SandboxConfig {
public:
    SandboxConfig() noexcept : raw_{} {}

    SandboxConfig &flags(uint32_t f) noexcept { raw_.flags = f; return *this; }
    SandboxConfig &allow_stdout(bool on = true) noexcept {
        if (on) { raw_.flags |= ASMIE_SANDBOX_ALLOW_STDOUT; }
        else    { raw_.flags &= ~ASMIE_SANDBOX_ALLOW_STDOUT; }
        return *this;
    }
    SandboxConfig &allow_net_client(bool on = true) noexcept {
        if (on) { raw_.flags |= ASMIE_SANDBOX_ALLOW_NET_CLIENT; }
        else    { raw_.flags &= ~ASMIE_SANDBOX_ALLOW_NET_CLIENT; }
        return *this;
    }
    SandboxConfig &allow_net_server(bool on = true) noexcept {
        if (on) { raw_.flags |= ASMIE_SANDBOX_ALLOW_NET_SERVER; }
        else    { raw_.flags &= ~ASMIE_SANDBOX_ALLOW_NET_SERVER; }
        return *this;
    }
    SandboxConfig &allow_fs_read(const char *readonly_root) noexcept {
        raw_.flags |= ASMIE_SANDBOX_ALLOW_FS_READ;
        raw_.readonly_path = readonly_root;
        return *this;
    }
    SandboxConfig &strict(bool on = true) noexcept {
        if (on) { raw_.flags |= ASMIE_SANDBOX_STRICT; }
        else    { raw_.flags &= ~ASMIE_SANDBOX_STRICT; }
        return *this;
    }
    SandboxConfig &rlimit_cpu_secs(uint32_t secs) noexcept { raw_.rlimit_cpu_secs = secs; return *this; }
    SandboxConfig &rlimit_as_bytes(uint64_t bytes) noexcept { raw_.rlimit_as_bytes = bytes; return *this; }

    const asmie_sandbox_cfg_t &raw() const noexcept { return raw_; }
    asmie_sandbox_cfg_t &raw() noexcept { return raw_; }

private:
    asmie_sandbox_cfg_t raw_;
};

inline asmie_sandbox_status_t sandbox_lock(const SandboxConfig &cfg = SandboxConfig().allow_stdout()) {
    asmie_sandbox_status_t status{};
    check_status(asmie_sandbox_lock(&cfg.raw(), &status), "asmie_sandbox_lock");
    return status;
}

/* Forward declarations */
class Model;
class Lora;
class TokIndex;
class GrammarCache;

/* ============================================================================
 * 2. Zero-Malloc Constrained Decoding Grammar (JSON / ENUM FSM)
 * ============================================================================ */

class Grammar {
public:
    Grammar() noexcept : raw_{} {}

    Grammar(const Grammar &) = delete;
    Grammar &operator=(const Grammar &) = delete;

    Grammar(Grammar &&other) noexcept
        : raw_(other.raw_),
          choice_storage_(std::move(other.choice_storage_)),
          choice_ptrs_(std::move(other.choice_ptrs_)) {
        rebind_enum_ptrs();
        other.raw_ = asmie_grammar_t{};
    }

    Grammar &operator=(Grammar &&other) noexcept {
        if (this != &other) {
            raw_            = other.raw_;
            choice_storage_ = std::move(other.choice_storage_);
            choice_ptrs_    = std::move(other.choice_ptrs_);
            rebind_enum_ptrs();
            other.raw_      = asmie_grammar_t{};
        }
        return *this;
    }

    static Grammar json() {
        Grammar g;
        check_status(asmie_grammar_init_json(&g.raw_), "asmie_grammar_init_json");
        return g;
    }

    static Grammar enumeration(std::vector<std::string> choices) {
        if (choices.empty() || choices.size() > UINT32_MAX) {
            throw Error(ASMIE_ERR_INVALID_ARG, "asmie::Grammar::enumeration: invalid choice count");
        }
        Grammar g;
        g.choice_storage_ = std::move(choices);
        g.choice_ptrs_.reserve(g.choice_storage_.size());
        for (const auto &s : g.choice_storage_) {
            g.choice_ptrs_.push_back(s.c_str());
        }
        check_status(asmie_grammar_init_enum(&g.raw_,
                                             g.choice_ptrs_.data(),
                                             static_cast<uint32_t>(g.choice_ptrs_.size())),
                     "asmie_grammar_init_enum");
        return g;
    }

    void reset() noexcept { asmie_grammar_reset(&raw_); }
    bool complete() const noexcept { return raw_.complete != 0U; }
    bool failed() const noexcept { return raw_.failed != 0U; }

    asmie_grammar_t &raw() noexcept { return raw_; }
    const asmie_grammar_t &raw() const noexcept { return raw_; }

private:
    void rebind_enum_ptrs() noexcept {
        if (raw_.mode == ASMIE_GRAMMAR_ENUM && !choice_ptrs_.empty()) {
            raw_.enum_choices = choice_ptrs_.data();
        }
    }

    asmie_grammar_t          raw_;
    std::vector<std::string> choice_storage_;
    std::vector<const char*> choice_ptrs_;
};

/* ============================================================================
 * 3. Fluent Parameter Builders Over Frozen C Structs
 * ============================================================================ */

class LoadOptions {
public:
    LoadOptions() noexcept : raw_(asmie_load_default_options()) {}

    LoadOptions &format(asmie_format_t fmt) noexcept { raw_.format = fmt; return *this; }
    LoadOptions &use_mmap(bool enabled) noexcept { raw_.use_mmap = enabled ? 1U : 0U; return *this; }
    LoadOptions &stream_layers(bool enabled) noexcept { raw_.stream_layers = enabled ? 1U : 0U; return *this; }
    LoadOptions &verify_crc(bool enabled) noexcept { raw_.verify_crc = enabled ? 1U : 0U; return *this; }
    LoadOptions &verify_sha256(bool enabled) noexcept { raw_.verify_sha256 = enabled ? 1U : 0U; return *this; }
    LoadOptions &expected_sha256(const std::array<uint8_t, 32> &digest) noexcept {
        raw_.verify_sha256 = 1U;
        for (size_t i = 0U; i < 32U; ++i) {
            raw_.expected_sha256[i] = digest[i];
        }
        return *this;
    }
    LoadOptions &expected_sha256_hex(std::string_view hex) {
        return expected_sha256(parse_sha256_hex(hex));
    }
    LoadOptions &config_json(const char *path) noexcept { raw_.config_json_path = path; return *this; }
    LoadOptions &tokenizer(const char *path) noexcept { raw_.tokenizer_path = path; return *this; }

    const asmie_load_options_t &raw() const noexcept { return raw_; }
    asmie_load_options_t &raw() noexcept { return raw_; }

private:
    asmie_load_options_t raw_;
};

class ContextParams {
public:
    ContextParams() noexcept : raw_(asmie_ctx_default_params()) {}

    ContextParams &max_seq_len(uint32_t v) noexcept { raw_.max_seq_len = v; return *this; }
    ContextParams &max_batch_tokens(uint32_t v) noexcept { raw_.max_batch_tokens = v; return *this; }
    ContextParams &n_threads(uint32_t v) noexcept { raw_.n_threads = v; return *this; }
    ContextParams &kv_sink_len(uint32_t v) noexcept { raw_.kv_sink_len = v; return *this; }
    ContextParams &kv_dtype(asmie_dtype_t v) noexcept { raw_.kv_dtype = v; return *this; }
    ContextParams &isa_force_mask(uint64_t mask) noexcept { raw_.isa_force_mask = mask; return *this; }
    ContextParams &enable_fused_ops(bool enabled) noexcept { raw_.enable_fused_ops = enabled ? 1U : 0U; return *this; }
    ContextParams &stream_buf_bytes(uint32_t bytes) noexcept { raw_.stream_buf_bytes = bytes; return *this; }
    ContextParams &flags(uint32_t f) noexcept { raw_.flags = f; return *this; }
    ContextParams &zeroize_on_free(bool enabled = true) noexcept {
        if (enabled) { raw_.flags |= ASMIE_CTX_FLAG_ZEROIZE_ON_FREE; }
        else         { raw_.flags &= ~ASMIE_CTX_FLAG_ZEROIZE_ON_FREE; }
        return *this;
    }
    ContextParams &profile(bool enabled = true) noexcept {
        if (enabled) { raw_.flags |= ASMIE_CTX_FLAG_PROFILE; }
        else         { raw_.flags &= ~ASMIE_CTX_FLAG_PROFILE; }
        return *this;
    }
    ContextParams &turboquant_kv(bool enabled = true) noexcept {
        if (enabled) { raw_.flags |= ASMIE_CTX_FLAG_TURBOQUANT_KV; }
        else         { raw_.flags &= ~ASMIE_CTX_FLAG_TURBOQUANT_KV; }
        return *this;
    }
    ContextParams &adaptive_turboquant(bool enabled = true) noexcept {
        if (enabled) { raw_.flags |= ASMIE_CTX_FLAG_ADAPTIVE_TURBOQUANT; }
        else         { raw_.flags &= ~ASMIE_CTX_FLAG_ADAPTIVE_TURBOQUANT; }
        return *this;
    }
    ContextParams &repack_weights(bool enabled = true) noexcept {
        if (enabled) { raw_.flags |= ASMIE_CTX_FLAG_REPACK_WEIGHTS; }
        else         { raw_.flags &= ~ASMIE_CTX_FLAG_REPACK_WEIGHTS; }
        return *this;
    }
    ContextParams &fast_tokenizer(bool enabled = true) noexcept {
        if (enabled) { raw_.flags |= ASMIE_CTX_FLAG_FAST_TOKENIZER; }
        else         { raw_.flags &= ~ASMIE_CTX_FLAG_FAST_TOKENIZER; }
        return *this;
    }
    ContextParams &flash_attn_v2(bool enabled = true) noexcept {
        if (enabled) { raw_.flags |= ASMIE_CTX_FLAG_FLASH_ATTN_V2; }
        else         { raw_.flags &= ~ASMIE_CTX_FLAG_FLASH_ATTN_V2; }
        return *this;
    }
    ContextParams &speculative_mode(asmie_spec_mode_t mode, uint32_t draft_k = 4U) noexcept {
        raw_.spec.mode    = mode;
        raw_.spec.draft_k = draft_k;
        return *this;
    }
    ContextParams &speculative_layerskip(uint32_t exit_layer, uint32_t draft_k = 4U) noexcept {
        raw_.spec.mode             = ASMIE_SPEC_LAYERSKIP;
        raw_.spec.draft_exit_layer = exit_layer;
        raw_.spec.draft_k          = draft_k;
        return *this;
    }
    inline ContextParams &speculative_draft_model(Model &draft, uint32_t draft_k = 4U) noexcept;

    const asmie_ctx_params_t &raw() const noexcept { return raw_; }
    asmie_ctx_params_t &raw() noexcept { return raw_; }

private:
    asmie_ctx_params_t raw_;
};

class GenParams {
public:
    GenParams() noexcept : raw_(asmie_gen_default_params()) {}

    GenParams &max_new_tokens(uint32_t n) noexcept { raw_.max_new_tokens = n; return *this; }
    GenParams &stop_token_id(int32_t id) noexcept { raw_.stop_token_id = id; return *this; }
    GenParams &temperature(float t) noexcept { raw_.sampler.temperature = t; return *this; }
    GenParams &top_k(uint32_t k) noexcept { raw_.sampler.top_k = k; return *this; }
    GenParams &top_p(float p) noexcept { raw_.sampler.top_p = p; return *this; }
    GenParams &min_p(float p) noexcept { raw_.sampler.min_p = p; return *this; }
    GenParams &repeat_penalty(float r, uint32_t last_n = 64U) noexcept {
        raw_.sampler.repeat_penalty = r;
        raw_.sampler.repeat_last_n  = last_n;
        return *this;
    }
    GenParams &freq_penalty(float p) noexcept { raw_.sampler.freq_penalty = p; return *this; }
    GenParams &presence_penalty(float p) noexcept { raw_.sampler.presence_penalty = p; return *this; }
    GenParams &seed(uint64_t s) noexcept { raw_.sampler.seed = s; return *this; }
    GenParams &logit_proc(asmie_logit_proc_cb cb, void *ctx = nullptr) noexcept {
        raw_.sampler.logit_proc     = cb;
        raw_.sampler.logit_proc_ctx = ctx;
        return *this;
    }
    inline GenParams &grammar(Grammar &g, const Model &model);

    const asmie_gen_params_t &raw() const noexcept { return raw_; }
    asmie_gen_params_t &raw() noexcept { return raw_; }

private:
    asmie_gen_params_t raw_;
};

/* ============================================================================
 * 4. RAII Model Handle (Move-Only)
 * ============================================================================ */

class Model {
public:
    Model() = default;
    ~Model() { reset(); }

    Model(const Model &) = delete;
    Model &operator=(const Model &) = delete;

    Model(Model &&other) noexcept : model_(std::move(other.model_)), loaded_(other.loaded_) {
        other.loaded_ = false;
    }

    Model &operator=(Model &&other) noexcept {
        if (this != &other) {
            reset();
            model_        = std::move(other.model_);
            loaded_       = other.loaded_;
            other.loaded_ = false;
        }
        return *this;
    }

#if !ASMIE_FREESTANDING
    static Model load_file(const std::string &path,
                           const LoadOptions &opts = LoadOptions()) {
        Model m;
        m.model_ = std::make_unique<asmie_model_t>();
        check_status(asmie_model_load_file(m.model_.get(), path.c_str(), &opts.raw()),
                     "asmie_model_load_file");
        m.loaded_ = true;
        return m;
    }
#endif

    /*
     * Zero-copy in-memory / XIP load. Caller must keep `data` alive for the
     * lifetime of the returned `Model` and any `Context` referencing it.
     */
    static Model load_memory(const void *data, size_t size,
                             const LoadOptions &opts = LoadOptions(),
                             uint32_t io_flags = ASMIE_IO_FLAG_READONLY | ASMIE_IO_FLAG_XIP) {
        asmie_io_t io{};
        check_status(asmie_io_from_memory(&io, data, size, io_flags), "asmie_io_from_memory");
        Model m;
        m.model_ = std::make_unique<asmie_model_t>();
        check_status(asmie_model_load_io(m.model_.get(), &io, &opts.raw()),
                     "asmie_model_load_io");
        m.loaded_ = true;
        return m;
    }

    void reset() noexcept {
        if (loaded_ && model_) {
            asmie_model_free(model_.get());
        }
        model_.reset();
        loaded_ = false;
    }

    explicit operator bool() const noexcept { return loaded_ && static_cast<bool>(model_); }

    const asmie_model_t *raw() const noexcept { return model_.get(); }
    asmie_model_t *raw() noexcept { return model_.get(); }

    const asmie_model_config_t &config() const {
        ensure_loaded();
        return model_->cfg;
    }

    const asmie_tokenizer_t &tokenizer() const {
        ensure_loaded();
        return model_->tokenizer;
    }

    std::string_view format() const {
        ensure_loaded();
        return format_name(static_cast<asmie_format_t>(model_->format_id));
    }

    std::array<uint8_t, 32> sha256() const {
        ensure_loaded();
        std::array<uint8_t, 32> digest{};
        check_status(asmie_io_sha256(&model_->io, 0U, model_->io.size, digest.data()),
                     "asmie_io_sha256");
        return digest;
    }

    std::string sha256_hex() const {
        return sha256_to_hex(sha256());
    }

    asmie_memory_budget_t estimate_memory(const ContextParams &params = ContextParams()) const {
        ensure_loaded();
        asmie_memory_budget_t budget{};
        check_status(asmie_ctx_estimate_memory(model_.get(), &params.raw(), &budget),
                     "asmie_ctx_estimate_memory");
        return budget;
    }

    std::vector<int32_t> tokenize(std::string_view text, bool add_bos = true) const {
        ensure_loaded();
        size_t cap = text.size() + 16U;
        if (cap < 64U) {
            cap = 64U;
        }
        const char *ptr = text.empty() ? "" : text.data();
        for (int attempt = 0; attempt < 4; ++attempt) {
            std::vector<int32_t> ids(cap);
            size_t count = 0U;
            asmie_status_t st = asmie_tokenize(&model_->tokenizer,
                                               ptr, text.size(),
                                               ids.data(), ids.size(),
                                               &count, add_bos);
            if (st == ASMIE_OK) {
                ids.resize(count);
                return ids;
            }
            if (st != ASMIE_ERR_BOUNDS && st != ASMIE_ERR_OOM) {
                check_status(st, "asmie_tokenize");
            }
            cap = (count > cap) ? (count + 16U) : (cap * 2U + 32U);
        }
        throw Error(ASMIE_ERR_BOUNDS, "asmie_tokenize: output buffer exceeded limit");
    }

    std::string detokenize(int32_t token_id) const {
        ensure_loaded();
        char buf[256];
        size_t len = 0U;
        asmie_status_t st = asmie_detokenize(&model_->tokenizer, token_id,
                                             buf, sizeof(buf), &len);
        if (st == ASMIE_OK) {
            return std::string(buf, len);
        }
        if (st == ASMIE_ERR_BOUNDS && len > sizeof(buf)) {
            std::string out(len + 1U, '\0');
            check_status(asmie_detokenize(&model_->tokenizer, token_id,
                                          out.data(), out.size(), &len),
                         "asmie_detokenize");
            out.resize(len);
            return out;
        }
        check_status(st, "asmie_detokenize");
        return {};
    }

#if !ASMIE_FREESTANDING
    void export_asmie(const std::string &out_path,
                      uint32_t tensor_align = 64U,
                      uint32_t flags = ASMIE_FILE_FLAG_XIP_READY |
                                       ASMIE_FILE_FLAG_HAS_VOCAB |
                                       ASMIE_FILE_FLAG_HAS_CRC32) const {
        ensure_loaded();
        check_status(asmie_native_export_file(model_.get(), out_path.c_str(),
                                              tensor_align, flags),
                     "asmie_native_export_file");
    }
#endif

private:
    void ensure_loaded() const {
        if (!loaded_ || !model_) {
            throw Error(ASMIE_ERR_STATE, "asmie::Model is not loaded");
        }
    }

    std::unique_ptr<asmie_model_t> model_;
    bool loaded_ = false;
};

inline ContextParams &ContextParams::speculative_draft_model(Model &draft, uint32_t draft_k) noexcept {
    raw_.spec.mode        = ASMIE_SPEC_DRAFT_MODEL;
    raw_.spec.draft_k     = draft_k;
    raw_.spec.draft_model = draft.raw();
    return *this;
}

inline GenParams &GenParams::grammar(Grammar &g, const Model &model) {
    raw_.sampler.grammar     = &g.raw();
    raw_.sampler.grammar_tok = &model.tokenizer();
    return *this;
}

/* ============================================================================
 * 5. RAII Execution Context (Move-Only)
 * ============================================================================ */

class Context {
public:
    using TokenCallback = std::function<bool(int32_t token_id, std::string_view piece)>;

    Context() noexcept = default;
    ~Context() { reset(); }

    Context(const Context &) = delete;
    Context &operator=(const Context &) = delete;

    Context(Context &&other) noexcept : ctx_(other.ctx_) { other.ctx_ = nullptr; }

    Context &operator=(Context &&other) noexcept {
        if (this != &other) {
            reset();
            ctx_       = other.ctx_;
            other.ctx_ = nullptr;
        }
        return *this;
    }

#if !ASMIE_FREESTANDING
    static Context create(const Model &model,
                          const ContextParams &params = ContextParams()) {
        if (!model) {
            throw Error(ASMIE_ERR_INVALID_ARG, "asmie::Context::create: model not loaded");
        }
        asmie_ctx_t *raw_ctx = nullptr;
        check_status(asmie_ctx_create(&raw_ctx, model.raw(), &params.raw()),
                     "asmie_ctx_create");
        Context c;
        c.ctx_ = raw_ctx;
        return c;
    }
#endif

    void reset() noexcept {
#if !ASMIE_FREESTANDING
        if (ctx_) {
            asmie_ctx_destroy(ctx_);
            ctx_ = nullptr;
        }
#else
        if (ctx_) {
            asmie_ctx_deinit(ctx_);
            ctx_ = nullptr;
        }
#endif
    }

    explicit operator bool() const noexcept { return ctx_ != nullptr; }

    const asmie_ctx_t *raw() const noexcept { return ctx_; }
    asmie_ctx_t *raw() noexcept { return ctx_; }

    void reset_kv() {
        ensure_valid();
        asmie_ctx_reset_kv(ctx_);
    }

    void zeroize() {
        ensure_valid();
        asmie_ctx_zeroize(ctx_);
    }

    asmie_op_profile_t op_profile() const {
        ensure_valid();
        asmie_op_profile_t prof{};
        check_status(asmie_ctx_get_profile(ctx_, &prof), "asmie_ctx_get_profile");
        return prof;
    }

    void reset_profile() {
        ensure_valid();
        asmie_ctx_reset_profile(ctx_);
    }

#if !ASMIE_ARCH_ARM_CORTEX_M
    std::vector<float> get_embedding() const {
        ensure_valid();
        const uint32_t dim = ctx_->model ? ctx_->model->cfg.hidden_size : 0U;
        if (dim == 0U) {
            throw Error(ASMIE_ERR_STATE, "asmie::Context::get_embedding: invalid model hidden_size");
        }
        std::vector<float> out(dim);
        uint32_t written = 0U;
        check_status(asmie_ctx_get_embedding(ctx_, out.data(), dim, &written),
                     "asmie_ctx_get_embedding");
        out.resize(written);
        return out;
    }
#endif

    std::string_view backend_name() const {
        ensure_valid();
        return ctx_->kops.backend_name ? std::string_view(ctx_->kops.backend_name)
                                       : std::string_view("unknown");
    }

    uint64_t active_isa() const {
        ensure_valid();
        return ctx_->kops.active_isa;
    }

    asmie_perf_stats_t perf() const {
        ensure_valid();
        return ctx_->perf;
    }

    float *eval_token(int32_t token_id, uint32_t pos) {
        ensure_valid();
        float *logits = nullptr;
        check_status(asmie_eval_token(ctx_, token_id, pos, &logits), "asmie_eval_token");
        return logits;
    }

    float *eval_batch(const std::vector<int32_t> &tokens, uint32_t pos0) {
        ensure_valid();
        if (tokens.empty() || tokens.size() > UINT32_MAX) {
            throw Error(ASMIE_ERR_INVALID_ARG, "asmie::Context::eval_batch: invalid token count");
        }
        float *logits = nullptr;
        check_status(asmie_eval_batch(ctx_, tokens.data(),
                                      static_cast<uint32_t>(tokens.size()),
                                      pos0, &logits),
                     "asmie_eval_batch");
        return logits;
    }

    std::vector<int32_t> generate_tokens(const std::vector<int32_t> &prompt_tokens,
                                         const GenParams &params = GenParams(),
                                         TokenCallback on_token = {}) {
        ensure_valid();
        if (prompt_tokens.size() > UINT32_MAX) {
            throw Error(ASMIE_ERR_INVALID_ARG, "asmie::Context::generate_tokens: prompt too long");
        }
        asmie_gen_params_t gp = params.raw();
        if (gp.max_new_tokens == 0U) {
            return {};
        }
        CallbackBridge bridge{on_token ? &on_token : nullptr, nullptr, nullptr};
        if (on_token) {
            gp.on_token = &Context::trampoline;
            gp.user_ctx = &bridge;
        }
        std::vector<int32_t> out(gp.max_new_tokens);
        uint32_t n_gen = 0U;
        const int32_t dummy_tok = 0;
        const int32_t *prompt_ptr = prompt_tokens.empty() ? &dummy_tok : prompt_tokens.data();
        asmie_status_t st = asmie_generate_tokens(ctx_,
                                                  prompt_ptr,
                                                  static_cast<uint32_t>(prompt_tokens.size()),
                                                  &gp,
                                                  out.data(),
                                                  &n_gen);
        if (bridge.exc) {
            std::rethrow_exception(bridge.exc);
        }
        check_status(st, "asmie_generate_tokens");
        out.resize(n_gen);
        return out;
    }

    std::string generate_text(std::string_view prompt,
                              const GenParams &params = GenParams(),
                              TokenCallback on_token = {}) {
        ensure_valid();
        asmie_gen_params_t gp = params.raw();
        if (gp.max_new_tokens == 0U) {
            return {};
        }
        std::string collected;
        CallbackBridge bridge{on_token ? &on_token : nullptr, &collected, nullptr};
        gp.on_token = &Context::trampoline;
        gp.user_ctx = &bridge;
        const char *prompt_ptr = prompt.empty() ? "" : prompt.data();
        asmie_status_t st = asmie_generate_text(ctx_, prompt_ptr, prompt.size(), &gp);
        if (bridge.exc) {
            std::rethrow_exception(bridge.exc);
        }
        check_status(st, "asmie_generate_text");
        return collected;
    }

    inline void attach_lora(const Lora &lora);

    void detach_lora() {
        ensure_valid();
        asmie_ctx_detach_lora(ctx_);
    }

    size_t prefix_size() const {
        ensure_valid();
        return asmie_ctx_prefix_size(ctx_);
    }

    std::vector<uint8_t> prefix_save() const {
        ensure_valid();
        const size_t cap = asmie_ctx_prefix_size(ctx_);
        if (cap == 0U) {
            throw Error(ASMIE_ERR_STATE, "asmie_ctx_prefix_size returned 0");
        }
        std::vector<uint8_t> buf(cap);
        size_t written = 0U;
        check_status(asmie_ctx_prefix_save(ctx_, buf.data(), buf.size(), &written),
                     "asmie_ctx_prefix_save");
        buf.resize(written);
        return buf;
    }

    void prefix_restore(const std::vector<uint8_t> &blob) {
        ensure_valid();
        check_status(asmie_ctx_prefix_restore(ctx_, blob.data(), blob.size()),
                     "asmie_ctx_prefix_restore");
    }

    std::vector<float> eval_embedding(const std::vector<float> &emb_vec, uint32_t pos) {
        ensure_valid();
        if (emb_vec.empty() || emb_vec.size() > UINT32_MAX) {
            throw Error(ASMIE_ERR_INVALID_ARG, "asmie::Context::eval_embedding: invalid dim");
        }
        const uint32_t vocab = ctx_->model ? ctx_->model->cfg.vocab_size : 0U;
        std::vector<float> logits(vocab);
        check_status(asmie_eval_embedding(ctx_,
                                          emb_vec.data(),
                                          static_cast<uint32_t>(emb_vec.size()),
                                          pos,
                                          logits.data()),
                     "asmie_eval_embedding");
        return logits;
    }

    asmie_spec_stats_t generate_speculative_ngram(
        const std::vector<int32_t> &prompt_tokens,
        uint32_t max_new_tokens,
        uint32_t ngram_len = 3U,
        uint32_t draft_k = 4U,
        const GenParams &params = GenParams(),
        TokenCallback on_token = {}) {
        ensure_valid();
        asmie_spec_stats_t stats{};
        CallbackBridge bridge{on_token ? &on_token : nullptr, nullptr, nullptr};
        const asmie_token_cb cb = on_token ? &Context::trampoline : nullptr;
        void *cb_ctx = on_token ? static_cast<void *>(&bridge) : nullptr;
        const int32_t dummy_tok = 0;
        const int32_t *prompt_ptr = prompt_tokens.empty() ? &dummy_tok : prompt_tokens.data();
        const asmie_status_t st = asmie_generate_speculative_ngram(
            ctx_,
            prompt_ptr,
            prompt_tokens.size(),
            max_new_tokens,
            ngram_len,
            draft_k,
            &params.raw().sampler,
            cb,
            cb_ctx,
            &stats);
        if (bridge.exc) {
            std::rethrow_exception(bridge.exc);
        }
        check_status(st, "asmie_generate_speculative_ngram");
        return stats;
    }

    inline void set_tok_index(const TokIndex *idx);
    inline void set_grammar_cache(const GrammarCache *cache);

    void set_adaptive_kv(const asmie_adaptive_kv_cfg_t *cfg) {
        ensure_valid();
        check_status(asmie_ctx_set_adaptive_kv(ctx_, cfg), "asmie_ctx_set_adaptive_kv");
    }

    void set_sampler_ext(const asmie_sampler_ext_t *ext) {
        ensure_valid();
        check_status(asmie_ctx_set_sampler_ext(ctx_, ext), "asmie_ctx_set_sampler_ext");
    }

    asmie_spec_stats_t generate_speculative_tree(
        const std::vector<int32_t> &prompt_tokens,
        uint32_t max_new_tokens,
        const asmie_spec_tree_cfg_t *tcfg = nullptr,
        const GenParams &params = GenParams(),
        TokenCallback on_token = {}) {
        ensure_valid();
        asmie_spec_stats_t stats{};
        CallbackBridge bridge{on_token ? &on_token : nullptr, nullptr, nullptr};
        const asmie_token_cb cb = on_token ? &Context::trampoline : nullptr;
        void *cb_ctx = on_token ? static_cast<void *>(&bridge) : nullptr;
        const int32_t dummy_tok = 0;
        const int32_t *prompt_ptr = prompt_tokens.empty() ? &dummy_tok : prompt_tokens.data();
        const asmie_status_t st = asmie_generate_speculative_tree(
            ctx_,
            prompt_ptr,
            prompt_tokens.size(),
            max_new_tokens,
            tcfg,
            &params.raw().sampler,
            cb,
            cb_ctx,
            &stats);
        if (bridge.exc) {
            std::rethrow_exception(bridge.exc);
        }
        check_status(st, "asmie_generate_speculative_tree");
        return stats;
    }

private:
    struct CallbackBridge {
        TokenCallback     *user_cb;
        std::string       *collector;
        std::exception_ptr exc;
    };

    /* Never unwind C++ exceptions through extern "C" stack frames! */
    static int trampoline(int32_t token_id, const char *piece,
                          size_t piece_len, void *user_ctx) noexcept {
        auto *b = static_cast<CallbackBridge *>(user_ctx);
        if (!b) {
            return 0;
        }
        try {
            std::string_view sv(piece ? piece : "", piece ? piece_len : 0U);
            if (b->collector) {
                b->collector->append(sv.data(), sv.size());
            }
            if (b->user_cb && *b->user_cb) {
                return (*b->user_cb)(token_id, sv) ? 0 : 1;
            }
            return 0;
        } catch (...) {
            b->exc = std::current_exception();
            return 1; /* Halt C generation cleanly and rethrow in C++ caller */
        }
    }

    void ensure_valid() const {
        if (!ctx_) {
            throw Error(ASMIE_ERR_STATE, "asmie::Context is not initialized");
        }
    }

    asmie_ctx_t *ctx_ = nullptr;
};

/* ============================================================================
 * 6. ASMIE-NANO Pure Fixed-Point Zero-Float RAII Wrappers (v0.3.0)
 * ============================================================================ */

inline std::string_view nano_backend_name() noexcept {
    const char *s = asmie_nano_backend_name();
    return s ? std::string_view(s) : std::string_view("unknown");
}

inline uint32_t nano_sram_required(const asmie_nano_hdr_t &hdr) noexcept {
    return asmie_nano_sram_required(&hdr);
}

inline std::vector<uint8_t> nano_build_demo_blob(const asmie_nano_hdr_t *cfg = nullptr,
                                                 uint32_t seed = UINT32_C(0x41534D4E)) {
    const uint32_t need = asmie_nano_build_demo_blob(nullptr, 0U, cfg, seed);
    if (need == 0U) {
        throw Error(ASMIE_ERR_INVALID_ARG, "asmie_nano_build_demo_blob: invalid configuration");
    }
    std::vector<uint8_t> blob(need);
    const uint32_t written = asmie_nano_build_demo_blob(blob.data(), need, cfg, seed);
    if (written != need) {
        throw Error(ASMIE_ERR_INTERNAL, "asmie_nano_build_demo_blob: short write");
    }
    return blob;
}

inline uint16_t nano_argmax(const std::vector<int32_t> &logits) {
    if (logits.empty() || logits.size() > UINT16_MAX) {
        throw Error(ASMIE_ERR_INVALID_ARG, "asmie::nano_argmax: invalid vocab size");
    }
    return asmie_nano_argmax(logits.data(), static_cast<uint16_t>(logits.size()));
}

inline uint16_t nano_sample(const std::vector<int32_t> &logits,
                            uint16_t top_k,
                            uint32_t &rng_state) {
    if (logits.empty() || logits.size() > UINT16_MAX) {
        throw Error(ASMIE_ERR_INVALID_ARG, "asmie::nano_sample: invalid vocab size");
    }
    return asmie_nano_sample(logits.data(),
                             static_cast<uint16_t>(logits.size()),
                             top_k,
                             &rng_state);
}

class NanoModel {
public:
    NanoModel() = default;
    ~NanoModel() = default;

    NanoModel(const NanoModel &) = delete;
    NanoModel &operator=(const NanoModel &) = delete;

    NanoModel(NanoModel &&other) noexcept
        : owned_blob_(std::move(other.owned_blob_)),
          model_(std::move(other.model_)),
          loaded_(other.loaded_) {
        if (loaded_ && model_ && !owned_blob_.empty()) {
            model_->blob = owned_blob_.data();
        }
        other.loaded_ = false;
    }

    NanoModel &operator=(NanoModel &&other) noexcept {
        if (this != &other) {
            owned_blob_   = std::move(other.owned_blob_);
            model_        = std::move(other.model_);
            loaded_       = other.loaded_;
            if (loaded_ && model_ && !owned_blob_.empty()) {
                model_->blob = owned_blob_.data();
            }
            other.loaded_ = false;
        }
        return *this;
    }

    static NanoModel from_bytes(std::vector<uint8_t> blob) {
        if (blob.empty() || blob.size() > UINT32_MAX) {
            throw Error(ASMIE_ERR_INVALID_ARG, "asmie::NanoModel::from_bytes: invalid blob size");
        }
        NanoModel m;
        m.owned_blob_ = std::move(blob);
        m.model_      = std::make_unique<asmie_nano_model_t>();
        const int st  = asmie_nano_model_init(m.model_.get(),
                                              m.owned_blob_.data(),
                                              static_cast<uint32_t>(m.owned_blob_.size()));
        check_status(static_cast<asmie_status_t>(st), "asmie_nano_model_init");
        m.loaded_ = true;
        return m;
    }

    /* Non-owning XIP Flash / ROM view. Caller must keep `blob` alive. */
    static NanoModel from_view(const uint8_t *blob, uint32_t blob_bytes) {
        NanoModel m;
        m.model_     = std::make_unique<asmie_nano_model_t>();
        const int st = asmie_nano_model_init(m.model_.get(), blob, blob_bytes);
        check_status(static_cast<asmie_status_t>(st), "asmie_nano_model_init");
        m.loaded_ = true;
        return m;
    }

    static NanoModel demo(const asmie_nano_hdr_t *cfg = nullptr,
                          uint32_t seed = UINT32_C(0x41534D4E)) {
        return from_bytes(nano_build_demo_blob(cfg, seed));
    }

    explicit operator bool() const noexcept { return loaded_ && static_cast<bool>(model_); }
    const asmie_nano_model_t &raw() const {
        ensure_loaded();
        return *model_;
    }
    const asmie_nano_hdr_t &header() const {
        ensure_loaded();
        return model_->hdr;
    }
    uint32_t blob_bytes() const {
        ensure_loaded();
        return model_->blob_bytes;
    }
    uint32_t sram_required() const {
        ensure_loaded();
        return asmie_nano_sram_required(&model_->hdr);
    }

private:
    void ensure_loaded() const {
        if (!loaded_ || !model_) {
            throw Error(ASMIE_ERR_STATE, "asmie::NanoModel is not loaded");
        }
    }

    std::vector<uint8_t>                owned_blob_;
    std::unique_ptr<asmie_nano_model_t> model_;
    bool                                loaded_ = false;
};

class NanoContext {
public:
    NanoContext() = default;
    ~NanoContext() { clear(); }

    NanoContext(const NanoContext &) = delete;
    NanoContext &operator=(const NanoContext &) = delete;

    NanoContext(NanoContext &&other) noexcept
        : sram_(std::move(other.sram_)),
          ctx_(other.ctx_),
          valid_(other.valid_) {
        other.valid_ = false;
        other.ctx_   = asmie_nano_ctx_t{};
    }

    NanoContext &operator=(NanoContext &&other) noexcept {
        if (this != &other) {
            clear();
            sram_        = std::move(other.sram_);
            ctx_         = other.ctx_;
            valid_       = other.valid_;
            other.valid_ = false;
            other.ctx_   = asmie_nano_ctx_t{};
        }
        return *this;
    }

    static NanoContext create(const NanoModel &model, uint32_t sram_bytes = 0U) {
        if (!model) {
            throw Error(ASMIE_ERR_INVALID_ARG, "asmie::NanoContext::create: model not loaded");
        }
        const uint32_t cap = (sram_bytes == 0U) ? model.sram_required() : sram_bytes;
        if (cap == 0U) {
            throw Error(ASMIE_ERR_INVALID_ARG, "asmie::NanoContext::create: invalid sram size");
        }
        NanoContext c;
        c.sram_.resize(cap, 0U);
        const int st = asmie_nano_ctx_init(&c.ctx_, &model.raw(), c.sram_.data(), cap);
        check_status(static_cast<asmie_status_t>(st), "asmie_nano_ctx_init");
        c.valid_ = true;
        return c;
    }

    void clear() noexcept {
        if (valid_) {
            asmie_nano_ctx_zeroize(&ctx_);
            valid_ = false;
        }
        sram_.clear();
        ctx_ = asmie_nano_ctx_t{};
    }

    explicit operator bool() const noexcept { return valid_; }

    void reset() {
        ensure_valid();
        asmie_nano_ctx_reset(&ctx_);
    }

    void zeroize() {
        ensure_valid();
        asmie_nano_ctx_zeroize(&ctx_);
    }

    std::vector<int32_t> forward(uint16_t token_id) {
        ensure_valid();
        const uint16_t vocab = ctx_.model ? ctx_.model->hdr.vocab : 0U;
        if (vocab == 0U) {
            throw Error(ASMIE_ERR_STATE, "asmie::NanoContext::forward: invalid vocab");
        }
        std::vector<int32_t> logits(vocab);
        const int st = asmie_nano_forward(&ctx_, token_id, logits.data());
        check_status(static_cast<asmie_status_t>(st), "asmie_nano_forward");
        return logits;
    }

    uint16_t cur_pos() const { ensure_valid(); return ctx_.cur_pos; }
    uint32_t tokens_done() const { ensure_valid(); return ctx_.tokens_done; }
    uint32_t gemv_calls() const { ensure_valid(); return ctx_.gemv_calls; }
    uint32_t sram_bytes() const { ensure_valid(); return ctx_.sram_bytes; }
    const asmie_nano_ctx_t &raw() const { ensure_valid(); return ctx_; }

private:
    void ensure_valid() const {
        if (!valid_) {
            throw Error(ASMIE_ERR_STATE, "asmie::NanoContext is not initialized");
        }
    }

    std::vector<uint8_t> sram_;
    asmie_nano_ctx_t     ctx_{};
    bool                 valid_ = false;
};

/* ============================================================================
 * 7. ASMIE v0.4.0 Frontier & Multimodal Edge Wrappers
 * ============================================================================ */

inline std::string_view frontier_backend_name() noexcept {
    const char *s = asmie_frontier_backend_name();
    return s ? std::string_view(s) : std::string_view("unknown");
}

inline void fwht_inplace(std::vector<float> &x, uint64_t seed = 0U) {
    if (x.empty() || x.size() > UINT32_MAX) {
        throw Error(ASMIE_ERR_INVALID_ARG, "asmie::fwht_inplace: invalid length");
    }
    check_status(asmie_fwht_f32(x.data(), static_cast<uint32_t>(x.size()), seed),
                 "asmie_fwht_f32");
}

inline uint32_t turboquant_packed_bytes(uint32_t d) noexcept {
    return asmie_turboquant_packed_bytes(d);
}

inline std::vector<uint8_t> turboquant_pack_3bit(const std::vector<float> &src_rotated) {
    if (src_rotated.empty() || src_rotated.size() > UINT32_MAX) {
        throw Error(ASMIE_ERR_INVALID_ARG, "asmie::turboquant_pack_3bit: invalid dim");
    }
    const uint32_t d = static_cast<uint32_t>(src_rotated.size());
    std::vector<uint8_t> dst(asmie_turboquant_packed_bytes(d));
    check_status(asmie_turboquant_pack_3bit(dst.data(), src_rotated.data(), d),
                 "asmie_turboquant_pack_3bit");
    return dst;
}

inline float turboquant_dot_3bit(const std::vector<float> &q_rotated,
                                 const std::vector<uint8_t> &k_packed) {
    if (q_rotated.empty() || q_rotated.size() > UINT32_MAX) {
        throw Error(ASMIE_ERR_INVALID_ARG, "asmie::turboquant_dot_3bit: invalid dim");
    }
    return asmie_turboquant_dot_3bit(q_rotated.data(),
                                     k_packed.data(),
                                     static_cast<uint32_t>(q_rotated.size()));
}

inline std::vector<float> turboquant_unpack_3bit(const std::vector<uint8_t> &src_packed,
                                                 uint32_t d) {
    std::vector<float> dst(d);
    check_status(asmie_turboquant_unpack_3bit(dst.data(), src_packed.data(), d),
                 "asmie_turboquant_unpack_3bit");
    return dst;
}

inline std::vector<uint8_t> quantize_row_mxfp4(const std::vector<float> &src) {
    const size_t n_blocks = (src.size() + ASMIE_QK_MXFP4 - 1U) / ASMIE_QK_MXFP4;
    std::vector<uint8_t> dst(n_blocks * sizeof(asmie_block_mxfp4_t));
    asmie_quantize_row_mxfp4(dst.data(), src.data(), src.size());
    return dst;
}

inline std::vector<float> dequantize_row_mxfp4(const std::vector<uint8_t> &src_mxfp4, size_t n) {
    std::vector<float> dst(n);
    asmie_dequantize_row_mxfp4(dst.data(), src_mxfp4.data(), n);
    return dst;
}

inline float vec_dot_mxfp4_f32(const std::vector<uint8_t> &w_mxfp4,
                               const std::vector<float> &x) noexcept {
    return asmie_vec_dot_mxfp4_f32(w_mxfp4.data(), x.data(), x.size());
}

inline std::vector<float> gemv_mxfp4_f32(const std::vector<uint8_t> &w_mxfp4,
                                         const std::vector<float> &x,
                                         size_t m) {
    std::vector<float> y(m);
    asmie_gemv_mxfp4_f32(y.data(), w_mxfp4.data(), x.data(), m, x.size());
    return y;
}

inline std::vector<float> deltanet_step(std::vector<float> &state,
                                        const std::vector<float> &q,
                                        const std::vector<float> &k,
                                        const std::vector<float> &v,
                                        float alpha,
                                        float beta,
                                        uint32_t d_k,
                                        uint32_t d_v,
                                        const std::vector<float> *gate = nullptr) {
    std::vector<float> out(d_v);
    check_status(asmie_deltanet_step_f32(out.data(),
                                         state.data(),
                                         q.data(),
                                         k.data(),
                                         v.data(),
                                         gate ? gate->data() : nullptr,
                                         alpha,
                                         beta,
                                         d_k,
                                         d_v),
                 "asmie_deltanet_step_f32");
    return out;
}

class Lora {
public:
    Lora() = default;
    ~Lora() { reset(); }

    Lora(const Lora &) = delete;
    Lora &operator=(const Lora &) = delete;

    Lora(Lora &&other) noexcept : lora_(std::move(other.lora_)), loaded_(other.loaded_) {
        other.loaded_ = false;
    }

    Lora &operator=(Lora &&other) noexcept {
        if (this != &other) {
            reset();
            lora_         = std::move(other.lora_);
            loaded_       = other.loaded_;
            other.loaded_ = false;
        }
        return *this;
    }

#if !ASMIE_FREESTANDING
    static Lora load_file(const std::string &path,
                          const std::array<uint8_t, 32> *expected_sha256 = nullptr) {
        Lora l;
        l.lora_ = std::make_unique<asmie_lora_t>();
        check_status(asmie_lora_load_file(l.lora_.get(),
                                          path.c_str(),
                                          expected_sha256 ? expected_sha256->data() : nullptr),
                     "asmie_lora_load_file");
        l.loaded_ = true;
        return l;
    }

    void export_file(const std::string &path,
                     uint32_t flags = ASMIE_LORA_FLAG_HAS_SHA256) const {
        ensure_loaded();
        check_status(asmie_lora_export_file(lora_.get(), path.c_str(), flags),
                     "asmie_lora_export_file");
    }
#endif

    void reset() noexcept {
        if (loaded_ && lora_) {
            asmie_lora_free(lora_.get());
        }
        lora_.reset();
        loaded_ = false;
    }

    explicit operator bool() const noexcept { return loaded_ && static_cast<bool>(lora_); }
    const asmie_lora_t *raw() const noexcept { return lora_.get(); }
    uint32_t rank() const { ensure_loaded(); return lora_->rank; }
    uint32_t n_layers() const { ensure_loaded(); return lora_->n_layers; }

private:
    void ensure_loaded() const {
        if (!loaded_ || !lora_) {
            throw Error(ASMIE_ERR_STATE, "asmie::Lora is not loaded");
        }
    }

    std::unique_ptr<asmie_lora_t> lora_;
    bool                          loaded_ = false;
};

inline void Context::attach_lora(const Lora &lora) {
    ensure_valid();
    if (!lora) {
        throw Error(ASMIE_ERR_INVALID_ARG, "asmie::Context::attach_lora: adapter not loaded");
    }
    check_status(asmie_ctx_attach_lora(ctx_, lora.raw()), "asmie_ctx_attach_lora");
}

inline uint32_t audio_mel_frames(size_t n_samples, const asmie_mel_config_t &cfg) noexcept {
    return asmie_audio_mel_frames(n_samples, &cfg);
}

inline std::vector<float> audio_mel_spectrogram(const std::vector<float> &pcm_f32,
                                                const asmie_mel_config_t &cfg,
                                                uint32_t *out_frames = nullptr) {
    const uint32_t frames = asmie_audio_mel_frames(pcm_f32.size(), &cfg);
    if (frames == 0U) {
        if (out_frames) { *out_frames = 0U; }
        return {};
    }
    std::vector<float> out(static_cast<size_t>(frames) * cfg.n_mels);
    uint32_t written = 0U;
    check_status(asmie_audio_mel_spectrogram(out.data(),
                                             out.size(),
                                             pcm_f32.data(),
                                             pcm_f32.size(),
                                             &cfg,
                                             &written),
                 "asmie_audio_mel_spectrogram");
    if (out_frames) { *out_frames = written; }
    out.resize(static_cast<size_t>(written) * cfg.n_mels);
    return out;
}

inline std::vector<float> audio_mel_spectrogram_pcm16(const std::vector<int16_t> &pcm16,
                                                      const asmie_mel_config_t &cfg,
                                                      uint32_t *out_frames = nullptr) {
    const uint32_t frames = asmie_audio_mel_frames(pcm16.size(), &cfg);
    if (frames == 0U) {
        if (out_frames) { *out_frames = 0U; }
        return {};
    }
    std::vector<float> out(static_cast<size_t>(frames) * cfg.n_mels);
    uint32_t written = 0U;
    check_status(asmie_audio_mel_spectrogram_pcm16(out.data(),
                                                   out.size(),
                                                   pcm16.data(),
                                                   pcm16.size(),
                                                   &cfg,
                                                   &written),
                 "asmie_audio_mel_spectrogram_pcm16");
    if (out_frames) { *out_frames = written; }
    out.resize(static_cast<size_t>(written) * cfg.n_mels);
    return out;
}

inline std::vector<float> vision_patch_embed(const std::vector<uint8_t> &rgb888,
                                             uint32_t src_w,
                                             uint32_t src_h,
                                             const asmie_vision_config_t &cfg,
                                             const std::vector<float> &proj_w,
                                             const std::vector<float> *proj_b = nullptr,
                                             uint32_t *out_n_patches = nullptr) {
    const uint32_t n_patches =
        (cfg.patch_size > 0U) ? ((cfg.width / cfg.patch_size) * (cfg.height / cfg.patch_size)) : 0U;
    std::vector<float> out(static_cast<size_t>(n_patches) * cfg.embed_dim);
    uint32_t written = 0U;
    check_status(asmie_vision_patch_embed(out.data(),
                                          out.size(),
                                          rgb888.data(),
                                          src_w,
                                          src_h,
                                          &cfg,
                                          proj_w.data(),
                                          proj_b ? proj_b->data() : nullptr,
                                          &written),
                 "asmie_vision_patch_embed");
    if (out_n_patches) { *out_n_patches = written; }
    out.resize(static_cast<size_t>(written) * cfg.embed_dim);
    return out;
}

inline std::vector<float> linear_project(const std::vector<float> &in,
                                         const std::vector<float> &weight,
                                         uint32_t n_tokens,
                                         uint32_t in_dim,
                                         uint32_t out_dim,
                                         const std::vector<float> *bias = nullptr) {
    std::vector<float> out(static_cast<size_t>(n_tokens) * out_dim);
    check_status(asmie_linear_project_f32(out.data(),
                                          in.data(),
                                          weight.data(),
                                          bias ? bias->data() : nullptr,
                                          n_tokens,
                                          in_dim,
                                          out_dim),
                 "asmie_linear_project_f32");
    return out;
}

/* ============================================================================
 * 8. ASMIE v0.5.0 Acceleration RAII Wrappers (ASMIE_0.5)
 * ============================================================================ */

inline std::string_view accel_backend_name() noexcept {
    const char *s = asmie_accel_backend_name();
    return s ? std::string_view(s) : std::string_view("unknown");
}

inline uint32_t turboquant_packed_bytes_nbits(uint32_t d, uint32_t bits, uint32_t flags = 0U) noexcept {
    return asmie_turboquant_packed_bytes_nbits(d, bits, flags);
}

inline std::vector<uint8_t> turboquant_pack_nbits(const std::vector<float> &src_rotated,
                                                  uint32_t bits,
                                                  uint32_t flags = 0U) {
    if (src_rotated.empty() || src_rotated.size() > UINT32_MAX) {
        throw Error(ASMIE_ERR_INVALID_ARG, "asmie::turboquant_pack_nbits: invalid dim");
    }
    const uint32_t d = static_cast<uint32_t>(src_rotated.size());
    const uint32_t need = asmie_turboquant_packed_bytes_nbits(d, bits, flags);
    if (need == 0U) {
        throw Error(ASMIE_ERR_INVALID_ARG, "asmie::turboquant_pack_nbits: unsupported bit width");
    }
    std::vector<uint8_t> dst(need);
    check_status(asmie_turboquant_pack_nbits(dst.data(), src_rotated.data(), d, bits, flags),
                 "asmie_turboquant_pack_nbits");
    return dst;
}

inline float turboquant_dot_nbits(const std::vector<float> &q_rotated,
                                  const std::vector<uint8_t> &k_packed,
                                  uint32_t bits,
                                  uint32_t flags = 0U) {
    if (q_rotated.empty() || q_rotated.size() > UINT32_MAX) {
        throw Error(ASMIE_ERR_INVALID_ARG, "asmie::turboquant_dot_nbits: invalid dim");
    }
    float out = 0.0f;
    check_status(asmie_turboquant_dot_nbits(&out,
                                            q_rotated.data(),
                                            k_packed.data(),
                                            static_cast<uint32_t>(q_rotated.size()),
                                            bits,
                                            flags),
                 "asmie_turboquant_dot_nbits");
    return out;
}

inline std::vector<float> turboquant_unpack_nbits(const std::vector<uint8_t> &src_packed,
                                                  uint32_t d,
                                                  uint32_t bits,
                                                  uint32_t flags = 0U) {
    std::vector<float> dst(d);
    check_status(asmie_turboquant_unpack_nbits(dst.data(), src_packed.data(), d, bits, flags),
                 "asmie_turboquant_unpack_nbits");
    return dst;
}

inline size_t repack_bytes_required(asmie_dtype_t src_dtype,
                                    size_t m,
                                    size_t k,
                                    asmie_repack_layout_t layout = ASMIE_REPACK_AUTO) noexcept {
    return asmie_repack_bytes_required(src_dtype, m, k, layout);
}

inline std::vector<uint8_t> repack_weights(const void *src,
                                           asmie_dtype_t src_dtype,
                                           size_t m,
                                           size_t k,
                                           asmie_repack_layout_t layout = ASMIE_REPACK_AUTO) {
    const size_t need = asmie_repack_bytes_required(src_dtype, m, k, layout);
    if (need == 0U) {
        throw Error(ASMIE_ERR_UNSUPPORTED, "asmie::repack_weights: unsupported layout/dtype");
    }
    std::vector<uint8_t> dst(need);
    check_status(asmie_repack_weights(dst.data(), dst.size(), src, src_dtype, m, k, layout),
                 "asmie_repack_weights");
    return dst;
}

inline std::vector<float> gemv_repacked(const std::vector<uint8_t> &w_repacked,
                                        const void *x_quant,
                                        size_t m,
                                        size_t k,
                                        asmie_repack_layout_t layout) {
    std::vector<float> y(m);
    check_status(asmie_gemv_repacked(y.data(), w_repacked.data(), x_quant, m, k, layout),
                 "asmie_gemv_repacked");
    return y;
}

inline void sampler_apply_ext(std::vector<float> &logits,
                              const std::vector<int32_t> &recent_tokens,
                              asmie_sampler_ext_t &ext,
                              uint64_t &rng_state) {
    if (logits.empty() || logits.size() > UINT32_MAX || recent_tokens.size() > UINT32_MAX) {
        throw Error(ASMIE_ERR_INVALID_ARG, "asmie::sampler_apply_ext: invalid size");
    }
    check_status(asmie_sampler_apply_ext(logits.data(),
                                         static_cast<uint32_t>(logits.size()),
                                         recent_tokens.empty() ? nullptr : recent_tokens.data(),
                                         static_cast<uint32_t>(recent_tokens.size()),
                                         &ext,
                                         &rng_state),
                 "asmie_sampler_apply_ext");
}

#if !ASMIE_FREESTANDING

class TokIndex {
public:
    TokIndex() noexcept = default;
    ~TokIndex() { reset(); }

    TokIndex(const TokIndex &) = delete;
    TokIndex &operator=(const TokIndex &) = delete;

    TokIndex(TokIndex &&other) noexcept : idx_(other.idx_) { other.idx_ = nullptr; }
    TokIndex &operator=(TokIndex &&other) noexcept {
        if (this != &other) {
            reset();
            idx_ = other.idx_;
            other.idx_ = nullptr;
        }
        return *this;
    }

    static TokIndex create(const Model &model) {
        TokIndex t;
        check_status(asmie_tok_index_create(&t.idx_, &model.tokenizer()), "asmie_tok_index_create");
        return t;
    }

    void reset() noexcept {
        if (idx_) {
            asmie_tok_index_destroy(idx_);
            idx_ = nullptr;
        }
    }

    explicit operator bool() const noexcept { return idx_ != nullptr; }
    const asmie_tok_index_t *raw() const noexcept { return idx_; }

    std::vector<int32_t> tokenize(std::string_view text, bool add_bos = true) const {
        if (!idx_) {
            throw Error(ASMIE_ERR_STATE, "asmie::TokIndex is empty");
        }
        size_t cap = text.size() + 16U;
        if (cap < 64U) { cap = 64U; }
        const char *ptr = text.empty() ? "" : text.data();
        for (int attempt = 0; attempt < 4; ++attempt) {
            std::vector<int32_t> ids(cap);
            size_t count = 0U;
            const asmie_status_t st = asmie_tokenize_indexed(
                idx_, ptr, text.size(), ids.data(), ids.size(), &count, add_bos);
            if (st == ASMIE_OK) {
                ids.resize(count);
                return ids;
            }
            if (st != ASMIE_ERR_BOUNDS && st != ASMIE_ERR_OOM) {
                check_status(st, "asmie_tokenize_indexed");
            }
            cap = (count > cap) ? (count + 16U) : (cap * 2U + 32U);
        }
        throw Error(ASMIE_ERR_BOUNDS, "asmie_tokenize_indexed: buffer exceeded limit");
    }

    std::string detokenize_batch(const std::vector<int32_t> &ids) const {
        if (!idx_) {
            throw Error(ASMIE_ERR_STATE, "asmie::TokIndex is empty");
        }
        if (ids.empty()) {
            return {};
        }
        size_t cap = ids.size() * 16U + 64U;
        for (int attempt = 0; attempt < 4; ++attempt) {
            std::string out(cap, '\0');
            size_t out_len = 0U;
            const asmie_status_t st = asmie_detokenize_batch(
                idx_, ids.data(), ids.size(), out.data(), out.size(), &out_len);
            if (st == ASMIE_OK) {
                out.resize(out_len);
                return out;
            }
            if (st != ASMIE_ERR_BOUNDS) {
                check_status(st, "asmie_detokenize_batch");
            }
            cap = (out_len > cap) ? (out_len + 64U) : (cap * 2U + 64U);
        }
        throw Error(ASMIE_ERR_BOUNDS, "asmie_detokenize_batch: buffer exceeded limit");
    }

private:
    asmie_tok_index_t *idx_ = nullptr;
};

class GrammarCache {
public:
    GrammarCache() noexcept = default;
    ~GrammarCache() { reset(); }

    GrammarCache(const GrammarCache &) = delete;
    GrammarCache &operator=(const GrammarCache &) = delete;

    GrammarCache(GrammarCache &&other) noexcept : cache_(other.cache_) { other.cache_ = nullptr; }
    GrammarCache &operator=(GrammarCache &&other) noexcept {
        if (this != &other) {
            reset();
            cache_ = other.cache_;
            other.cache_ = nullptr;
        }
        return *this;
    }

    static GrammarCache create_json(const Model &model) {
        GrammarCache gc;
        check_status(asmie_grammar_cache_create(&gc.cache_, &model.tokenizer(),
                                                ASMIE_GRAMMAR_JSON, nullptr, 0U),
                     "asmie_grammar_cache_create");
        return gc;
    }

    static GrammarCache create_spec(const Model &model,
                                    asmie_grammar_v5_kind_t kind,
                                    std::string_view spec) {
        GrammarCache gc;
        check_status(asmie_grammar_cache_create_spec(&gc.cache_, &model.tokenizer(),
                                                     kind, spec.data(), spec.size()),
                     "asmie_grammar_cache_create_spec");
        return gc;
    }

    static GrammarCache load_file(const Model &model, const std::string &path) {
        GrammarCache gc;
        check_status(asmie_grammar_cache_load_file(&gc.cache_, &model.tokenizer(), path.c_str()),
                     "asmie_grammar_cache_load_file");
        return gc;
    }

    void save_file(const std::string &path) const {
        if (!cache_) {
            throw Error(ASMIE_ERR_STATE, "asmie::GrammarCache is empty");
        }
        check_status(asmie_grammar_cache_save_file(cache_, path.c_str()),
                     "asmie_grammar_cache_save_file");
    }

    void reset() noexcept {
        if (cache_) {
            asmie_grammar_cache_destroy(cache_);
            cache_ = nullptr;
        }
    }

    explicit operator bool() const noexcept { return cache_ != nullptr; }
    const asmie_grammar_cache_t *raw() const noexcept { return cache_; }

private:
    asmie_grammar_cache_t *cache_ = nullptr;
};

class RadixCache {
public:
    RadixCache() noexcept = default;
    ~RadixCache() { reset(); }

    RadixCache(const RadixCache &) = delete;
    RadixCache &operator=(const RadixCache &) = delete;

    RadixCache(RadixCache &&other) noexcept : cache_(other.cache_) { other.cache_ = nullptr; }
    RadixCache &operator=(RadixCache &&other) noexcept {
        if (this != &other) {
            reset();
            cache_ = other.cache_;
            other.cache_ = nullptr;
        }
        return *this;
    }

    static RadixCache create(const asmie_radix_cfg_t *cfg = nullptr) {
        RadixCache rc;
        check_status(asmie_radix_cache_create(&rc.cache_, cfg), "asmie_radix_cache_create");
        return rc;
    }

    void reset() noexcept {
        if (cache_) {
            asmie_radix_cache_destroy(cache_);
            cache_ = nullptr;
        }
    }

    void clear() {
        ensure_valid();
        asmie_radix_cache_clear(cache_);
    }

    void insert(const Context &ctx, const std::vector<int32_t> &tokens) {
        ensure_valid();
        check_status(asmie_radix_cache_insert(cache_, ctx.raw(), tokens.data(), tokens.size()),
                     "asmie_radix_cache_insert");
    }

    size_t longest_match(const std::vector<int32_t> &tokens, uint64_t *match_id_out = nullptr) const {
        ensure_valid();
        return asmie_radix_cache_longest_match(cache_, tokens.data(), tokens.size(), match_id_out);
    }

    size_t restore(Context &ctx, const std::vector<int32_t> &tokens) {
        ensure_valid();
        size_t matched = 0U;
        check_status(asmie_radix_cache_restore(cache_, ctx.raw(), tokens.data(), tokens.size(), &matched),
                     "asmie_radix_cache_restore");
        return matched;
    }

    asmie_radix_stats_t stats() const {
        ensure_valid();
        asmie_radix_stats_t st{};
        check_status(asmie_radix_cache_stats(cache_, &st), "asmie_radix_cache_stats");
        return st;
    }

    explicit operator bool() const noexcept { return cache_ != nullptr; }

private:
    void ensure_valid() const {
        if (!cache_) {
            throw Error(ASMIE_ERR_STATE, "asmie::RadixCache is empty");
        }
    }

    asmie_radix_cache_t *cache_ = nullptr;
};

inline void Context::set_tok_index(const TokIndex *idx) {
    ensure_valid();
    check_status(asmie_ctx_set_tok_index(ctx_, idx ? idx->raw() : nullptr),
                 "asmie_ctx_set_tok_index");
}

inline void Context::set_grammar_cache(const GrammarCache *cache) {
    ensure_valid();
    check_status(asmie_ctx_set_grammar_cache(ctx_, cache ? cache->raw() : nullptr),
                 "asmie_ctx_set_grammar_cache");
}

#endif /* !ASMIE_FREESTANDING */

} /* namespace asmie */

#endif /* ASMIE_HPP */
