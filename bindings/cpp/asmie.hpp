/*
 * ASMIE - Assembly Inference Engine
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
 * 1. Error Handling & Global Platform Queries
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

/* Forward declaration for ContextParams::speculative_draft_model */
class Model;

/* ============================================================================
 * 2. Fluent Parameter Builders Over Frozen C Structs
 * ============================================================================ */

class LoadOptions {
public:
    LoadOptions() noexcept : raw_(asmie_load_default_options()) {}

    LoadOptions &format(asmie_format_t fmt) noexcept { raw_.format = fmt; return *this; }
    LoadOptions &use_mmap(bool enabled) noexcept { raw_.use_mmap = enabled ? 1U : 0U; return *this; }
    LoadOptions &stream_layers(bool enabled) noexcept { raw_.stream_layers = enabled ? 1U : 0U; return *this; }
    LoadOptions &verify_crc(bool enabled) noexcept { raw_.verify_crc = enabled ? 1U : 0U; return *this; }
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

    const asmie_gen_params_t &raw() const noexcept { return raw_; }
    asmie_gen_params_t &raw() noexcept { return raw_; }

private:
    asmie_gen_params_t raw_;
};

/* ============================================================================
 * 3. RAII Model Handle (Move-Only)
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

/* ============================================================================
 * 4. RAII Execution Context (Move-Only)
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

} /* namespace asmie */

#endif /* ASMIE_HPP */
