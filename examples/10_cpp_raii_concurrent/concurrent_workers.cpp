/*
 * ASMIE - Assembly Inference Engine
 * Example 10: Modern C++17/C++20 RAII Concurrent Worker Pool (`bindings/cpp/asmie.hpp`)
 *
 * Production server concurrency pattern:
 *   - Loads ONE immutable `asmie::Model` shared read-only across all threads
 *   - Spawns N `std::thread` workers, each owning an isolated `asmie::Context`
 *     (zero shared mutable KV/scratch state -> 100% ThreadSanitizer race-free!)
 *   - Streams tokens through a C++ lambda callback into thread-safe results
 *   - Verifies 100% bit-identical deterministic output across all concurrent workers!
 *
 * Build:
 *   g++ -std=c++17 -O3 -Wall -Wextra -Werror -pedantic -Wshadow \
 *       -Iinclude -Ibindings/cpp examples/10_cpp_raii_concurrent/concurrent_workers.cpp \
 *       build/native/libasmie.a -lm -lpthread -o build/native/examples/concurrent_workers
 */

#include "asmie.hpp"

#include <chrono>
#include <cstdint>
#include <exception>
#include <iomanip>
#include <iostream>
#include <mutex>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

namespace {

struct WorkerResult {
    uint32_t             worker_id = 0U;
    std::string          backend;
    std::string          output_text;
    std::vector<int32_t> token_ids;
    double               elapsed_ms = 0.0;
    std::string          error_msg;
    bool                 ok = false;
};

void print_help(const char *prog) {
    std::cerr
        << "ASMIE Example 10: C++17/20 RAII Concurrent Multi-Worker Inference Pool\n\n"
        << "Usage: " << prog << " --model <path> [options]\n\n"
        << "Options:\n"
        << "  -m, --model <path>       Model path (.asmie, .gguf, .safetensors, .onnx, .bin)\n"
        << "  -w, --workers <N>        Concurrent worker threads (default: 4)\n"
        << "  -p, --prompt <text>      Prompt string (default: \"Hello ASMIE\")\n"
        << "  -n, --max-tokens <N>     Tokens per worker (default: 16)\n"
        << "  --kv-dtype <dtype>       KV cache dtype: f32|f16|i8|q8_0|q4_0 (default: f16)\n"
        << "  -h, --help               Show this help message\n";
}

bool parse_kv_dtype(std::string_view s, asmie_dtype_t &out) {
    if (s == "f32")  { out = ASMIE_DTYPE_F32;  return true; }
    if (s == "f16")  { out = ASMIE_DTYPE_F16;  return true; }
    if (s == "i8")   { out = ASMIE_DTYPE_I8;   return true; }
    if (s == "q8_0") { out = ASMIE_DTYPE_Q8_0; return true; }
    if (s == "q4_0") { out = ASMIE_DTYPE_Q4_0; return true; }
    return false;
}

bool parse_u32(const char *s, uint32_t &out) {
    if (!s || s[0] == '\0' || s[0] == '-') {
        return false;
    }
    try {
        size_t pos = 0U;
        unsigned long val = std::stoul(s, &pos, 10);
        if (pos != std::char_traits<char>::length(s) || val > UINT32_MAX) {
            return false;
        }
        out = static_cast<uint32_t>(val);
        return true;
    } catch (...) {
        return false;
    }
}

} /* namespace */

int main(int argc, char **argv) {
    std::string   model_path;
    std::string   prompt     = "Hello ASMIE";
    uint32_t      n_workers  = 4U;
    uint32_t      max_tokens = 16U;
    asmie_dtype_t kv_dtype   = ASMIE_DTYPE_F16;

    for (int arg_i = 1; arg_i < argc; ++arg_i) {
        std::string_view a(argv[arg_i]);
        if (a == "-h" || a == "--help") {
            print_help(argv[0]);
            return 0;
        } else if ((a == "-m" || a == "--model") && arg_i + 1 < argc) {
            model_path = argv[++arg_i];
        } else if ((a == "-w" || a == "--workers") && arg_i + 1 < argc) {
            if (!parse_u32(argv[++arg_i], n_workers) || n_workers == 0U || n_workers > 64U) {
                std::cerr << "Error: --workers must be in 1..64\n";
                return 2;
            }
        } else if ((a == "-p" || a == "--prompt") && arg_i + 1 < argc) {
            prompt = argv[++arg_i];
        } else if ((a == "-n" || a == "--max-tokens") && arg_i + 1 < argc) {
            if (!parse_u32(argv[++arg_i], max_tokens) || max_tokens == 0U) {
                std::cerr << "Error: invalid --max-tokens\n";
                return 2;
            }
        } else if (a == "--kv-dtype" && arg_i + 1 < argc) {
            if (!parse_kv_dtype(argv[++arg_i], kv_dtype)) {
                std::cerr << "Error: invalid --kv-dtype\n";
                return 2;
            }
        } else {
            std::cerr << "Error: unknown or incomplete option '" << a << "'\n";
            print_help(argv[0]);
            return 2;
        }
    }

    if (model_path.empty()) {
        std::cerr << "Error: --model <path> is required\n";
        print_help(argv[0]);
        return 2;
    }

    try {
        const auto ci = asmie::cpu_info();
        std::cout << "=== ASMIE C++17/20 RAII Concurrent Worker Pool (v"
                  << asmie::version() << ") ===\n";
        std::cout << "  Host CPU : " << (ci.arch_name[0] ? ci.arch_name : "generic")
                  << " (" << ci.num_cores << " cores, VLEN=" << ci.vlen_bytes << " B)\n";

        /* Load ONE immutable shared model (zero-copy mmap, read-only across all threads) */
        const asmie::Model shared_model = asmie::Model::load_file(
            model_path, asmie::LoadOptions{}.use_mmap(true).verify_crc(true));

        asmie::ContextParams base_cp;
        base_cp.n_threads(1U)
               .kv_dtype(kv_dtype)
               .max_batch_tokens(16U);
        if (shared_model.config().max_seq_len >= 16U) {
            base_cp.kv_sink_len(4U);
        }

        const auto budget = shared_model.estimate_memory(base_cp);
        std::cout << "  Model    : " << model_path << " (" << shared_model.format()
                  << ", " << asmie::dtype_name(shared_model.config().weight_dtype)
                  << ", L=" << shared_model.config().n_layers
                  << ", D=" << shared_model.config().hidden_size << ")\n";
        std::cout << "  Workers  : " << n_workers << " independent contexts x "
                  << std::fixed << std::setprecision(1)
                  << (static_cast<double>(budget.total_ram_bytes) / 1024.0)
                  << " KiB RAM each\n\n";

        std::vector<WorkerResult> results(n_workers);
        std::vector<std::thread>  threads;
        threads.reserve(n_workers);
        std::mutex log_mu;

        const auto wall_t0 = std::chrono::steady_clock::now();

        for (uint32_t wid = 0U; wid < n_workers; ++wid) {
            threads.emplace_back([&, wid]() {
                WorkerResult &res = results[wid];
                res.worker_id = wid;
                try {
                    /* Each worker owns its own isolated RAII Context (zero shared mutable state) */
                    asmie::Context ctx = asmie::Context::create(shared_model, base_cp);
                    res.backend = std::string(ctx.backend_name());

                    asmie::GenParams gp;
                    gp.max_new_tokens(max_tokens)
                      .temperature(0.0f) /* Deterministic greedy -> exact cross-thread parity */
                      .seed(42U);

                    std::string streamed;
                    const auto t0 = std::chrono::steady_clock::now();
                    res.output_text = ctx.generate_text(
                        prompt, gp,
                        [&](int32_t tok_id, std::string_view piece) -> bool {
                            res.token_ids.push_back(tok_id);
                            streamed.append(piece.data(), piece.size());
                            return true;
                        });
                    const auto t1 = std::chrono::steady_clock::now();
                    res.elapsed_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();

                    if (streamed != res.output_text) {
                        res.error_msg = "Streamed callback bytes diverged from returned text";
                        res.ok = false;
                    } else {
                        res.ok = true;
                    }

                    std::lock_guard<std::mutex> lock(log_mu);
                    std::cout << "  [worker " << wid << "] backend=" << res.backend
                              << " | tokens=" << res.token_ids.size()
                              << " | " << std::fixed << std::setprecision(2)
                              << res.elapsed_ms << " ms\n";
                } catch (const std::exception &ex) {
                    res.error_msg = ex.what();
                    res.ok = false;
                }
            });
        }

        for (auto &th : threads) {
            th.join();
        }

        const auto wall_t1 = std::chrono::steady_clock::now();
        const double wall_ms = std::chrono::duration<double, std::milli>(wall_t1 - wall_t0).count();

        bool all_ok = true;
        uint64_t total_tokens = 0U;
        for (uint32_t wid = 0U; wid < n_workers; ++wid) {
            if (!results[wid].ok) {
                std::cerr << "Error: worker " << wid << " failed: "
                          << results[wid].error_msg << "\n";
                all_ok = false;
                continue;
            }
            total_tokens += static_cast<uint64_t>(results[wid].token_ids.size());
            if (wid > 0U && results[0].ok) {
                if (results[wid].token_ids != results[0].token_ids ||
                    results[wid].output_text != results[0].output_text) {
                    std::cerr << "Error: worker " << wid
                              << " output diverged from worker 0!\n";
                    all_ok = false;
                }
            }
        }

        const double agg_tok_s = (wall_ms > 0.0)
                                     ? (static_cast<double>(total_tokens) / (wall_ms * 1e-3))
                                     : 0.0;
        std::cout << "\n[VERIFY] " << n_workers << " concurrent workers | total_tokens="
                  << total_tokens << " | wall=" << std::fixed << std::setprecision(2)
                  << wall_ms << " ms | aggregate=" << std::setprecision(1) << agg_tok_s
                  << " tok/s | determinism=" << (all_ok ? "100% BIT-IDENTICAL PASS" : "FAILED")
                  << "\n";

        return all_ok ? 0 : 1;
    } catch (const asmie::Error &e) {
        std::cerr << "ASMIE error (" << static_cast<int>(e.status()) << "): " << e.what() << "\n";
        return 1;
    } catch (const std::exception &e) {
        std::cerr << "Exception: " << e.what() << "\n";
        return 1;
    }
}
