// ============================================================================
// zvd_kernel_vs_ggml.cpp
// Independent speed check: ZVD-120D LGZ-4 kernel vs. llama.cpp (ggml) kernels
// on ALL linear layers of a real model (q, k, v, o, gate, up, down of every block).
//
// - ggml side: weights are taken as-is from GGUF files produced by llama-quantize
//   (Q8_0, Q4_K_M, Q2_K, IQ2_XXS, F16 ...), multiplied with ggml_mul_mat on a
//   persistent threadpool, exactly as llama.cpp does during inference.
// - ZVD side: weights are taken from the F16 GGUF, quantized to {-2..+2} with the
//   scheme from Vladimir's workflow (blocks of 64, scale = max/2, ~52% zeros),
//   packed with zvd::accel120::pack_matrix_lgz4 and evaluated with
//   zvd::accel120::eval_lgz4_batch. ZVD code is used unchanged.
//   NOTE: the ZVD kernel does not apply weight scales, so its timing is optimistic.
//
// Modes: "tg" = batch 1 (one generated token), "pp" = batch N (prompt).
// Time covers only the linear layers (attention, norms, etc. are not included).
// ============================================================================
#include <mutex>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <random>
#include <string>
#include <vector>

#include "ggml.h"
#include "ggml-cpu.h"
#include "gguf.h"

#include "13.12_zvd_120_accelerator.hpp"

#if defined(_OPENMP)
#include <omp.h>
#endif

namespace {

using Clock = std::chrono::steady_clock;

const char* kLinear[] = {"attn_q", "attn_k", "attn_v", "attn_output", "ffn_gate", "ffn_up", "ffn_down"};

struct Mat {
    std::string name;
    ggml_tensor* t{nullptr};
    int64_t rows{0};
    int64_t cols{0};
};

struct Model {
    ggml_context* ctx{nullptr};
    gguf_context* gctx{nullptr};
    std::vector<Mat> mats;
    int n_layers{0};
    double bytes{0};
    double elems{0};
    std::string types;
};

double median(std::vector<double> v) {
    std::sort(v.begin(), v.end());
    return v[v.size() / 2];
}

bool load_model(const std::string& path, Model& m) {
    gguf_init_params p{};
    p.no_alloc = false;
    p.ctx = &m.ctx;
    m.gctx = gguf_init_from_file(path.c_str(), p);
    if (!m.gctx || !m.ctx) {
        std::fprintf(stderr, "cannot load %s\n", path.c_str());
        return false;
    }
    std::map<std::string, int> type_count;
    for (int l = 0;; ++l) {
        bool any = false;
        for (const char* s : kLinear) {
            char name[128];
            std::snprintf(name, sizeof(name), "blk.%d.%s.weight", l, s);
            ggml_tensor* t = ggml_get_tensor(m.ctx, name);
            if (!t) continue;
            any = true;
            m.mats.push_back({name, t, t->ne[1], t->ne[0]});
            m.bytes += static_cast<double>(ggml_nbytes(t));
            m.elems += static_cast<double>(ggml_nelements(t));
            type_count[ggml_type_name(t->type)]++;
        }
        if (!any) {
            m.n_layers = l;
            break;
        }
    }
    for (auto& kv : type_count) {
        if (!m.types.empty()) m.types += " ";
        m.types += kv.first + "x" + std::to_string(kv.second);
    }
    return !m.mats.empty();
}

void free_model(Model& m) {
    if (m.gctx) gguf_free(m.gctx);
    if (m.ctx) ggml_free(m.ctx);
    m = Model{};
}

void fill_random_f32(ggml_tensor* x, uint32_t seed) {
    std::mt19937 g(seed);
    std::normal_distribution<float> d(0.0f, 1.0f);
    float* p = static_cast<float*>(x->data);
    for (int64_t i = 0; i < ggml_nelements(x); ++i) p[i] = d(g);
}

double run_graph(ggml_cgraph* gf, int threads, ggml_threadpool* tp, std::vector<uint8_t>& work) {
    ggml_cplan plan = ggml_graph_plan(gf, threads, tp);
    if (work.size() < plan.work_size) work.resize(plan.work_size);
    plan.work_data = work.data();
    const auto t0 = Clock::now();
    ggml_graph_compute(gf, &plan);
    return std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
}

// tg: one graph with every linear layer of the model, batch 1.
double ggml_tg_ms(const Model& m, int threads, int reps, ggml_threadpool* tp) {
    std::map<int64_t, int> col_set;
    for (const auto& w : m.mats) col_set[w.cols] = 1;
    double out_bytes = 0;
    for (const auto& w : m.mats) out_bytes += static_cast<double>(w.rows) * 4.0;
    ggml_init_params ip{};
    ip.mem_size = static_cast<size_t>(out_bytes) + col_set.size() * 1048576 + ggml_graph_overhead_custom(8192, false) +
                  (m.mats.size() + 16) * ggml_tensor_overhead() * 2;
    ip.no_alloc = false;
    ggml_context* ctx = ggml_init(ip);
    std::map<int64_t, ggml_tensor*> xs;
    uint32_t seed = 1;
    for (auto& kv : col_set) {
        xs[kv.first] = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, kv.first, 1);
        fill_random_f32(xs[kv.first], seed++);
    }
    ggml_cgraph* gf = ggml_new_graph_custom(ctx, 8192, false);
    for (const auto& w : m.mats) ggml_build_forward_expand(gf, ggml_mul_mat(ctx, w.t, xs[w.cols]));
    std::vector<uint8_t> work;
    run_graph(gf, threads, tp, work);
    run_graph(gf, threads, tp, work);
    std::vector<double> t;
    for (int r = 0; r < reps; ++r) t.push_back(run_graph(gf, threads, tp, work));
    ggml_free(ctx);
    return median(t);
}

// pp: batch N, one graph per transformer block (keeps memory bounded).
double ggml_pp_ms(const Model& m, int threads, int batch, int reps, ggml_threadpool* tp) {
    std::vector<double> t;
    std::vector<uint8_t> work;
    const size_t per_layer = m.mats.size() / std::max(1, m.n_layers);
    for (int r = -1; r < reps; ++r) {
        double total = 0;
        for (int l = 0; l < m.n_layers; ++l) {
            double out_bytes = 0;
            std::map<int64_t, int> col_set;
            for (size_t k = 0; k < per_layer; ++k) {
                const Mat& w = m.mats[l * per_layer + k];
                out_bytes += static_cast<double>(w.rows) * batch * 4.0;
                col_set[w.cols] = 1;
            }
            double in_bytes = 0;
            for (auto& kv : col_set) in_bytes += static_cast<double>(kv.first) * batch * 4.0;
            ggml_init_params ip{};
            ip.mem_size = static_cast<size_t>(out_bytes + in_bytes) + ggml_graph_overhead() + 64 * ggml_tensor_overhead() + 4096;
            ip.no_alloc = false;
            ggml_context* ctx = ggml_init(ip);
            std::map<int64_t, ggml_tensor*> xs;
            uint32_t seed = 7;
            for (auto& kv : col_set) {
                xs[kv.first] = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, kv.first, batch);
                fill_random_f32(xs[kv.first], seed++);
            }
            ggml_cgraph* gf = ggml_new_graph(ctx);
            for (size_t k = 0; k < per_layer; ++k) {
                const Mat& w = m.mats[l * per_layer + k];
                ggml_build_forward_expand(gf, ggml_mul_mat(ctx, w.t, xs[w.cols]));
            }
            total += run_graph(gf, threads, tp, work);
            ggml_free(ctx);
        }
        if (r >= 0) t.push_back(total);
    }
    return median(t);
}

// ---------------------------------------------------------------------------
// ZVD side
// ---------------------------------------------------------------------------
struct ZvdMat {
    zvd::accel120::ZvdLgz4Matrix m;
    int64_t rows{0};
    int64_t cols{0};
};

// Vladimir's scheme: blocks of 64 along the row, scale = max|w| / 2, round, clip to [-2, 2].
void quantize_pentary_blk64(const float* w, int64_t n, int8_t* q, int64_t& nnz) {
    nnz = 0;
    for (int64_t b = 0; b < n; b += 64) {
        const int64_t e = std::min<int64_t>(n, b + 64);
        float mx = 0;
        for (int64_t i = b; i < e; ++i) mx = std::max(mx, std::fabs(w[i]));
        const float s = mx > 1e-8f ? mx / 2.0f : 1.0f;
        for (int64_t i = b; i < e; ++i) {
            int v = static_cast<int>(std::nearbyint(w[i] / s));
            v = std::max(-2, std::min(2, v));
            q[i] = static_cast<int8_t>(v);
            nnz += (v != 0);
        }
    }
}

bool build_zvd(const Model& f16, std::vector<ZvdMat>& out, double& bits, double& elems, double& zero_frac, bool& exact) {
    out.resize(f16.mats.size());
    std::vector<int64_t> nnz(f16.mats.size(), 0);
    bool ok = true;
#pragma omp parallel for schedule(dynamic)
    for (int64_t i = 0; i < static_cast<int64_t>(f16.mats.size()); ++i) {
        const Mat& w = f16.mats[i];
        const int64_t n = w.rows * w.cols;
        std::vector<float> f(n);
        if (w.t->type == GGML_TYPE_F16) {
            ggml_fp16_to_fp32_row(static_cast<const ggml_fp16_t*>(w.t->data), f.data(), n);
        } else if (w.t->type == GGML_TYPE_F32) {
            std::memcpy(f.data(), w.t->data, n * sizeof(float));
        } else if (w.t->type == GGML_TYPE_BF16) {
            ggml_bf16_to_fp32_row(static_cast<const ggml_bf16_t*>(w.t->data), f.data(), n);
        } else {
#pragma omp critical
            {
                std::fprintf(stderr, "ZVD needs an F16/BF16/F32 GGUF, got %s for %s\n", ggml_type_name(w.t->type), w.name.c_str());
                ok = false;
            }
            continue;
        }
        std::vector<int8_t> q(n);
        quantize_pentary_blk64(f.data(), n, q.data(), nnz[i]);
        out[i].rows = w.rows;
        out[i].cols = w.cols;
        if (!zvd::accel120::pack_matrix_lgz4(q.data(), w.rows, w.cols, out[i].m)) {
#pragma omp critical
            ok = false;
        }
    }
    if (!ok) return false;
    bits = 0;
    elems = 0;
    double zeros = 0;
    for (size_t i = 0; i < out.size(); ++i) {
        const double n = static_cast<double>(out[i].rows) * out[i].cols;
        // LGZ-4 bytes as counted by ZVD itself + one fp16 scale per 64 weights (needed, but not stored by ZVD)
        bits += (static_cast<double>(out[i].m.total_packed_bytes) + n / 64.0 * 2.0) * 8.0;
        elems += n;
        zeros += n - static_cast<double>(nnz[i]);
    }
    zero_frac = zeros / elems;

    // Correctness: compare the kernel with a plain integer dot product on the first matrix.
    exact = true;
    {
        const Mat& w = f16.mats[0];
        const int64_t n = w.rows * w.cols;
        std::vector<float> f(n);
        if (w.t->type == GGML_TYPE_F16) ggml_fp16_to_fp32_row(static_cast<const ggml_fp16_t*>(w.t->data), f.data(), n);
        else if (w.t->type == GGML_TYPE_BF16) ggml_bf16_to_fp32_row(static_cast<const ggml_bf16_t*>(w.t->data), f.data(), n);
        else std::memcpy(f.data(), w.t->data, n * sizeof(float));
        std::vector<int8_t> q(n);
        int64_t dummy = 0;
        quantize_pentary_blk64(f.data(), n, q.data(), dummy);
        for (int batch : {1, 64}) {
            std::vector<int8_t> x(static_cast<size_t>(batch) * w.cols);
            std::mt19937 g(3);
            for (auto& v : x) v = static_cast<int8_t>(static_cast<int>(g() % 127) - 63);
            std::vector<int32_t> y(static_cast<size_t>(batch) * w.rows), ref(y.size());
            zvd::accel120::eval_lgz4_batch(out[0].m, x.data(), batch, y.data());
            for (int b = 0; b < batch; ++b)
                for (int64_t r = 0; r < w.rows; ++r) {
                    int32_t s = 0;
                    for (int64_t c = 0; c < w.cols; ++c) s += int32_t(q[r * w.cols + c]) * x[b * w.cols + c];
                    ref[b * w.rows + r] = s;
                }
            exact = exact && (y == ref);
        }
    }
    return true;
}

double zvd_ms(const std::vector<ZvdMat>& mats, int threads, int batch, int reps) {
#if defined(_OPENMP)
    omp_set_num_threads(threads);
#endif
    std::map<int64_t, std::vector<int8_t>> xs;
    int64_t max_rows = 0;
    for (const auto& m : mats) {
        max_rows = std::max(max_rows, m.rows);
        if (!xs.count(m.cols)) {
            std::vector<int8_t> x(static_cast<size_t>(batch) * m.cols);
            std::mt19937 g(static_cast<uint32_t>(m.cols));
            for (auto& v : x) v = static_cast<int8_t>(static_cast<int>(g() % 127) - 63);
            xs[m.cols] = std::move(x);
        }
    }
    std::vector<int32_t> y(static_cast<size_t>(batch) * max_rows);
    std::vector<double> t;
    for (int r = -1; r < reps; ++r) {
        const auto t0 = Clock::now();
        for (const auto& m : mats) zvd::accel120::eval_lgz4_batch(m.m, xs[m.cols].data(), batch, y.data());
        const double ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
        if (r >= 0) t.push_back(ms);
    }
    return median(t);
}

std::vector<int> parse_threads(const char* s) {
    std::vector<int> v;
    std::string str(s);
    size_t p = 0;
    while (p < str.size()) {
        size_t q = str.find(',', p);
        if (q == std::string::npos) q = str.size();
        const int n = std::atoi(str.substr(p, q - p).c_str());
        if (n > 0) v.push_back(n);
        p = q + 1;
    }
    return v;
}

void usage() {
    std::fprintf(stderr,
        "usage: zvd_kernel_vs_ggml --zvd model-f16.gguf [--ggml NAME=file.gguf ...]\n"
        "                          [--threads 1,4] [--tg-reps 5] [--pp 512] [--pp-reps 2] [--json out.jsonl]\n");
}

}  // namespace

int main(int argc, char** argv) {
    std::string zvd_path, json_path = "kernel_results.jsonl";
    std::vector<std::pair<std::string, std::string>> ggml_models;
    std::vector<int> threads{1};
    int tg_reps = 5, pp = 512, pp_reps = 2;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto next = [&]() -> const char* { return (i + 1 < argc) ? argv[++i] : ""; };
        if (a == "--zvd") zvd_path = next();
        else if (a == "--ggml") {
            std::string s = next();
            const size_t e = s.find('=');
            if (e == std::string::npos) ggml_models.push_back({s, s});
            else ggml_models.push_back({s.substr(0, e), s.substr(e + 1)});
        } else if (a == "--threads") threads = parse_threads(next());
        else if (a == "--tg-reps") tg_reps = std::atoi(next());
        else if (a == "--pp") pp = std::atoi(next());
        else if (a == "--pp-reps") pp_reps = std::atoi(next());
        else if (a == "--json") json_path = next();
        else { usage(); return 2; }
    }
    if (zvd_path.empty() || threads.empty()) { usage(); return 2; }

    ggml_cpu_init();
    FILE* js = std::fopen(json_path.c_str(), "w");
    if (!js) { std::perror("json"); return 2; }

    std::printf("%-12s %6s %8s | %4s | %12s %12s | %12s\n", "format", "bpw", "", "thr", "tg ms/token", "tg tok/s", "pp tok/s");

    auto emit = [&](const char* fmt, double bpw, const std::string& note, int thr, double tg_ms, double pp_ms) {
        const double tg_tps = 1000.0 / tg_ms;
        const double pp_tps = pp_ms > 0 ? pp * 1000.0 / pp_ms : 0.0;
        std::printf("%-12s %6.2f %8s | %4d | %12.2f %12.1f | %12.1f\n", fmt, bpw, "", thr, tg_ms, tg_tps, pp_tps);
        std::fprintf(js,
            "{\"format\":\"%s\",\"bpw\":%.4f,\"note\":\"%s\",\"threads\":%d,\"tg_ms\":%.4f,\"tg_tok_s\":%.3f,"
            "\"pp_batch\":%d,\"pp_ms\":%.3f,\"pp_tok_s\":%.3f}\n",
            fmt, bpw, note.c_str(), thr, tg_ms, tg_tps, pp, pp_ms, pp_tps);
        std::fflush(js);
        std::fflush(stdout);
    };

    // ---- ggml formats ----
    for (const auto& gm : ggml_models) {
        Model m;
        if (!load_model(gm.second, m)) return 1;
        const double bpw = m.bytes * 8.0 / m.elems;
        std::fprintf(stderr, "[ggml] %s: %zu matrices, %d layers, tensor types: %s\n",
                     gm.first.c_str(), m.mats.size(), m.n_layers, m.types.c_str());
        for (int thr : threads) {
            ggml_threadpool_params tpp = ggml_threadpool_params_default(thr);
            ggml_threadpool* tp = ggml_threadpool_new(&tpp);
            const double tg = ggml_tg_ms(m, thr, tg_reps, tp);
            const double ppm = pp > 0 ? ggml_pp_ms(m, thr, pp, pp_reps, tp) : 0.0;
            ggml_threadpool_free(tp);
            emit(gm.first.c_str(), bpw, m.types, thr, tg, ppm);
        }
        free_model(m);
    }

    // ---- ZVD ----
    {
        Model f16;
        if (!load_model(zvd_path, f16)) return 1;
        std::vector<ZvdMat> zm;
        double bits = 0, elems = 0, zf = 0;
        bool exact = false;
        if (!build_zvd(f16, zm, bits, elems, zf, exact)) return 1;
        free_model(f16);
        const double bpw = bits / elems;
        char note[160];
        std::snprintf(note, sizeof(note), "LGZ-4 blk64 max/2, zeros %.1f%%, kernel exact vs int reference: %s",
                      zf * 100.0, exact ? "YES" : "NO");
        std::fprintf(stderr, "[zvd] %zu matrices packed; %s\n", zm.size(), note);
        for (int thr : threads) {
            const double tg = zvd_ms(zm, thr, 1, tg_reps);
            const double ppm = pp > 0 ? zvd_ms(zm, thr, pp, pp_reps) : 0.0;
            emit("ZVD_LGZ4", bpw, note, thr, tg, ppm);
        }
        if (!exact) {
            std::fprintf(stderr, "ZVD kernel result differs from the integer reference!\n");
            std::fclose(js);
            return 3;
        }
    }
    std::fclose(js);
    return 0;
}
