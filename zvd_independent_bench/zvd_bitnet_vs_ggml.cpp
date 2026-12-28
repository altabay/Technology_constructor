// ============================================================================
// zvd_bitnet_vs_ggml.cpp
// Independent speed check on the REAL ternary weights of microsoft/bitnet-b1.58-2B-4T:
// all 210 linear matrices with their real shapes (q, k, v, o, gate, up, down x 30 layers).
//
// Competitors, built from the official Microsoft BitNet repository (bitnet.cpp), whose
// ggml contains all three ternary formats:
//   I2_S   - Microsoft's own format and kernel (official x86 path of bitnet.cpp)
//   TQ2_0  - llama.cpp ternary format, 2.06 bits per weight
//   TQ1_0  - llama.cpp ternary format, 1.69 bits per weight
// ZVD side: the "polar" ternary format and kernel that Vladimir uses in
//   13.12_zvd_bitnet_158_duel.cpp (pack_matrix_polar_zero1, quantize_activations_cube27_polar,
//   prepare_polar_u8_xor80, kernels::eval_polar_zero1_rows_3x8), unchanged.
//
// Every engine gets the same float activations and quantizes them itself, as in inference;
// that time is included. Batch 1 = one user generating a token; batch 64 = Vladimir's
// "64 agents"; batch 512 = prompt processing.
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

#include "13.12_zvd_120_accelerator.hpp"

#include <omp.h>

#if defined(__AVX512F__) && defined(__AVX512BW__) && defined(__AVX512VNNI__)
constexpr bool kZvdFastPath = true;   // ZVD's AVX-512 VNNI kernel is compiled in
#else
constexpr bool kZvdFastPath = false;  // only ZVD's scalar fallback exists for this CPU
#endif

namespace {

using Clock = std::chrono::steady_clock;

struct Mat {
    std::string name;
    uint32_t rows{0}, cols{0};
    float scale{1.0f};
    const int8_t* w{nullptr};
    int layer{0};
};

double median(std::vector<double> v) {
    std::sort(v.begin(), v.end());
    return v[v.size() / 2];
}

std::vector<int> parse_list(const char* s) {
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

bool load_bank(const char* path, std::vector<int8_t>& data, std::vector<Mat>& mats) {
    FILE* f = std::fopen(path, "rb");
    if (!f) { std::perror(path); return false; }
    char magic[4];
    uint32_t n = 0;
    if (std::fread(magic, 1, 4, f) != 4 || std::memcmp(magic, "BNK2", 4) != 0 || std::fread(&n, 4, 1, f) != 1) {
        std::fprintf(stderr, "bad bank header\n");
        return false;
    }
    mats.resize(n);
    size_t total = 0;
    for (auto& m : mats) {
        char name[48];
        uint32_t rc[2];
        float s;
        if (std::fread(name, 1, 48, f) != 48 || std::fread(rc, 4, 2, f) != 2 || std::fread(&s, 4, 1, f) != 1) return false;
        name[47] = 0;
        m.name = name;
        m.rows = rc[0];
        m.cols = rc[1];
        m.scale = s;
        m.layer = std::atoi(m.name.c_str() + 4);
        total += static_cast<size_t>(m.rows) * m.cols;
    }
    data.resize(total);
    if (std::fread(data.data(), 1, total, f) != total) { std::fprintf(stderr, "short bank\n"); return false; }
    std::fclose(f);
    size_t off = 0;
    for (auto& m : mats) {
        m.w = data.data() + off;
        off += static_cast<size_t>(m.rows) * m.cols;
    }
    return true;
}

void fill_x(std::vector<float>& x, uint32_t seed) {
    std::mt19937 g(seed);
    std::normal_distribution<float> d(0.0f, 1.0f);
    for (auto& v : x) v = d(g);
}

// ----------------------------------------------------------------------------
// ggml side
// ----------------------------------------------------------------------------
struct GgmlBank {
    ggml_context* ctx{nullptr};
    std::vector<ggml_tensor*> w;
    double bytes{0};
};

bool build_ggml(const std::vector<Mat>& mats, ggml_type type, GgmlBank& gb) {
    size_t mem = 1 << 20;
    for (const auto& m : mats) {
        mem += std::max<size_t>(ggml_row_size(type, m.cols) * m.rows, static_cast<size_t>(m.rows) * m.cols / 4 + 64) +
               ggml_tensor_overhead() + 256;
    }
    ggml_init_params ip{};
    ip.mem_size = mem;
    ip.no_alloc = false;
    gb.ctx = ggml_init(ip);
    if (!gb.ctx) return false;
    gb.w.resize(mats.size());
    for (size_t i = 0; i < mats.size(); ++i) {
        gb.w[i] = ggml_new_tensor_2d(gb.ctx, type, mats[i].cols, mats[i].rows);
        gb.bytes += static_cast<double>(ggml_nbytes(gb.w[i]));
    }
    bool ok = true;
#pragma omp parallel
    {
        std::vector<float> f;
#pragma omp for schedule(dynamic)
        for (int64_t i = 0; i < static_cast<int64_t>(mats.size()); ++i) {
            const Mat& m = mats[i];
            const size_t n = static_cast<size_t>(m.rows) * m.cols;
            if (type == GGML_TYPE_I2_S) {
                // Pack exactly as Microsoft's converter does (utils/convert-hf-to-gguf-bitnet.py,
                // quantize_to_i2_s): blocks of 128 values, 4 groups of 32 interleaved into 32 bytes,
                // code = ternary + 1, then an f32 scale in a 32-byte tail. The C quantize_i2_s that
                // ggml links here writes a plain linear layout the x86 kernel does not read, so it
                // must not be used (it gives cosine ~0.01).
                uint8_t* q = static_cast<uint8_t*>(gb.w[i]->data);
                std::memset(q, 0, n / 4 + 32);
                for (size_t b = 0; b < n / 128; ++b)
                    for (int g = 0; g < 4; ++g)
                        for (int j = 0; j < 32; ++j)
                            q[b * 32 + j] |= static_cast<uint8_t>((m.w[b * 128 + g * 32 + j] + 1) << (6 - 2 * g));
                const float one = 1.0f;
                std::memcpy(q + n / 4, &one, 4);
                continue;
            }
            f.resize(n);
            for (size_t k = 0; k < n; ++k) f[k] = static_cast<float>(m.w[k]);  // exact ternary, scale 1
            const size_t got = ggml_quantize_chunk(type, f.data(), gb.w[i]->data, 0, m.rows, m.cols, nullptr);
            if (got == 0) {
#pragma omp critical
                ok = false;
            }
        }
    }
    return ok;
}

// One "step" = every matrix multiplied once by a batch of B activation vectors.
// B <= 64: one graph with all matrices; larger B: one graph per layer (bounded memory).
double ggml_step_ms(const std::vector<Mat>& mats, const GgmlBank& gb, int batch, int threads, int reps,
                    ggml_threadpool* tp, std::vector<float>* sample_out) {
    std::vector<int> layers;
    for (const auto& m : mats) if (layers.empty() || layers.back() != m.layer) layers.push_back(m.layer);
    const bool per_layer = batch > 64;
    std::vector<std::vector<size_t>> groups;
    if (per_layer) {
        for (int l : layers) {
            std::vector<size_t> g;
            for (size_t i = 0; i < mats.size(); ++i) if (mats[i].layer == l) g.push_back(i);
            groups.push_back(g);
        }
    } else {
        std::vector<size_t> g;
        for (size_t i = 0; i < mats.size(); ++i) g.push_back(i);
        groups.push_back(g);
    }
    struct Built { ggml_context* ctx; ggml_cgraph* gf; ggml_tensor* first_out; };
    std::vector<Built> built;
    for (const auto& g : groups) {
        std::map<uint32_t, int> cols;
        double out = 0;
        for (size_t i : g) { cols[mats[i].cols] = 1; out += static_cast<double>(mats[i].rows) * batch * 4; }
        double in = 0;
        for (auto& kv : cols) in += static_cast<double>(kv.first) * batch * 4;
        ggml_init_params ip{};
        ip.mem_size = static_cast<size_t>(out + in) + ggml_graph_overhead_custom(4096, false) +
                      (g.size() * 2 + 16) * ggml_tensor_overhead() + 4096;
        ip.no_alloc = false;
        ggml_context* ctx = ggml_init(ip);
        std::map<uint32_t, ggml_tensor*> xs;
        for (auto& kv : cols) {
            ggml_tensor* x = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, kv.first, batch);
            std::vector<float> v(static_cast<size_t>(kv.first) * batch);
            fill_x(v, kv.first);
            std::memcpy(x->data, v.data(), v.size() * sizeof(float));
            xs[kv.first] = x;
        }
        ggml_cgraph* gf = ggml_new_graph_custom(ctx, 4096, false);
        ggml_tensor* first = nullptr;
        for (size_t i : g) {
            ggml_tensor* y = ggml_mul_mat(ctx, gb.w[i], xs[mats[i].cols]);
            if (!first) first = y;
            ggml_build_forward_expand(gf, y);
        }
        built.push_back({ctx, gf, first});
    }
    std::vector<uint8_t> work;
    auto run = [&]() {
        const auto t0 = Clock::now();
        for (auto& b : built) {
            ggml_cplan plan = ggml_graph_plan(b.gf, threads, tp);
            if (work.size() < plan.work_size) work.resize(plan.work_size);
            plan.work_data = work.data();
            ggml_graph_compute(b.gf, &plan);
        }
        return std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
    };
    run();
    std::vector<double> t;
    for (int r = 0; r < reps; ++r) t.push_back(run());
    if (sample_out) {
        const ggml_tensor* y = built[0].first_out;
        sample_out->assign(static_cast<const float*>(y->data), static_cast<const float*>(y->data) + ggml_nelements(y));
    }
    for (auto& b : built) ggml_free(b.ctx);
    return median(t);
}

// ----------------------------------------------------------------------------
// ZVD side (same calls as 13.12_zvd_bitnet_158_duel.cpp)
// ----------------------------------------------------------------------------
struct ZvdBank {
    std::vector<zvd::accel120::ZvdPolarZero1Matrix> pm;
    double bytes{0};
};

bool build_zvd(const std::vector<Mat>& mats, ZvdBank& zb) {
    zb.pm.resize(mats.size());
    bool ok = true;
#pragma omp parallel for schedule(dynamic)
    for (int64_t i = 0; i < static_cast<int64_t>(mats.size()); ++i) {
        auto& p = zb.pm[i];
        if (!zvd::accel120::pack_matrix_polar_zero1(mats[i].w, mats[i].rows, mats[i].cols, p) ||
            !zvd::accel120::verify_polar_zero1_kirchhoff(p)) {
#pragma omp critical
            ok = false;
            continue;
        }
        if (kZvdFastPath && !p.brusentsov_3x256_tiles.empty()) {
            std::vector<zvd::accel120::PolarZeroQuantum64>().swap(p.quanta);  // as in the duel: keep tiles only
        }
    }
    for (auto& p : zb.pm) {
        zb.bytes += static_cast<double>(p.brusentsov_3x256_tiles.empty()
                                            ? p.quanta.size() * sizeof(zvd::accel120::PolarZeroQuantum64)
                                            : p.brusentsov_3x256_tiles.size()) +
                    p.row_kirchhoff_sums.size() * sizeof(int32_t);
    }
    return ok;
}

struct ZvdActs {
    std::vector<int8_t> q;
    std::vector<uint8_t> u8;
    std::vector<float> scales;
};

void zvd_prepare(const std::vector<float>& x, uint32_t batch, uint32_t cols, ZvdActs& a, int threads) {
    a.q.resize(static_cast<size_t>(batch) * cols);
    a.u8.resize(a.q.size());
    a.scales.resize(batch);
#pragma omp parallel for schedule(static) num_threads(threads)
    for (int64_t b = 0; b < static_cast<int64_t>(batch); ++b) {
        const size_t off = static_cast<size_t>(b) * cols;
        zvd::accel120::quantize_activations_cube27_polar(x.data() + off, 1u, cols, a.q.data() + off, a.scales.data() + b);
        zvd::accel120::prepare_polar_u8_xor80(a.q.data() + off, cols, a.u8.data() + off);
    }
}

void zvd_eval_all(const std::vector<Mat>& mats, const ZvdBank& zb, std::map<uint32_t, ZvdActs>& acts,
                  uint32_t batch, int threads, std::vector<float>& out, uint64_t& barrier) {
    uint64_t acc = 0;
    for (uint32_t b0 = 0; b0 < batch; b0 += 64) {
        const uint32_t agents = std::min<uint32_t>(64u, batch - b0);
#pragma omp parallel num_threads(threads) reduction(^ : acc)
        {
            const uint32_t tid = static_cast<uint32_t>(omp_get_thread_num());
            const uint32_t nth = static_cast<uint32_t>(omp_get_num_threads());
            for (size_t m = 0; m < mats.size(); ++m) {
                const uint32_t rows = mats[m].rows, cols = mats[m].cols;
                const uint32_t tiles3 = (rows + 2u) / 3u;
                const uint32_t r0 = std::min(rows, 3u * ((tid * tiles3) / nth));
                const uint32_t r1 = std::min(rows, 3u * (((tid + 1u) * tiles3) / nth));
                if (r0 >= r1) continue;
                const ZvdActs& a = acts.at(cols);
                zvd::accel120::kernels::eval_polar_zero1_rows_3x8(
                    zb.pm[m], r0, r1, a.u8.data() + static_cast<size_t>(b0) * cols, agents, cols,
                    1.0f, a.scales.data() + b0, nullptr, rows,
                    out.data() + static_cast<size_t>(b0) * rows, rows, &acc);
            }
        }
    }
    barrier ^= acc;
}

double zvd_step_ms(const std::vector<Mat>& mats, const ZvdBank& zb, int batch, int threads, int reps,
                   std::vector<float>* sample_out) {
    std::map<uint32_t, std::vector<float>> xs;
    uint32_t max_rows = 0;
    for (const auto& m : mats) {
        max_rows = std::max(max_rows, m.rows);
        if (!xs.count(m.cols)) {
            std::vector<float> v(static_cast<size_t>(m.cols) * batch);
            fill_x(v, m.cols);
            xs[m.cols] = std::move(v);
        }
    }
    std::vector<float> out(static_cast<size_t>(max_rows) * batch);
    std::map<uint32_t, ZvdActs> acts;
    uint64_t barrier = 0;
    auto run = [&]() {
        const auto t0 = Clock::now();
        for (auto& kv : xs) zvd_prepare(kv.second, batch, kv.first, acts[kv.first], threads);
        zvd_eval_all(mats, zb, acts, batch, threads, out, barrier);
        return std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
    };
    std::vector<double> t;
    if (reps > 1) run();  // warm-up
    for (int r = 0; r < reps; ++r) t.push_back(run());
    if (sample_out) {  // output of matrix 0 for the whole batch
        std::vector<Mat> one{mats[0]};
        ZvdBank z1;
        z1.pm.push_back(zb.pm[0]);
        std::vector<float> o(static_cast<size_t>(mats[0].rows) * batch);
        zvd_eval_all(one, z1, acts, batch, threads, o, barrier);
        *sample_out = o;
    }
    if (barrier == 0x12345) std::printf(" ");
    return median(t);
}

// Exactness: the ZVD integer result must equal a plain integer dot product on ZVD's own
// quantized activations.
bool zvd_exact_check(const Mat& m, const zvd::accel120::ZvdPolarZero1Matrix& pm) {
    const uint32_t batch = 64;
    std::vector<float> x(static_cast<size_t>(m.cols) * batch);
    fill_x(x, 99);
    ZvdActs a;
    zvd_prepare(x, batch, m.cols, a, 1);
    std::vector<int32_t> y(static_cast<size_t>(batch) * m.rows, 0);
    uint64_t acc = 0;
    zvd::accel120::kernels::eval_polar_zero1_rows_3x8(pm, 0, m.rows, a.u8.data(), batch, m.cols, 1.0f,
                                                      a.scales.data(), y.data(), m.rows, nullptr, 0, &acc);
    for (uint32_t b = 0; b < batch; ++b)
        for (uint32_t r = 0; r < m.rows; ++r) {
            int32_t s = 0;
            const int8_t* wr = m.w + static_cast<size_t>(r) * m.cols;
            const int8_t* xb = a.q.data() + static_cast<size_t>(b) * m.cols;
            for (uint32_t c = 0; c < m.cols; ++c) s += int32_t(wr[c]) * xb[c];
            if (s != y[static_cast<size_t>(b) * m.rows + r]) return false;
        }
    return true;
}

double cosine(const std::vector<float>& a, const std::vector<float>& b) {
    double d = 0, na = 0, nb = 0;
    const size_t n = std::min(a.size(), b.size());
    for (size_t i = 0; i < n; ++i) { d += double(a[i]) * b[i]; na += double(a[i]) * a[i]; nb += double(b[i]) * b[i]; }
    return d / std::sqrt(na * nb + 1e-30);
}

ggml_type type_by_name(const std::string& s) {
    for (int t = 0; t < GGML_TYPE_COUNT; ++t) {
        const char* n = ggml_type_name(static_cast<ggml_type>(t));
        if (n && strcasecmp(n, s.c_str()) == 0) return static_cast<ggml_type>(t);
    }
    return GGML_TYPE_COUNT;
}

}  // namespace

int main(int argc, char** argv) {
    const char* bank_path = nullptr;
    std::string formats = "I2_S,TQ2_0,TQ1_0", json_path = "bitnet_kernels.jsonl";
    std::vector<int> threads{1}, batches{1, 64, 512};
    int layers_limit = 0;
    std::string only;  // e.g. "gate_proj,up_proj,down_proj" = only the MLP matrices, as in Vladimir's duel
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto next = [&]() -> const char* { return (i + 1 < argc) ? argv[++i] : ""; };
        if (a == "--bank") bank_path = next();
        else if (a == "--formats") formats = next();
        else if (a == "--threads") threads = parse_list(next());
        else if (a == "--batches") batches = parse_list(next());
        else if (a == "--json") json_path = next();
        else if (a == "--layers") layers_limit = std::atoi(next());
        else if (a == "--only") only = next();
        else {
            std::fprintf(stderr, "usage: zvd_bitnet_vs_ggml --bank bank.bin [--formats I2_S,TQ2_0,TQ1_0] "
                                 "[--threads 1,4] [--batches 1,64,512] [--json out.jsonl] [--layers N] [--only gate_proj,up_proj,down_proj]\n");
            return 2;
        }
    }
    if (!bank_path) { std::fprintf(stderr, "--bank is required\n"); return 2; }
    ggml_cpu_init();

    std::vector<int8_t> data;
    std::vector<Mat> mats;
    if (!load_bank(bank_path, data, mats)) return 1;
    if (layers_limit > 0) {
        std::vector<Mat> keep;
        for (auto& m : mats) if (m.layer < layers_limit) keep.push_back(m);
        mats.swap(keep);
    }
    if (!only.empty()) {
        std::vector<Mat> keep;
        for (auto& m : mats) {
            size_t p0 = 0;
            while (p0 <= only.size()) {
                size_t q0 = only.find(',', p0);
                if (q0 == std::string::npos) q0 = only.size();
                const std::string key = only.substr(p0, q0 - p0);
                if (!key.empty() && m.name.find(key) != std::string::npos) { keep.push_back(m); break; }
                p0 = q0 + 1;
            }
        }
        mats.swap(keep);
    }
    if (mats.empty()) { std::fprintf(stderr, "no matrices selected\n"); return 2; }
    double elems = 0;
    for (auto& m : mats) elems += static_cast<double>(m.rows) * m.cols;
    std::fprintf(stderr, "[bank] %zu matrices, %.3f G weights\n", mats.size(), elems / 1e9);

    FILE* js = std::fopen(json_path.c_str(), "w");
    if (!js) { std::perror("json"); return 2; }
    auto reps_for = [](int b) { return b >= 512 ? 3 : (b >= 64 ? 5 : 9); };
    auto emit = [&](const char* fmt, double bpw, int thr, int batch, double ms, const char* note) {
        const double tok_s = batch * 1000.0 / ms;
        const double gops = 2.0 * elems * batch / (ms * 1e6);
        std::printf("%-8s bpw %5.2f | threads %2d | batch %4d | %9.2f ms/step | %9.1f tok/s | %8.1f GOPS\n",
                    fmt, bpw, thr, batch, ms, tok_s, gops);
        std::fprintf(js, "{\"format\":\"%s\",\"bpw\":%.4f,\"threads\":%d,\"batch\":%d,\"ms\":%.4f,\"tok_s\":%.3f,"
                         "\"gops\":%.3f,\"note\":\"%s\"}\n", fmt, bpw, thr, batch, ms, tok_s, gops, note);
        std::fflush(js);
        std::fflush(stdout);
    };

    // ZVD first (its packing does not depend on ggml)
    ZvdBank zb;
    if (!build_zvd(mats, zb)) { std::fprintf(stderr, "ZVD packing failed\n"); return 1; }
    const bool exact = zvd_exact_check(mats[0], zb.pm[0]);
    std::fprintf(stderr, "[zvd] packed, %.3f bits/weight, kernel exact vs integer reference: %s, %s\n",
                 zb.bytes * 8 / elems, exact ? "YES" : "NO",
                 kZvdFastPath ? "AVX-512 VNNI kernel" : "NO AVX-512 VNNI on this CPU -> ZVD scalar fallback");
    if (!kZvdFastPath)
        std::fprintf(stderr, "[zvd] WARNING: ZVD runs its scalar fallback here; batch > 64 is skipped and only "
                             "1 repetition is timed. Run on a CPU with avx512_vnni for ZVD's real speed.\n");
    std::vector<float> zvd_sample;
    for (int thr : threads)
        for (int b : batches) {
            if (!kZvdFastPath && b > 64) continue;
            const double ms = zvd_step_ms(mats, zb, b, thr, kZvdFastPath ? reps_for(b) : 1,
                                          (b == 64 && thr == threads.back()) ? &zvd_sample : nullptr);
            emit("ZVD", zb.bytes * 8 / elems, thr, b, ms,
                 kZvdFastPath ? (exact ? "exact=YES avx512vnni" : "exact=NO avx512vnni")
                              : (exact ? "exact=YES scalar_fallback" : "exact=NO scalar_fallback"));
        }

    // ggml formats
    size_t p = 0;
    while (p < formats.size()) {
        size_t q = formats.find(',', p);
        if (q == std::string::npos) q = formats.size();
        const std::string f = formats.substr(p, q - p);
        p = q + 1;
        const ggml_type t = type_by_name(f);
        if (t == GGML_TYPE_COUNT) { std::fprintf(stderr, "unknown ggml type %s\n", f.c_str()); continue; }
        GgmlBank gb;
        if (!build_ggml(mats, t, gb)) { std::fprintf(stderr, "quantization to %s failed\n", f.c_str()); return 1; }
        std::vector<float> sample;
        for (int thr : threads) {
            ggml_threadpool_params tpp = ggml_threadpool_params_default(thr);
            ggml_threadpool* tp = ggml_threadpool_new(&tpp);
            for (int b : batches) {
                const double ms = ggml_step_ms(mats, gb, b, thr, reps_for(b), tp,
                                               (b == 64 && thr == threads.back()) ? &sample : nullptr);
                char note[96] = "";
                if (!sample.empty() && !zvd_sample.empty() && b == 64 && thr == threads.back())
                    std::snprintf(note, sizeof(note), "cos_vs_zvd=%.6f", cosine(sample, zvd_sample));
                emit(ggml_type_name(t), gb.bytes * 8 / elems, thr, b, ms, note);
            }
            ggml_threadpool_free(tp);
        }
        ggml_free(gb.ctx);
    }
    std::fclose(js);
    return exact ? 0 : 3;
}
