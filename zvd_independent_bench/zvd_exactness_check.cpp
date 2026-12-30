// ============================================================================
// zvd_exactness_check.cpp
// Checks in a few seconds whether the three kernels of 13.12_zvd_120_accelerator.hpp compute the
// right answer: every output must equal a plain integer dot product of the same weights and the
// same quantized inputs. Only functions from the header are used, including Vladimir's own
// reference check for LGZ-4 (verify_lgz4_batch_exact).
//
//   Mode 1  BinaryLgz4         pack_matrix_lgz4        + eval_lgz4_batch          (weights -2..2)
//   Mode 2  TernaryPolarZero1  pack_matrix_polar_zero1 + eval_polar_zero1_batch   (weights -1..1)
//   Mode 3  PentaryPolarZero2  pack_matrix_polar_zero2 + eval_polar_zero2_batch   (weights -2..2)
//
// Build and run from the root of the Technology_constructor repository:
//   g++ -std=c++20 -O2 -march=native -fopenmp -I . zvd_exactness_check.cpp -o zvd_exactness_check
//   ./zvd_exactness_check            (exit code 0 = all exact, 1 = something is wrong)
// ============================================================================
#include "13.12_zvd_120_accelerator.hpp"

#include <cmath>
#include <cstdio>
#include <random>
#include <vector>

using namespace zvd::accel120;

namespace {

struct Shape { uint32_t rows, cols; };
const Shape kShapes[] = {{192, 256}, {768, 2560}, {2560, 6912}, {1536, 8960}};
int g_fail = 0, g_total = 0;

void report(const char* mode, const Shape& s, int batch, bool ran, bool extra_ok, const std::vector<int8_t>& w,
            const std::vector<int8_t>& xq, const std::vector<int32_t>& y, bool y_is_batch_major) {
    size_t wrong = 0;
    double dot = 0, ny = 0, nr = 0;
    for (int b = 0; b < batch; ++b)
        for (uint32_t r = 0; r < s.rows; ++r) {
            int64_t ref = 0;
            for (uint32_t c = 0; c < s.cols; ++c)
                ref += int64_t(w[static_cast<size_t>(r) * s.cols + c]) * xq[static_cast<size_t>(b) * s.cols + c];
            const int64_t got = y_is_batch_major ? y[static_cast<size_t>(b) * s.rows + r]
                                                 : y[static_cast<size_t>(r) * batch + b];
            wrong += (got != ref);
            dot += double(got) * double(ref);
            ny += double(got) * double(got);
            nr += double(ref) * double(ref);
        }
    const bool ok = ran && extra_ok && wrong == 0;
    std::printf("%-20s %5ux%-5u batch %-3d %-5s wrong %zu / %zu  cosine %.4f\n", mode, s.rows, s.cols, batch,
                ok ? "PASS" : "FAIL", wrong, static_cast<size_t>(s.rows) * batch, dot / std::sqrt(ny * nr + 1e-30));
    g_fail += !ok;
    ++g_total;
}

std::vector<int8_t> rand_w(std::mt19937& g, size_t n, int lo, int hi) {
    std::vector<int8_t> w(n);
    for (auto& v : w) v = (g() % 2) ? 0 : static_cast<int8_t>(lo + static_cast<int>(g() % (hi - lo + 1)));
    return w;
}

std::vector<int8_t> rand_x(std::mt19937& g, size_t n) {
    std::vector<int8_t> x(n);
    for (auto& v : x) v = static_cast<int8_t>(static_cast<int>(g() % 127) - 63);
    return x;
}

}  // namespace

int main() {
    std::printf("%-20s %-11s %-9s %-5s\n", "mode", "matrix", "batch", "result");
    for (const Shape& s : kShapes) {
        for (int batch : {1, 64}) {
            std::mt19937 g(2026 + s.rows + batch);
            {   // Mode 1: LGZ-4
                auto w = rand_w(g, static_cast<size_t>(s.rows) * s.cols, -2, 2);
                auto x = rand_x(g, static_cast<size_t>(batch) * s.cols);
                ZvdLgz4Matrix m;
                const bool pk = pack_matrix_lgz4(w.data(), s.rows, s.cols, m);
                std::vector<int32_t> y(static_cast<size_t>(batch) * s.rows, 0);
                const bool ran = pk && eval_lgz4_batch(m, x.data(), batch, y.data());
                const bool own = ran && verify_lgz4_batch_exact(w.data(), x.data(), y.data(), batch, s.cols, s.rows, 0);
                report("1 BinaryLgz4", s, batch, ran, own, w, x, y, true);
            }
            {   // Mode 2: ternary polar zero
                auto w = rand_w(g, static_cast<size_t>(s.rows) * s.cols, -1, 1);
                auto x = rand_x(g, static_cast<size_t>(batch) * s.cols);
                std::vector<uint8_t> xu(x.size());
                prepare_polar_u8_xor80(x.data(), x.size(), xu.data());
                ZvdPolarZero1Matrix m;
                const bool pk = pack_matrix_polar_zero1(w.data(), s.rows, s.cols, m);
                std::vector<float> sc(batch, 1.0f);
                std::vector<int32_t> y(static_cast<size_t>(batch) * s.rows, 0);
                const bool ran = pk && eval_polar_zero1_batch(m, xu.data(), batch, s.cols, 1.0f, sc.data(), y.data(), s.rows);
                report("2 TernaryPolarZero1", s, batch, ran, true, w, x, y, true);
            }
            {   // Mode 3: pentary double polar zero
                auto w = rand_w(g, static_cast<size_t>(s.rows) * s.cols, -2, 2);
                auto x = rand_x(g, static_cast<size_t>(batch) * s.cols);
                std::vector<uint8_t> xu(x.size());
                prepare_polar_u8_xor80(x.data(), x.size(), xu.data());
                ZvdPolarZero2Matrix m;
                const bool pk = pack_matrix_polar_zero2(w.data(), s.rows, s.cols, m);
                std::vector<float> sc(batch, 1.0f);
                std::vector<int32_t> y(static_cast<size_t>(batch) * s.rows, 0);
                const bool ran = pk && eval_polar_zero2_batch(m, xu.data(), batch, s.cols, 1.0f, sc.data(), y.data(), s.rows);
                report("3 PentaryPolarZero2", s, batch, ran, true, w, x, y, true);
            }
        }
    }
    std::printf("\n%d of %d cases wrong. A correct kernel gives PASS and cosine 1.0000 everywhere.\n", g_fail, g_total);
    return g_fail ? 1 : 0;
}
