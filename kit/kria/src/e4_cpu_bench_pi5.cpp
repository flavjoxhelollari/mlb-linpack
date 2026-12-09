// e4_cpu_bench_pi5.cpp
// Raspberry Pi 5 port of the Jetson E9 CPU benchmark e4_cpu_bench.cpp
// (04_characterization/E4_cpu/src/e4_cpu_bench.cpp).
// The arithmetic is unchanged. Two patches only:
//   1. operand directory: --operands DIR or $MLB_OPERANDS_DIR (Jetson path hard-coded before);
//   2. the marker also records CLOCK_REALTIME start/end, for alignment with an external meter.
#include <cblas.h>
#include <openblas_config.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>
#include <time.h>
#include <vector>

constexpr int B = 256;
constexpr int D = 18;
constexpr int H = 32;
constexpr int K = 16;

static uint64_t mono_ns()
{
    timespec ts{};
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return uint64_t(ts.tv_sec) * 1000000000ULL + uint64_t(ts.tv_nsec);
}

// PATCH 2: wall clock, for alignment with an external instrument
static uint64_t realtime_ns()
{
    timespec ts{};
    clock_gettime(CLOCK_REALTIME, &ts);
    return uint64_t(ts.tv_sec) * 1000000000ULL + uint64_t(ts.tv_nsec);
}

static std::vector<float> read_f32(const std::string& path, size_t n)
{
    std::ifstream f(path, std::ios::binary);
    if (!f) throw std::runtime_error("cannot open " + path);
    std::vector<float> x(n);
    f.read(reinterpret_cast<char*>(x.data()), n * sizeof(float));
    if (!f) throw std::runtime_error("short read " + path);
    return x;
}

static void write_f32(const std::string& path, const std::vector<float>& x)
{
    std::ofstream f(path, std::ios::binary);
    if (!f) throw std::runtime_error("cannot create " + path);
    f.write(reinterpret_cast<const char*>(x.data()), x.size() * sizeof(float));
}

/* ============================================================
   Manual strict-FP32 implementation (unchanged)
   ============================================================ */
__attribute__((noinline))
static void manual_train_step(const float* X, const float* Y, const float* W, float eta, float* R, float* Wnext)
{
    for (int b = 0; b < B; ++b)
        for (int h = 0; h < H; ++h) {
            float acc = 0.0f;
            for (int d = 0; d < D; ++d) acc = __builtin_fmaf(X[b * D + d], W[d * H + h], acc);
            R[b * H + h] = acc - Y[b * H + h];
        }
    for (int d = 0; d < D; ++d)
        for (int h = 0; h < H; ++h) {
            float g = 0.0f;
            for (int b = 0; b < B; ++b) g = __builtin_fmaf(X[b * D + d], R[b * H + h], g);
            Wnext[d * H + h] = __builtin_fmaf(-eta, g, W[d * H + h]);
        }
}

__attribute__((noinline))
static void manual_infer_op(const float* Xbank, const float* W, float* Ybank, int k)
{
    const float* x = Xbank + k * D;
    float* y = Ybank + k * H;
    for (int h = 0; h < H; ++h) {
        float acc = 0.0f;
        for (int d = 0; d < D; ++d) acc = __builtin_fmaf(x[d], W[d * H + h], acc);
        y[h] = acc;
    }
}

/* ============================================================
   OpenBLAS implementation (unchanged)
   ============================================================ */
__attribute__((noinline))
static void openblas_train_step(const float* X, const float* Y, const float* W, float eta,
                                float* Z, float* R, float* G, float* Wnext)
{
    cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, B, H, D, 1.0f, X, D, W, H, 0.0f, Z, H);  // Z = XW
    for (int i = 0; i < B * H; ++i) R[i] = Z[i] - Y[i];                                              // R = Z - Y
    cblas_sgemm(CblasRowMajor, CblasTrans, CblasNoTrans, D, H, B, 1.0f, X, D, R, H, 0.0f, G, H);    // G = X^T R
    for (int i = 0; i < D * H; ++i) Wnext[i] = __builtin_fmaf(-eta, G[i], W[i]);                     // W1 = W - eta G
}

__attribute__((noinline))
static void openblas_infer_op(const float* Xbank, const float* W, float* Ybank, int k)
{
    const float* x = Xbank + k * D;
    float* y = Ybank + k * H;
    cblas_sgemv(CblasRowMajor, CblasTrans, D, H, 1.0f, W, H, x, 1, 0.0f, y, 1);                      // y = W^T x
}

int main(int argc, char** argv)
{
    try {
        std::string mode, impl, run_id = "run", marker_out, output_out, w1_out, operands_dir;
        int threads = 1;
        double target_seconds = 8.0, warmup_seconds = 2.0;

        for (int i = 1; i < argc; ++i) {
            std::string a = argv[i];
            auto value = [&]() -> std::string {
                if (i + 1 >= argc) throw std::runtime_error("missing value after " + a);
                return argv[++i];
            };
            if (a == "--mode") mode = value();
            else if (a == "--impl") impl = value();
            else if (a == "--threads") threads = std::stoi(value());
            else if (a == "--target-seconds") target_seconds = std::stod(value());
            else if (a == "--warmup-seconds") warmup_seconds = std::stod(value());
            else if (a == "--run-id") run_id = value();
            else if (a == "--marker-out") marker_out = value();
            else if (a == "--output-out") output_out = value();
            else if (a == "--w1-out") w1_out = value();
            else if (a == "--operands") operands_dir = value();                  // PATCH 1
            else throw std::runtime_error("unknown argument " + a);
        }
        if (mode != "train" && mode != "infer") throw std::runtime_error("--mode must be train or infer");
        if (impl != "manual" && impl != "openblas") throw std::runtime_error("--impl must be manual or openblas");
        if (threads < 1 || threads > 8) throw std::runtime_error("--threads must be 1..8");
        if (impl == "manual" && threads != 1) throw std::runtime_error("manual implementation is single-threaded");

        openblas_set_num_threads(threads);

        // PATCH 1: operand directory
        std::string can = operands_dir;
        if (can.empty()) {
            const char* env = std::getenv("MLB_OPERANDS_DIR");
            if (env) can = env;
        }
        if (can.empty()) throw std::runtime_error("set --operands DIR or MLB_OPERANDS_DIR");

        auto X  = read_f32(can + "/X.f32le.bin", B * D);
        auto Y  = read_f32(can + "/Y.f32le.bin", B * H);
        auto W0 = read_f32(can + "/W0.f32le.bin", D * H);
        auto WI = read_f32(can + "/W_infer.f32le.bin", D * H);
        auto XB = read_f32(can + "/X_infer_bank.f32le.bin", K * D);
        auto eta_buf = read_f32(can + "/eta_eff.f32le.bin", 1);
        const float eta = eta_buf[0];

        std::vector<float> WA(D * H), WB(D * H), Z(B * H), R(B * H), G(D * H), YB(K * H);

        auto train_step = [&](const float* w, float* wn) {
            if (impl == "manual") manual_train_step(X.data(), Y.data(), w, eta, R.data(), wn);
            else openblas_train_step(X.data(), Y.data(), w, eta, Z.data(), R.data(), G.data(), wn);
        };
        auto infer_op = [&](int k) {
            if (impl == "manual") manual_infer_op(XB.data(), WI.data(), YB.data(), k);
            else openblas_infer_op(XB.data(), WI.data(), YB.data(), k);
        };

        std::cout << "MODE=" << mode << "\nIMPL=" << impl << "\nTHREADS=" << threads
                  << "\nOPENBLAS_CONFIG=" << openblas_get_config() << "\n";

        uint64_t start_ns = 0, end_ns = 0, start_rt = 0, end_rt = 0;
        long long logical_ops = 0;

        if (mode == "train") {
            std::memcpy(WA.data(), W0.data(), D * H * sizeof(float));
            float* cur = WA.data(); float* next = WB.data();
            for (int i = 0; i < 32; ++i) { train_step(cur, next); std::swap(cur, next); }

            std::memcpy(WA.data(), W0.data(), D * H * sizeof(float));
            cur = WA.data(); next = WB.data();
            const int cal_steps = 128;
            uint64_t c0 = mono_ns();
            for (int i = 0; i < cal_steps; ++i) { train_step(cur, next); std::swap(cur, next); }
            uint64_t c1 = mono_ns();
            double cal_ns_per_step = double(c1 - c0) / cal_steps;
            long long warmup_steps = std::max<long long>(1, (long long)std::ceil(warmup_seconds * 1e9 / cal_ns_per_step));
            logical_ops = std::max<long long>(1, (long long)std::ceil(target_seconds * 1e9 / cal_ns_per_step));

            std::memcpy(WA.data(), W0.data(), D * H * sizeof(float));
            cur = WA.data(); next = WB.data();
            for (long long i = 0; i < warmup_steps; ++i) { train_step(cur, next); std::swap(cur, next); }

            std::memcpy(WA.data(), W0.data(), D * H * sizeof(float));   // reset once before the measured trajectory
            cur = WA.data(); next = WB.data();

            start_rt = realtime_ns(); start_ns = mono_ns();
            std::cout << "MARKER_START," << run_id << "," << start_ns << std::endl;
            for (long long i = 0; i < logical_ops; ++i) { train_step(cur, next); std::swap(cur, next); }
            end_ns = mono_ns(); end_rt = realtime_ns();
            std::cout << "MARKER_END," << run_id << "," << end_ns << std::endl;

            if (!output_out.empty()) write_f32(output_out, std::vector<float>(cur, cur + D * H));
            std::memcpy(WA.data(), W0.data(), D * H * sizeof(float));   // untimed one-step validator snapshot
            train_step(WA.data(), WB.data());
            if (!w1_out.empty()) write_f32(w1_out, WB);
        } else {
            for (int i = 0; i < 128; ++i) infer_op(i % K);
            const int cal_ops = 4096;
            uint64_t c0 = mono_ns();
            for (int i = 0; i < cal_ops; ++i) infer_op(i % K);
            uint64_t c1 = mono_ns();
            double cal_ns_per_op = double(c1 - c0) / cal_ops;
            long long warmup_ops = std::max<long long>(1, (long long)std::ceil(warmup_seconds * 1e9 / cal_ns_per_op));
            logical_ops = std::max<long long>(1, (long long)std::ceil(target_seconds * 1e9 / cal_ns_per_op));
            logical_ops = ((logical_ops + K - 1) / K) * K;               // whole 16-sample bank cycles
            warmup_ops = ((warmup_ops + K - 1) / K) * K;
            for (long long i = 0; i < warmup_ops; ++i) infer_op(i % K);

            start_rt = realtime_ns(); start_ns = mono_ns();
            std::cout << "MARKER_START," << run_id << "," << start_ns << std::endl;
            for (long long i = 0; i < logical_ops; ++i) infer_op(i % K);
            end_ns = mono_ns(); end_rt = realtime_ns();
            std::cout << "MARKER_END," << run_id << "," << end_ns << std::endl;

            std::fill(YB.begin(), YB.end(), 0.0f);                       // untimed validation bank
            for (int k = 0; k < K; ++k) infer_op(k);
            if (!output_out.empty()) write_f32(output_out, YB);
        }

        if (!marker_out.empty()) {
            std::ofstream f(marker_out);
            f << "run_id,mode,impl,threads,logical_ops,start_mono_ns,end_mono_ns,start_realtime_ns,end_realtime_ns\n";
            f << run_id << "," << mode << "," << impl << "," << threads << "," << logical_ops << ","
              << start_ns << "," << end_ns << "," << start_rt << "," << end_rt << "\n";
        }

        const double wall_ms = double(end_ns - start_ns) / 1e6;
        std::cout << std::setprecision(12) << "RESULT," << run_id << "," << mode << "," << impl << "," << threads << ","
                  << logical_ops << "," << wall_ms << "," << wall_ms * 1e6 / double(logical_ops) << ","
                  << double(logical_ops) / (wall_ms / 1000.0) << std::endl;
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "E4_FATAL: " << e.what() << std::endl;
        return 1;
    }
}
