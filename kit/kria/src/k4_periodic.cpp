// k4_periodic.cpp
// K4: the K1 reference work served as requests at a fixed period on the Kria KV260 CPU.
// The OpenBLAS training update and inference are copied unchanged from e4_cpu_bench_pi5.cpp.
// Each request runs N training updates that continue one trajectory, then one inference.
// Requests start on an absolute CLOCK_MONOTONIC schedule; the process sleeps between them.
#include <cblas.h>
#include <openblas_config.h>

#include <algorithm>
#include <cerrno>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <fstream>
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

static void sleep_until(uint64_t t_ns)
{
    timespec ts{};
    ts.tv_sec = time_t(t_ns / 1000000000ULL);
    ts.tv_nsec = long(t_ns % 1000000000ULL);
    while (clock_nanosleep(CLOCK_MONOTONIC, TIMER_ABSTIME, &ts, nullptr) == EINTR) {}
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

// Unchanged from e4_cpu_bench_pi5.cpp
__attribute__((noinline))
static void openblas_train_step(const float* X, const float* Y, const float* W, float eta,
                                float* Z, float* R, float* G, float* Wnext)
{
    cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, B, H, D, 1.0f, X, D, W, H, 0.0f, Z, H);
    for (int i = 0; i < B * H; ++i) R[i] = Z[i] - Y[i];
    cblas_sgemm(CblasRowMajor, CblasTrans, CblasNoTrans, D, H, B, 1.0f, X, D, R, H, 0.0f, G, H);
    for (int i = 0; i < D * H; ++i) Wnext[i] = __builtin_fmaf(-eta, G[i], W[i]);
}

// Unchanged from e4_cpu_bench_pi5.cpp
__attribute__((noinline))
static void openblas_infer_op(const float* Xbank, const float* W, float* Ybank, int k)
{
    const float* x = Xbank + k * D;
    float* y = Ybank + k * H;
    cblas_sgemv(CblasRowMajor, CblasTrans, D, H, 1.0f, W, H, x, 1, 0.0f, y, 1);
}

int main(int argc, char** argv)
{
    try {
        std::string operands, marker_out, output_out, w1_out, infer_out;
        long long updates = 0;
        int requests = 0, warmup_requests = 0;
        double period_s = 0.0, lead_s = 1.0;
        for (int i = 1; i < argc; ++i) {
            std::string a = argv[i];
            auto value = [&]() -> std::string {
                if (i + 1 >= argc) throw std::runtime_error("missing value after " + a);
                return argv[++i];
            };
            if (a == "--operands") operands = value();
            else if (a == "--updates") updates = std::stoll(value());
            else if (a == "--period-s") period_s = std::stod(value());
            else if (a == "--requests") requests = std::stoi(value());
            else if (a == "--warmup-requests") warmup_requests = std::stoi(value());
            else if (a == "--lead-s") lead_s = std::stod(value());
            else if (a == "--marker-out") marker_out = value();
            else if (a == "--output-out") output_out = value();
            else if (a == "--w1-out") w1_out = value();
            else if (a == "--infer-out") infer_out = value();
            else throw std::runtime_error("unknown argument " + a);
        }
        if (operands.empty() || marker_out.empty() || output_out.empty() || w1_out.empty() || infer_out.empty())
            throw std::runtime_error("--operands, --marker-out, --output-out, --w1-out and --infer-out are required");
        if (updates < 1 || requests < 1 || warmup_requests < 0 || period_s <= 0.0)
            throw std::runtime_error("--updates, --requests and --period-s must be positive");

        openblas_set_num_threads(1);
        auto X  = read_f32(operands + "/X.f32le.bin", B * D);
        auto Y  = read_f32(operands + "/Y.f32le.bin", B * H);
        auto W0 = read_f32(operands + "/W0.f32le.bin", D * H);
        auto WI = read_f32(operands + "/W_infer.f32le.bin", D * H);
        auto XB = read_f32(operands + "/X_infer_bank.f32le.bin", K * D);
        const float eta = read_f32(operands + "/eta_eff.f32le.bin", 1)[0];
        std::vector<float> WA(D * H), WB(D * H), Z(B * H), R(B * H), G(D * H), YB(K * H);
        auto train_step = [&](const float* w, float* wn) {
            openblas_train_step(X.data(), Y.data(), w, eta, Z.data(), R.data(), G.data(), wn);
        };

        std::memcpy(WA.data(), W0.data(), D * H * sizeof(float));
        float* cur = WA.data();
        float* next = WB.data();
        const uint64_t period_ns = uint64_t(period_s * 1e9);
        const uint64_t t0 = mono_ns() + uint64_t(lead_s * 1e9);
        const int total = warmup_requests + requests;
        std::vector<uint64_t> starts(total), ends(total);
        std::cout << "OPENBLAS_CONFIG=" << openblas_get_config() << std::endl;
        for (int r = 0; r < total; ++r) {
            sleep_until(t0 + uint64_t(r) * period_ns);
            starts[r] = mono_ns();
            for (long long i = 0; i < updates; ++i) { train_step(cur, next); std::swap(cur, next); }
            openblas_infer_op(XB.data(), WI.data(), YB.data(), r % K);
            ends[r] = mono_ns();
        }
        sleep_until(t0 + uint64_t(total) * period_ns);  // the last period runs to its end

        std::ofstream f(marker_out);
        f << "request,scored,period_start_mono_ns,period_end_mono_ns,start_mono_ns,end_mono_ns,overrun\n";
        for (int r = 0; r < total; ++r) {
            uint64_t ps = t0 + uint64_t(r) * period_ns, pe = ps + period_ns;
            f << r << "," << (r >= warmup_requests) << "," << ps << "," << pe << "," << starts[r] << ","
              << ends[r] << "," << (ends[r] > pe) << "\n";
        }
        write_f32(output_out, std::vector<float>(cur, cur + D * H));   // untimed validation outputs
        std::memcpy(WA.data(), W0.data(), D * H * sizeof(float));
        train_step(WA.data(), WB.data());
        write_f32(w1_out, WB);
        std::fill(YB.begin(), YB.end(), 0.0f);
        for (int k = 0; k < K; ++k) openblas_infer_op(XB.data(), WI.data(), YB.data(), k);
        write_f32(infer_out, YB);
        std::cout << "DONE," << total << " requests" << std::endl;
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "K4_FATAL: " << e.what() << std::endl;
        return 1;
    }
}
