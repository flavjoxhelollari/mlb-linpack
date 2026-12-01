// Fixed-count OpenBLAS port. The archived Pi executable uses duration targets.
#include "bench.hpp"
#include <algorithm>
#include <cblas.h>
#include <iostream>

int main(int argc, char **argv) try {
    if (argc != 9) throw std::runtime_error("usage: layer MODE COUNT WARMUP OPERANDS ID MARKER FINAL FIRST");
    const std::string mode = argv[1], ops = argv[4];
    const uint64_t count = std::stoull(argv[2]), warm = std::stoull(argv[3]);
    constexpr int b = 256, d = 18, h = 32, bank = 16;
    int64_t start, end;
    if (mode == "train") {
        const auto x = read_floats(ops + "/X.f32le.bin", b*d);
        const auto y = read_floats(ops + "/Y.f32le.bin", b*h);
        const auto initial = read_floats(ops + "/W0.f32le.bin", d*h);
        const float eta = read_floats(ops + "/eta_eff.f32le.bin", 1)[0];
        auto w = initial;
        std::vector<float> residual(b*h), grad(d*h), first(d*h);
        auto step = [&] {
            cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, b,h,d, 1, x.data(),d,
                        w.data(),h, 0, residual.data(),h);
            for (int i = 0; i < b*h; ++i) residual[i] -= y[i];
            cblas_sgemm(CblasRowMajor, CblasTrans, CblasNoTrans, d,h,b, 1, x.data(),d,
                        residual.data(),h, 0, grad.data(),h);
            cblas_saxpy(d*h, -eta, grad.data(), 1, w.data(), 1);
        };
        for (uint64_t i = 0; i < warm; ++i) step();
        w = initial;
        step();
        first = w;
        w = initial;
        start = now_ns();
        for (uint64_t i = 0; i < count; ++i) step();
        end = now_ns();
        write_floats(argv[7], w);
        write_floats(argv[8], first);
    } else if (mode == "infer") {
        if (count % bank || count == 0) throw std::runtime_error("inference count must be a multiple of 16");
        const auto x = read_floats(ops + "/X_infer_bank.f32le.bin", bank*d);
        const auto w = read_floats(ops + "/W_infer.f32le.bin", d*h);
        std::vector<float> y(bank*h);
        auto predict = [&](uint64_t i) {
            const unsigned k = i % bank;
            cblas_sgemv(CblasRowMajor, CblasTrans, d,h, 1, w.data(),h,
                        x.data()+k*d,1, 0,y.data()+k*h,1);
        };
        for (uint64_t i = 0; i < warm; ++i) predict(i);
        start = now_ns();
        for (uint64_t i = 0; i < count; ++i) predict(i);
        end = now_ns();
        write_floats(argv[7], y);
    } else {
        throw std::runtime_error("unknown mode");
    }
    marker(argv[6], argv[5], count, start, end);
    return 0;
} catch (const std::exception &error) {
    std::cerr << error.what() << '\n';
    return 1;
}
