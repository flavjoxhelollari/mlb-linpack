#include "bench.hpp"
#include <array>
#include <cmath>
#include <cstring>
#include <iostream>
#if defined(__aarch64__)
#include <arm_neon.h>
#endif

constexpr unsigned fmas_per_op = 299584;
constexpr unsigned streams = 8;
volatile float sink;

#if defined(__aarch64__)
using Vec = float32x4_t;
void keep(Vec &v) { asm volatile("" : "+w"(v)); }
Vec splat(float f) { return vdupq_n_f32(f); }
Vec fma(Vec a, Vec b, Vec c) { return vfmaq_f32(a,b,c); }
float sum(Vec a) { return vaddvq_f32(a); }
#else
using Vec = std::array<float,4>;
void keep(Vec &v) { asm volatile("" : "+m"(v)); }
Vec splat(float f) { return {f,f,f,f}; }
Vec fma(Vec a, Vec b, Vec c) {
    for (unsigned j = 0; j < 4; ++j) a[j] = std::fma(b[j], c[j], a[j]);
    return a;
}
float sum(Vec a) { return a[0]+a[1]+a[2]+a[3]; }
#endif

template<bool varying>
int64_t arithmetic(uint64_t count) {
    std::array<Vec,streams> accum, factors;
    const Vec c = splat(0.00001f);
    for (unsigned j = 0; j < streams; ++j) factors[j] = splat(0.25f + float(j)*0.0125f);
    for (uint64_t op = 0; op < count; ++op) {
        for (unsigned j = 0; j < streams; ++j) accum[j] = splat(float(j+1));
        for (auto &a : accum) keep(a);
        for (unsigned i = 0; i < fmas_per_op/(4*streams); ++i) {
            for (unsigned j = 0; j < streams; ++j)
                accum[j] = fma(accum[j], varying ? accum[(j+1)%streams] : factors[j], c);
        }
        for (auto &a : accum) keep(a);
    }
    const int64_t end = now_ns();
    std::array<double,streams> expected;
    for (unsigned j = 0; j < streams; ++j) expected[j] = j+1;
    for (unsigned i = 0; i < fmas_per_op/(4*streams); ++i)
        for (unsigned j = 0; j < streams; ++j)
            expected[j] += (varying ? expected[(j+1)%streams] : float(0.25f+j*0.0125f))*double(0.00001f);
    for (unsigned j = 0; j < streams; ++j)
        if (std::abs(sum(accum[j])/4.0-expected[j]) > 0.006)
            throw std::runtime_error("FMA checksum outside FP64 error bound");
    for (auto a : accum) {
        const float value = sum(a);
        if (!std::isfinite(value)) throw std::runtime_error("nonfinite FMA checksum");
        sink = value;
    }
    return end;
}

int main(int argc, char **argv) try {
    if (argc != 5) throw std::runtime_error("usage: cpu_micro KIND COUNT ID MARKER");
    const std::string kind = argv[1];
    const uint64_t count = std::stoull(argv[2]);
    int64_t start, end;
    if (kind == "fma_var" || kind == "fma_const") {
        start = now_ns();
        end = kind == "fma_var" ? arithmetic<true>(count) : arithmetic<false>(count);
    } else if (kind == "spin") {
        start = now_ns();
        for (uint64_t op = 0; op < count; ++op)
            for (unsigned i = 0; i < fmas_per_op/(4*streams); ++i)
                asm volatile("" ::: "memory");
        end = now_ns();
    } else {
        const size_t working_set = kind == "l1" ? 16ul<<10 : kind == "l2" ? 128ul<<10 :
                                   kind == "dram" ? 128ul<<20 : 0;
        if (!working_set) throw std::runtime_error("unknown CPU microbenchmark");
        std::vector<unsigned char> a(working_set/2), b(working_set/2);
        for (size_t i = 0; i < a.size(); ++i) a[i] = (i + i/17) % 251;
        start = now_ns();
        for (uint64_t op = 0; op < count; ++op) {
            std::memcpy(b.data(), a.data(), a.size());
            asm volatile("" : : "r"(b.data()) : "memory");
        }
        end = now_ns();
        if (a != b) throw std::runtime_error("copy verification failed");
    }
    marker(argv[4], argv[3], count, start, end);
    return 0;
} catch (const std::exception &error) {
    std::cerr << error.what() << '\n';
    return 1;
}
