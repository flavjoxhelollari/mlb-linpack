#include "bench.hpp"
#include <cuda_runtime.h>
#include <algorithm>
#include <cmath>
#include <iostream>

#define CUDA(call) do { cudaError_t error = (call); if (error != cudaSuccess) \
    throw std::runtime_error(#call ": " + std::string(cudaGetErrorString(error))); } while (false)

constexpr unsigned exact_fmas = 299584, large_fmas = 1U<<29;
constexpr unsigned grid = 128, width = 256, workers = grid*width;

__global__ void arithmetic(float *out, unsigned total) {
    const unsigned t = blockIdx.x * blockDim.x + threadIdx.x;
    float a = 0.25f + (t%32)*0.015625f, b = 0.4375f;
    for (unsigned i = t; i < total; i += workers)
        asm volatile("fma.rn.f32 %0, %0, %1, %2;" : "+f"(a) : "f"(b), "f"(0.25f));
    out[t] = a;
}

__global__ void empty_kernel() {}

__global__ void copy_kernel(const float4 *src, float4 *dst, unsigned n) {
    const unsigned start = blockIdx.x * blockDim.x + threadIdx.x;
    for (unsigned i = start; i < n; i += workers) dst[i] = src[i];
}

int main(int argc, char **argv) try {
    if (argc != 5) throw std::runtime_error("usage: gpu_micro KIND COUNT ID MARKER");
    const std::string kind = argv[1];
    const uint64_t count = std::stoull(argv[2]);
    const unsigned flops = kind == "gpu_fma_large" ? large_fmas : kind == "gpu_fma_graph" ? exact_fmas : 0;
    const size_t bytes = kind == "gpu_copy_1m" ? 1ul<<20 : kind == "gpu_copy_256m" ? 256ul<<20 : 0;
    const bool graph = kind == "gpu_fma_graph" || kind == "gpu_empty_graph";
    if (!flops && !bytes && kind != "gpu_empty_graph" && kind != "gpu_empty_single")
        throw std::runtime_error("unknown GPU microbenchmark");
    cudaStream_t stream;
    CUDA(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    float *out = nullptr;
    float4 *src = nullptr, *dst = nullptr;
    if (flops) CUDA(cudaMalloc(&out, workers*sizeof(float)));
    if (bytes) {
        CUDA(cudaMalloc(&src, bytes));
        CUDA(cudaMalloc(&dst, bytes));
        CUDA(cudaMemsetAsync(src, 0x3f, bytes, stream));
        CUDA(cudaMemsetAsync(dst, 0, bytes, stream));
    }
    auto kernel = [&](unsigned kernels) {
        for (unsigned i = 0; i < kernels; ++i) {
            if (flops) arithmetic<<<grid,width,0,stream>>>(out,flops);
            else if (bytes) copy_kernel<<<grid,width,0,stream>>>(src,dst,bytes/sizeof(float4));
            else empty_kernel<<<1,1,0,stream>>>();
            CUDA(cudaGetLastError());
        }
    };
    cudaGraph_t g = nullptr;
    cudaGraphExec_t exec = nullptr;
    if (graph) {
        CUDA(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
        kernel(8);
        CUDA(cudaStreamEndCapture(stream, &g));
        size_t nodes = 0;
        CUDA(cudaGraphGetNodes(g, nullptr, &nodes));
        if (nodes != 8) throw std::runtime_error("graph must have eight kernels");
        CUDA(cudaGraphInstantiate(&exec, g, nullptr, nullptr, 0));
    }
    auto launch = [&] {
        if (graph) CUDA(cudaGraphLaunch(exec, stream));
        else kernel(1);
    };
    launch();
    CUDA(cudaStreamSynchronize(stream));
    const int64_t start = now_ns();
    for (uint64_t i = 0; i < count; ++i) {
        launch();
        if ((i+1) % 1024 == 0) CUDA(cudaStreamSynchronize(stream));
    }
    CUDA(cudaStreamSynchronize(stream));
    const int64_t end = now_ns();
    if (flops) {
        std::vector<float> result(workers);
        CUDA(cudaMemcpy(result.data(), out, workers*sizeof(float), cudaMemcpyDeviceToHost));
        for (unsigned t = 0; t < workers; ++t) {
            double value = 0.25 + (t%32)*0.015625;
            const unsigned iterations = (flops + workers - 1 - t)/workers;
            // The contraction converges well before 200 iterations.
            for (unsigned i = 0; i < std::min(iterations, 200u); ++i) value = value*0.4375 + 0.25;
            if (!std::isfinite(result[t]) || std::abs(result[t]-value) > 2e-7)
                throw std::runtime_error("GPU FP64 checksum mismatch");
        }
        CUDA(cudaFree(out));
    }
    if (bytes) {
        std::vector<unsigned char> result(bytes);
        CUDA(cudaMemcpy(result.data(), dst, bytes, cudaMemcpyDeviceToHost));
        for (auto v : result) if (v != 0x3f) throw std::runtime_error("GPU copy verification failed");
        CUDA(cudaFree(src));
        CUDA(cudaFree(dst));
    }
    if (exec) CUDA(cudaGraphExecDestroy(exec));
    if (g) CUDA(cudaGraphDestroy(g));
    CUDA(cudaStreamDestroy(stream));
    marker(argv[4], argv[3], count, start, end);
    return 0;
} catch (const std::exception &error) {
    std::cerr << error.what() << '\n';
    return 1;
}
