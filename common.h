#pragma once
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <vector>
#include <random>
#include <algorithm>
#include <omp.h>
#include <cuda_runtime.h>

#define CUDA_CHECK(call)                                                      \
    do {                                                                      \
        cudaError_t e_ = (call);                                              \
        if (e_ != cudaSuccess) {                                              \
            fprintf(stderr, "CUDA error '%s' at %s:%d\n",                     \
                    cudaGetErrorString(e_), __FILE__, __LINE__);              \
            exit(1);                                                          \
        }                                                                     \
    } while (0)

constexpr int WARMUP = 2;
constexpr int REPS   = 10;

inline void fill_random(float* p, size_t n, unsigned seed) {
    std::mt19937 gen(seed);
    std::uniform_real_distribution<float> dist(0.0f, 1.0f);
    for (size_t i = 0; i < n; i++) p[i] = dist(gen);
}

// Average wall-clock time (ms) of a CPU function, using OpenMP's timer.
template <class F>
double time_cpu_ms(F f, int reps = REPS, int warmup = WARMUP) {
    for (int i = 0; i < warmup; i++) f();
    double total = 0.0;
    for (int i = 0; i < reps; i++) {
        double t0 = omp_get_wtime();
        f();
        total += omp_get_wtime() - t0;
    }
    return total * 1000.0 / reps;
}

// Average time (ms) of a GPU function measured with CUDA events.
// F should enqueue GPU work (launches and/or memcpys).
template <class F>
double time_gpu_ms(F f, int reps = REPS, int warmup = WARMUP) {
    for (int i = 0; i < warmup; i++) f();
    CUDA_CHECK(cudaDeviceSynchronize());
    cudaEvent_t start, stop;
    CUDA_CHECK(cudaEventCreate(&start));
    CUDA_CHECK(cudaEventCreate(&stop));
    CUDA_CHECK(cudaEventRecord(start));
    for (int i = 0; i < reps; i++) f();
    CUDA_CHECK(cudaEventRecord(stop));
    CUDA_CHECK(cudaEventSynchronize(stop));
    float ms = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&ms, start, stop));
    CUDA_CHECK(cudaEventDestroy(start));
    CUDA_CHECK(cudaEventDestroy(stop));
    return ms / reps;
}

inline void print_system_info() {
    cudaDeviceProp p;
    CUDA_CHECK(cudaGetDeviceProperties(&p, 0));
    fprintf(stderr, "GPU: %s | CPU threads (OpenMP): %d\n",
            p.name, omp_get_max_threads());
}

inline void print_header() {
    printf("kernel,size,cpu_ms,gpu_kernel_ms,gpu_total_ms,"
           "speedup_kernel,speedup_total,correct\n");
}

inline void print_row(const char* name, size_t size, double cpu, double gk,
                      double gt, bool ok) {
    printf("%s,%zu,%.4f,%.4f,%.4f,%.3f,%.3f,%d\n", name, size, cpu, gk, gt,
           cpu / gk, cpu / gt, ok ? 1 : 0);
    fflush(stdout);
}
