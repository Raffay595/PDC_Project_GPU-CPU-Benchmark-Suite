#include "common.h"

// GPU: grid-stride loop, C[i] = A[i] + B[i]
__global__ void vec_add_kernel(const float* a, const float* b, float* c, size_t n) {
    size_t stride = (size_t)gridDim.x * blockDim.x;
    for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += stride)
        c[i] = a[i] + b[i];
}

// CPU: OpenMP parallel for
void vec_add_cpu(const float* a, const float* b, float* c, size_t n) {
    #pragma omp parallel for
    for (long long i = 0; i < (long long)n; i++) c[i] = a[i] + b[i];
}

int main() {
    print_system_info();
    print_header();

    const int threads = 256;
    for (size_t n = 1 << 16; n <= (size_t)1 << 26; n <<= 1) {
        size_t bytes = n * sizeof(float);
        std::vector<float> a(n), b(n), c_cpu(n), c_gpu(n);
        fill_random(a.data(), n, 1);
        fill_random(b.data(), n, 2);

        float *d_a, *d_b, *d_c;
        CUDA_CHECK(cudaMalloc(&d_a, bytes));
        CUDA_CHECK(cudaMalloc(&d_b, bytes));
        CUDA_CHECK(cudaMalloc(&d_c, bytes));
        int blocks = (int)std::min<size_t>((n + threads - 1) / threads, 65535);

        double cpu = time_cpu_ms([&] { vec_add_cpu(a.data(), b.data(), c_cpu.data(), n); });

        // Kernel-only: data already resident on the device
        CUDA_CHECK(cudaMemcpy(d_a, a.data(), bytes, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_b, b.data(), bytes, cudaMemcpyHostToDevice));
        double gk = time_gpu_ms([&] { vec_add_kernel<<<blocks, threads>>>(d_a, d_b, d_c, n); });

        // End-to-end: H2D + kernel + D2H
        double gt = time_gpu_ms([&] {
            cudaMemcpy(d_a, a.data(), bytes, cudaMemcpyHostToDevice);
            cudaMemcpy(d_b, b.data(), bytes, cudaMemcpyHostToDevice);
            vec_add_kernel<<<blocks, threads>>>(d_a, d_b, d_c, n);
            cudaMemcpy(c_gpu.data(), d_c, bytes, cudaMemcpyDeviceToHost);
        });
        CUDA_CHECK(cudaGetLastError());

        bool ok = true;
        for (size_t i = 0; i < n; i++)
            if (std::fabs(c_cpu[i] - c_gpu[i]) > 1e-6f) { ok = false; break; }

        print_row("vector_add", n, cpu, gk, gt, ok);
        cudaFree(d_a); cudaFree(d_b); cudaFree(d_c);
    }
    return 0;
}
