#include "common.h"

// Block-level sum: grid-stride accumulate, warp shuffle, then shared memory.
// Accumulates in double to keep the result close to the CPU reference.
template <typename T>
__global__ void reduce_kernel(const T* in, double* out, size_t n) {
    double s = 0.0;
    size_t stride = (size_t)gridDim.x * blockDim.x;
    for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += stride)
        s += (double)in[i];

    for (int off = 16; off > 0; off >>= 1)
        s += __shfl_down_sync(0xffffffff, s, off);

    __shared__ double warp_sums[32];
    int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    if (lane == 0) warp_sums[warp] = s;
    __syncthreads();

    if (warp == 0) {
        s = (lane < (blockDim.x + 31) / 32) ? warp_sums[lane] : 0.0;
        for (int off = 16; off > 0; off >>= 1)
            s += __shfl_down_sync(0xffffffff, s, off);
        if (lane == 0) out[blockIdx.x] = s;
    }
}

// Two passes: many blocks -> partial sums, then one block -> final sum.
void reduce_gpu(const float* d_in, double* d_partial, double* d_out, size_t n, int blocks) {
    reduce_kernel<float><<<blocks, 256>>>(d_in, d_partial, n);
    reduce_kernel<double><<<1, 256>>>(d_partial, d_out, (size_t)blocks);
}

double reduce_cpu(const float* a, size_t n) {
    double sum = 0.0;
    #pragma omp parallel for reduction(+ : sum)
    for (long long i = 0; i < (long long)n; i++) sum += a[i];
    return sum;
}

int main() {
    print_system_info();
    print_header();

    for (size_t n = 1 << 16; n <= (size_t)1 << 26; n <<= 1) {
        size_t bytes = n * sizeof(float);
        std::vector<float> a(n);
        fill_random(a.data(), n, 1);

        float* d_in;
        double *d_partial, *d_out;
        int blocks = (int)std::min<size_t>((n + 255) / 256, 1024);
        CUDA_CHECK(cudaMalloc(&d_in, bytes));
        CUDA_CHECK(cudaMalloc(&d_partial, blocks * sizeof(double)));
        CUDA_CHECK(cudaMalloc(&d_out, sizeof(double)));

        volatile double cpu_result = 0.0;
        double cpu = time_cpu_ms([&] { cpu_result = reduce_cpu(a.data(), n); });

        CUDA_CHECK(cudaMemcpy(d_in, a.data(), bytes, cudaMemcpyHostToDevice));
        double gk = time_gpu_ms([&] { reduce_gpu(d_in, d_partial, d_out, n, blocks); });

        double gpu_result = 0.0;
        double gt = time_gpu_ms([&] {
            cudaMemcpy(d_in, a.data(), bytes, cudaMemcpyHostToDevice);
            reduce_gpu(d_in, d_partial, d_out, n, blocks);
            cudaMemcpy(&gpu_result, d_out, sizeof(double), cudaMemcpyDeviceToHost);
        });
        CUDA_CHECK(cudaGetLastError());

        double ref = cpu_result;
        bool ok = std::fabs(ref - gpu_result) / std::max(1.0, std::fabs(ref)) < 1e-9;

        print_row("reduction", n, cpu, gk, gt, ok);
        cudaFree(d_in); cudaFree(d_partial); cudaFree(d_out);
    }
    return 0;
}
