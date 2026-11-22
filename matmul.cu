#include "common.h"

#define TILE 16

// GPU: tiled multiplication using shared memory. C = A * B (n x n, row-major)
__global__ void matmul_kernel(const float* A, const float* B, float* C, int n) {
    __shared__ float As[TILE][TILE];
    __shared__ float Bs[TILE][TILE];
    int tx = threadIdx.x, ty = threadIdx.y;
    int row = blockIdx.y * TILE + ty;
    int col = blockIdx.x * TILE + tx;
    float acc = 0.0f;

    for (int t = 0; t < (n + TILE - 1) / TILE; t++) {
        int a_col = t * TILE + tx;
        int b_row = t * TILE + ty;
        As[ty][tx] = (row < n && a_col < n) ? A[(size_t)row * n + a_col] : 0.0f;
        Bs[ty][tx] = (b_row < n && col < n) ? B[(size_t)b_row * n + col] : 0.0f;
        __syncthreads();
        for (int k = 0; k < TILE; k++) acc += As[ty][k] * Bs[k][tx];
        __syncthreads();
    }
    if (row < n && col < n) C[(size_t)row * n + col] = acc;
}

// CPU: OpenMP over rows, i-k-j loop order for cache-friendly access
void matmul_cpu(const float* A, const float* B, float* C, int n) {
    #pragma omp parallel for
    for (int i = 0; i < n; i++) {
        float* Ci = C + (size_t)i * n;
        std::fill(Ci, Ci + n, 0.0f);
        for (int k = 0; k < n; k++) {
            float aik = A[(size_t)i * n + k];
            const float* Bk = B + (size_t)k * n;
            for (int j = 0; j < n; j++) Ci[j] += aik * Bk[j];
        }
    }
}

int main() {
    print_system_info();
    print_header();

    for (int n = 64; n <= 2048; n *= 2) {   // raise the limit if your CPU is fast
        size_t count = (size_t)n * n, bytes = count * sizeof(float);
        std::vector<float> A(count), B(count), C_cpu(count), C_gpu(count);
        fill_random(A.data(), count, 1);
        fill_random(B.data(), count, 2);

        float *dA, *dB, *dC;
        CUDA_CHECK(cudaMalloc(&dA, bytes));
        CUDA_CHECK(cudaMalloc(&dB, bytes));
        CUDA_CHECK(cudaMalloc(&dC, bytes));
        dim3 block(TILE, TILE);
        dim3 grid((n + TILE - 1) / TILE, (n + TILE - 1) / TILE);

        int reps = (n >= 1024) ? 3 : REPS;  // large sizes are slow on the CPU
        double cpu = time_cpu_ms([&] { matmul_cpu(A.data(), B.data(), C_cpu.data(), n); }, reps);

        CUDA_CHECK(cudaMemcpy(dA, A.data(), bytes, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(dB, B.data(), bytes, cudaMemcpyHostToDevice));
        double gk = time_gpu_ms([&] { matmul_kernel<<<grid, block>>>(dA, dB, dC, n); }, reps);

        double gt = time_gpu_ms([&] {
            cudaMemcpy(dA, A.data(), bytes, cudaMemcpyHostToDevice);
            cudaMemcpy(dB, B.data(), bytes, cudaMemcpyHostToDevice);
            matmul_kernel<<<grid, block>>>(dA, dB, dC, n);
            cudaMemcpy(C_gpu.data(), dC, bytes, cudaMemcpyDeviceToHost);
        }, reps);
        CUDA_CHECK(cudaGetLastError());

        // Floating-point summation order differs, so compare with a tolerance
        bool ok = true;
        for (size_t i = 0; i < count; i++) {
            float denom = std::max(1.0f, std::fabs(C_cpu[i]));
            if (std::fabs(C_cpu[i] - C_gpu[i]) / denom > 1e-3f) { ok = false; break; }
        }

        print_row("matmul", n, cpu, gk, gt, ok);
        cudaFree(dA); cudaFree(dB); cudaFree(dC);
    }
    return 0;
}
