// Tiny CUDA program for fta-gpu-trace accuracy tests (vs nsys). Fixed work, deterministic.
#include <cstdio>
#include <cstdlib>
#include <chrono>
#include <cuda_runtime.h>
__global__ void vecAdd(const float* a, const float* b, float* c, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) c[i] = a[i] + b[i];
}
__global__ void busy(float* c, int n, int iters) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) { float v = c[i]; for (int k = 0; k < iters; ++k) v = v * 0.999f + 0.001f; c[i] = v; }
}
__global__ void warm(float* c, int n, int iters) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) { float v = c[i]; for (int k = 0; k < iters; ++k) v = v * 0.999f + 0.001f; c[i] = v; }
}
int main(int argc, char** argv) {
    // optional argv[1]: seconds of extra steady work (for dormant/on-demand control tests)
    double extra_s = argc > 1 ? atof(argv[1]) : 0.0;
    const int n = 1 << 24;  // 64 MiB per array: larger than L2 (48 MB) so vecAdd is DRAM-bound and stable
    float *ha = (float*)malloc(n * 4), *da, *db, *dc;
    for (int i = 0; i < n; ++i) ha[i] = (float)i;
    cudaMalloc(&da, n * 4); cudaMalloc(&db, n * 4); cudaMalloc(&dc, n * 4);
    cudaMemcpy(da, ha, n * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(db, ha, n * 4, cudaMemcpyHostToDevice);
    cudaMemset(dc, 0, n * 4);
    // warm-up so GPU/memory clocks reach steady state before the measured loop
    for (int r = 0; r < 100; ++r) warm<<<(n + 255) / 256, 256>>>(dc, n, 2000);
    cudaDeviceSynchronize();
    auto t0 = std::chrono::steady_clock::now();
    while (std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count() < extra_s) {
        vecAdd<<<(n + 255) / 256, 256>>>(da, db, dc, n);
        cudaStreamSynchronize(0);
    }
    for (int r = 0; r < 20; ++r) {
        vecAdd<<<(n + 255) / 256, 256>>>(da, db, dc, n);
        busy<<<(n + 255) / 256, 256>>>(dc, n, 2000);
        cudaStreamSynchronize(0);
    }
    cudaMemcpy(ha, dc, n * 4, cudaMemcpyDeviceToHost);
    printf("ok %f\n", ha[123]);
    cudaFree(da); cudaFree(db); cudaFree(dc); free(ha);
    return 0;
}
