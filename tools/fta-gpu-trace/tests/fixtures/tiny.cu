// Tiny CUDA program for fta-gpu-trace accuracy tests (vs nsys). Fixed work, deterministic.
#include <cstdio>
#include <cuda_runtime.h>
__global__ void vecAdd(const float* a, const float* b, float* c, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) c[i] = a[i] + b[i];
}
__global__ void busy(float* c, int n, int iters) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) { float v = c[i]; for (int k = 0; k < iters; ++k) v = v * 0.999f + 0.001f; c[i] = v; }
}
int main() {
    const int n = 1 << 22;
    float *ha = (float*)malloc(n * 4), *da, *db, *dc;
    for (int i = 0; i < n; ++i) ha[i] = (float)i;
    cudaMalloc(&da, n * 4); cudaMalloc(&db, n * 4); cudaMalloc(&dc, n * 4);
    cudaMemcpy(da, ha, n * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(db, ha, n * 4, cudaMemcpyHostToDevice);
    cudaMemset(dc, 0, n * 4);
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
