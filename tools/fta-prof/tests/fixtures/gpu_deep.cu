// GPU fixture for `fta-prof run --mode deep` (tests/deep_gpu.rs, FTA_GPU_TESTS=1): one NVTX "train_step"
// per iteration, back-to-back kernels (no host sleeps) so every kernel is a large share of the step and
// each one has exactly one textbook bottleneck that a counter-based rule should name:
//   dram_copy      -> dram-bound      (streams 2 x 128 MiB)
//   fma_loop       -> compute-bound   (register-only FFMA chains)
//   bank_conflict  -> bank-conflict   (32 lanes hit the same shared-memory bank)
//   strided_load   -> uncoalesced     (each lane reads its own 128-byte line)
//   lonely_warps   -> low-occupancy   (one 32-thread block per SM, dependent loads)
//   spill          -> register-spill  (built with -maxrregcount=32, large live state)
// Build: nvcc -O2 -arch=sm_120 -lineinfo -o gpu_deep gpu_deep.cu
#include <cuda_runtime.h>
#include <nvtx3/nvToolsExt.h>
#include <cstdio>
#include <cstdlib>

__global__ void dram_copy(const float4* __restrict__ a, float4* __restrict__ b, size_t n) {
    for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x) b[i] = a[i];
}

__global__ void fma_loop(float* out, int iters) {
    float x0 = threadIdx.x, x1 = x0 + 1, x2 = x0 + 2, x3 = x0 + 3, x4 = x0 + 4, x5 = x0 + 5, x6 = x0 + 6, x7 = x0 + 7;
    for (int k = 0; k < iters; k++) {
        x0 = fmaf(x0, 0.9999f, 0.001f); x1 = fmaf(x1, 0.9999f, 0.001f); x2 = fmaf(x2, 0.9999f, 0.001f); x3 = fmaf(x3, 0.9999f, 0.001f);
        x4 = fmaf(x4, 0.9999f, 0.001f); x5 = fmaf(x5, 0.9999f, 0.001f); x6 = fmaf(x6, 0.9999f, 0.001f); x7 = fmaf(x7, 0.9999f, 0.001f);
    }
    float s = x0 + x1 + x2 + x3 + x4 + x5 + x6 + x7;
    if (s == 12345.678f) out[0] = s;
}

__global__ void bank_conflict(float* out, int iters) {
    __shared__ float sh[32 * 33];
    int t = threadIdx.x & 31, w = threadIdx.x >> 5;
    for (int i = threadIdx.x; i < 32 * 33; i += blockDim.x) sh[i] = i;
    __syncthreads();
    float acc = 0;
    for (int k = 0; k < iters; k++) acc += sh[(t * 32 + w + k) % (32 * 32)];  // stride 32 words: same bank
    if (acc == -1.0f) out[0] = acc;
}

__global__ void strided_load(const float* __restrict__ x, float* out, size_t n_lines, int reps) {
    float acc = 0;
    for (int r = 0; r < reps; r++)
        for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n_lines; i += (size_t)gridDim.x * blockDim.x) acc += x[i * 32];
    if (acc == -1.0f) out[0] = acc;
}

__global__ void lonely_warps(const int* __restrict__ next, int* out, int hops) {
    int p = threadIdx.x + blockIdx.x * 32;
    for (int k = 0; k < hops; k++) p = next[p];
    if (p == -1) out[0] = p;
}

__global__ void spill(float* out, int iters) {
    float v[48];
#pragma unroll
    for (int j = 0; j < 48; j++) v[j] = threadIdx.x * 0.5f + j;
    for (int k = 0; k < iters; k++) {
#pragma unroll
        for (int j = 0; j < 48; j++) v[j] = fmaf(v[j], v[(j + 7) % 48], 0.25f);
    }
    float s = 0;
#pragma unroll
    for (int j = 0; j < 48; j++) s += v[j];
    if (s == 12345.678f) out[0] = s;
}

int main(int argc, char** argv) {
    int steps = argc > 1 ? atoi(argv[1]) : 100;
    int sms = 0; cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, 0);
    const size_t big = 128ull << 20;            // bytes per copy buffer
    const size_t lines = 1 << 20;               // strided_load reads 1M lines (128 MiB span)
    const int chase = 1 << 22;
    float *a, *b, *out, *strided; int *next, *iout;
    cudaMalloc(&a, big); cudaMalloc(&b, big); cudaMalloc(&out, 64); cudaMalloc(&strided, lines * 32 * sizeof(float));
    cudaMalloc(&next, chase * sizeof(int)); cudaMalloc(&iout, 64);
    cudaMemset(a, 0, big); cudaMemset(strided, 0, lines * 32 * sizeof(float));
    int* h = (int*)malloc(chase * sizeof(int));
    for (int i = 0; i < chase; i++) h[i] = (int)((i * 2654435761u + 977) % (unsigned)chase);  // scattered chain
    cudaMemcpy(next, h, chase * sizeof(int), cudaMemcpyHostToDevice);
    free(h);
    for (int s = 0; s < steps; s++) {
        nvtxRangePushA("train_step");
        dram_copy<<<sms * 8, 256>>>((const float4*)a, (float4*)b, big / 16);
        fma_loop<<<sms * 12, 256>>>(out, 4096);
        bank_conflict<<<sms * 8, 1024>>>(out, 256);
        strided_load<<<sms * 8, 256>>>(strided, out, lines, 8);
        lonely_warps<<<sms, 32>>>(next, iout, 2000);
        spill<<<sms * 4, 256>>>(out, 128);
        cudaDeviceSynchronize();
        nvtxRangePop();
    }
    printf("done %d steps\n", steps);
    return 0;
}
