// Fixture kernels for fta-gpu-static tests. Compiled only, never launched.
#include <cuda_fp16.h>
__global__ void copy_scalar(const float* __restrict__ a, float* b, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) b[i] = a[i] * 2.0f;
}
__global__ void copy_vec4(const float4* __restrict__ a, float4* b, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) { float4 v = a[i]; v.x += 1; v.y += 1; v.z += 1; v.w += 1; b[i] = v; }
}
__global__ void __launch_bounds__(256) smem_reduce(const float* a, float* out, int n) {
    __shared__ float s[256];
    int t = threadIdx.x; int i = blockIdx.x * 256 + t;
    s[t] = i < n ? a[i] : 0.f; __syncthreads();
    for (int k = 128; k > 0; k >>= 1) { if (t < k) s[t] += s[t + k]; __syncthreads(); }
    float v = s[t & 31];
    for (int o = 16; o > 0; o >>= 1) v += __shfl_down_sync(0xffffffff, v, o);
    if (t == 0) out[blockIdx.x] = v;
}
__global__ void __launch_bounds__(1024, 1) spill_heavy(const float* a, float* out, int n, int idx) {
    float local[96];
    #pragma unroll
    for (int k = 0; k < 96; k++) local[k] = a[(threadIdx.x + k * 7) % n];
    float acc = 0;
    for (int k = 0; k < 96; k++) acc += local[(idx + k) % 96] * local[k];
    out[threadIdx.x] = acc;
}
__constant__ float cweights[512];
__global__ void use_const(float* out) { out[threadIdx.x] = cweights[threadIdx.x] * cweights[(threadIdx.x+1)&511]; }
extern __shared__ float dyn[];
__global__ void dyn_smem(float* out) { dyn[threadIdx.x] = threadIdx.x; __syncthreads(); out[threadIdx.x] = dyn[blockDim.x - 1 - threadIdx.x]; }
