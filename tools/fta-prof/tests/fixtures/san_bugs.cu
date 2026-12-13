#include <cstdio>
#include <cstring>
#include <cuda_runtime.h>

__global__ void write_n(int* a, int n) { int i = blockIdx.x * blockDim.x + threadIdx.x; if (i <= n) a[i] = i; }
__global__ void sum_uninit(const int* a, int* out, int n) { int i = blockIdx.x * blockDim.x + threadIdx.x; if (i < n) atomicAdd(out, a[i]); }
__global__ void reduce(const int* a, int* out, bool sync) {
    __shared__ int s[256];
    int t = threadIdx.x;
    s[t] = a[t];
    if (sync) __syncthreads();
    if (t == 0) { int acc = 0; for (int k = 0; k < 256; ++k) acc += s[k]; atomicAdd(out, acc); }
}
__global__ void sync_bug(int* out, int split) {
    __shared__ int s[128];
    int t = threadIdx.x;
    s[t] = t;
    if (t < split) __syncthreads();
    out[blockIdx.x * 128 + t] = s[127 - t];
}
__global__ void fill(float* x, int n, int shift) { int i = blockIdx.x * blockDim.x + threadIdx.x; if (i < n) x[i] = (float)(i - shift); }
__global__ void recip(const float* x, float* y, int n) { int i = blockIdx.x * blockDim.x + threadIdx.x; if (i < n) y[i] = 1.0f / x[i]; }
__global__ void scale(float* y, int n) { int i = blockIdx.x * blockDim.x + threadIdx.x; if (i < n) y[i] *= 2.0f; }

int main(int argc, char** argv) {
    const char* m = argc > 1 ? argv[1] : "clean";
    bool clean = !strcmp(m, "clean");
    int *a, *b, *out, *sync_out;
    float *x, *y;
    cudaMalloc(&a, 256 * sizeof(int)); int* small; cudaMalloc(&small, 250 * sizeof(int)); cudaMalloc(&b, 256 * sizeof(int)); cudaMalloc(&out, sizeof(int));
    cudaMalloc(&sync_out, 2 * 128 * sizeof(int)); cudaMalloc(&x, 1024 * sizeof(float)); cudaMalloc(&y, 1024 * sizeof(float));
    cudaMemset(out, 0, sizeof(int));
    if (clean || !strcmp(m, "oob")) write_n<<<2, 128>>>(small, clean ? 249 : 250);
    if (clean) cudaMemset(b, 0, 256 * sizeof(int));
    if (clean || !strcmp(m, "uninit")) sum_uninit<<<2, 128>>>(b, out, 256);
    if (clean || !strcmp(m, "race")) { cudaMemset(a, 1, 256 * sizeof(int)); reduce<<<4, 256>>>(a, out, clean); }
    if (clean || !strcmp(m, "sync")) sync_bug<<<2, 128>>>(sync_out, clean ? 128 : 64);
    if (clean || !strcmp(m, "nan")) { fill<<<4, 256>>>(x, 1024, clean ? -1 : 37); recip<<<4, 256>>>(x, y, 1024); scale<<<4, 256>>>(y, 1024); }
    cudaError_t e = cudaDeviceSynchronize();
    int h = 0; cudaMemcpy(&h, out, sizeof(int), cudaMemcpyDeviceToHost);
    printf("mode=%s result=%d status=%s\n", m, h, cudaGetErrorString(e));
    return 0;
}
