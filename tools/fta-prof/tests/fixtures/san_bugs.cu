// Correctness-check fixture: one bug per check, chosen by argv[1].
//   oob    : global write one past the end of a 250-int buffer        (memcheck oob-global)
//   uninit : read of device memory never written                     (initcheck uninit-read)
//   race   : shared-memory reduction missing __syncthreads            (racecheck race-raw)
//   clean  : correct versions of all three (must report nothing)
// Build: nvcc -O2 -arch=sm_120 -lineinfo -o san_bugs san_bugs.cu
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
    if (t == 0) { int acc = 0; for (int k = 0; k < 256; ++k) acc += s[k]; *out = acc; }
}

int main(int argc, char** argv) {
    const char* m = argc > 1 ? argv[1] : "clean";
    bool clean = !strcmp(m, "clean");
    int *a, *b, *out;
    cudaMalloc(&a, 256 * sizeof(int)); int* small; cudaMalloc(&small, 250 * sizeof(int)); cudaMalloc(&b, 256 * sizeof(int)); cudaMalloc(&out, sizeof(int));
    cudaMemset(out, 0, sizeof(int));
    if (clean || !strcmp(m, "oob")) write_n<<<2, 128>>>(small, clean ? 249 : 250);
    if (clean) cudaMemset(b, 0, 256 * sizeof(int));
    if (clean || !strcmp(m, "uninit")) sum_uninit<<<2, 128>>>(b, out, 256);
    if (clean || !strcmp(m, "race")) { cudaMemset(a, 1, 256 * sizeof(int)); reduce<<<4, 256>>>(a, out, clean); }
    cudaError_t e = cudaDeviceSynchronize();
    int h = 0; cudaMemcpy(&h, out, sizeof(int), cudaMemcpyDeviceToHost);
    printf("mode=%s result=%d status=%s\n", m, h, cudaGetErrorString(e));
    return 0;
}
