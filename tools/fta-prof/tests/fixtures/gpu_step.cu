// GPU fixture for fta-prof (run only with FTA_GPU_TESTS=1): a training-like step loop with
// NVTX "train_step" ranges, a pageable H2D copy, tiny kernels, a host sync and host-side work.
#include <cuda_runtime.h>
#include <nvtx3/nvToolsExt.h>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <thread>
#include <vector>

__global__ void big(float* x, int n) { int i = blockIdx.x * blockDim.x + threadIdx.x; if (i < n) { float v = x[i]; for (int k = 0; k < 200; k++) v = v * 0.999f + 0.001f; x[i] = v; } }
__global__ void tiny(float* x) { if (threadIdx.x == 0) x[0] += 1.0f; }

int main(int argc, char** argv) {
    int steps = argc > 1 ? atoi(argv[1]) : 200;
    // step-time regression for the daemon anomaly test: after this many seconds every step also
    // busy-waits 20 ms on the host (busy-wait, not sleep: Windows sleep granularity varies with the timer resolution)
    double slow_after_s = argc > 2 ? atof(argv[2]) : -1.0;
    auto t_start = std::chrono::steady_clock::now();
    const int n = 1 << 22;
    std::vector<float> h(n, 1.0f);  // pageable
    float* d; cudaMalloc(&d, n * sizeof(float));
    for (int s = 0; s < steps; s++) {
        nvtxRangePushA("train_step");
        cudaMemcpy(d, h.data(), n * sizeof(float), cudaMemcpyHostToDevice);
        big<<<(n + 255) / 256, 256>>>(d, n);
        for (int t = 0; t < 8; t++) tiny<<<1, 32>>>(d);
        cudaDeviceSynchronize();
        std::this_thread::sleep_for(std::chrono::milliseconds(2));  // host work while GPU idles
        if (slow_after_s >= 0 && std::chrono::duration<double>(std::chrono::steady_clock::now() - t_start).count() > slow_after_s) {
            auto t = std::chrono::steady_clock::now();
            while (std::chrono::steady_clock::now() - t < std::chrono::milliseconds(20)) {}
        }
        nvtxRangePop();
    }
    cudaFree(d);
    printf("done %d steps\n", steps);
    return 0;
}
