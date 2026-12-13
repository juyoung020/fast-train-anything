# Read L1/L2/L3 and per-core L3 share via queryCacheSizes to size kc (mr×kc lhs + kc×nr rhs + result block in L1) (`cache-size-tile-selection`)

- Category: `cache-blocking`
- Bottleneck: `cache-miss`, `memory-bandwidth`
- Repositories: 5

Also known as: Choose MC, NC and KC to fit L1/L2/L3 capacity and thread count (BLIS five-loop) / Decide GEMM tile M/N/K from the L2 cache size read at runtime, splitting K evenly / Decide the N-direction block (x_block) from the LLC size (512KB if detection fails) / k block = (L1/2)/(element size x max(out_width, out_height)), x block based on 90 % of L2 / queryCacheSizes reads L1/L2/L3 and per-core L3 share to compute kc (mr x kc lhs + kc x nr rhs + result block in L1), nc (half of L2 or the L3 share), and mc

## Cases

### [ARM-software/ComputeLibrary](../../analyses/ARM-software__ComputeLibrary.md)

- Evidence: [src/core/NEON/kernels/arm_gemm/gemm_interleaved.hpp · get_k_block_size / get_x_block_size (L1_size, scaled_l2_size = L2*9/10)](https://github.com/ARM-software/ComputeLibrary/blob/aa3b40f2d77f9c2cc3a395ecd958ce726be906d4/src/core/NEON/kernels/arm_gemm/gemm_interleaved.hpp)
- Use in training: Compute block sizes directly from cache sizes

```
k_block = (L1_size / 2) / (sizeof(Tloi) * (std::max(strategy::out_width(), strategy::out_height())));
const unsigned int scaled_l2_size = (L2_size * 9) / 10;
```

### [PaddlePaddle/Paddle-Lite](../../analyses/PaddlePaddle__Paddle-Lite.md)

- Evidence: [lite/backends/arm/math/packed_sgemm.cc · sgemm_prepacked_8x12](https://github.com/PaddlePaddle/Paddle-Lite/blob/8c07d68f8508b722b903f366dc6a84efb2e086ef/lite/backends/arm/math/packed_sgemm.cc)
- Use in training: Provide defaults for devices where the cache size cannot be read

```
size_t l2_cache = ctx->llc_size() > 0 ? ctx->llc_size() : 512 * 1024;
for (unsigned int x0 = 0; x0 < N; x0 += x_block) {
```

### [Tencent/ncnn](../../analyses/Tencent__ncnn.md)

- Evidence: [src/layer/arm/gemm_arm.cpp · get_optimal_tile_mnk](https://github.com/Tencent/ncnn/blob/e5cf8b5fc6eef88c1bd91959ca2d17f5fcc3bc8c/src/layer/arm/gemm_arm.cpp)
- Use in training: Do not hard-code tiles for CPU-side batched matrix ops - compute them from the device cache
- Pitfalls: On big.LITTLE, L2 differs per core, so the big-core count (get_physical_big_cpu_count) is the basis

```
const size_t l2_cache_size = get_cpu_level2_cache_size();
int tile_size = (int)sqrtf((float)l2_cache_size / 3 / sizeof(float));
TILE_M = std::max(8, tile_size / 8 * 8);
int nn_K = (K + TILE_K - 1) / TILE_K;
TILE_K = std::min(TILE_K, ((K + nn_K - 1) / nn_K + 7) / 8 * 8);
```

### [libeigen/eigen](../../analyses/libeigen__eigen.md)

- Evidence: [Eigen/src/Core/products/GeneralBlockPanelKernel.h · evaluateProductBlockingSizesHeuristic](https://github.com/libeigen/eigen/blob/4ac692e5408be98af64a5944f2ef45ad60d421f3/Eigen/src/Core/products/GeneralBlockPanelKernel.h)
- Use in training: Compute GEMM block sizes for CPU MLP policy inference and small-batch training from the machine's caches
- Pitfalls: On AVX-512 the l1*=4 inflation overflows the real L1, so it is capped back to 85 % (comment)
- Pitfalls: Fitting the whole server L3 evicts other cores' working sets -> use per-core L3 share (l3_per_cpu)
- Pitfalls: Equalize blocks while keeping the sweep count so the last k block is not left small

```
// Blocking on the third dimension (i.e., k) is chosen so that an horizontal panel
// of size mr x kc of the lhs plus a vertical panel of kc x nr of the rhs both fits within L1 cache.
const Index max_kc = numext::maxi<Index>(static_cast<Index>(((l1 - k_sub) / k_div) & (~(k_peeling - 1))), 1);
// -> reduce blocking size to make sure the last block is as large as possible
k = (k % max_kc) == 0 ? max_kc : max_kc - k_peeling * ((max_kc - 1 - (k % max_kc)) / (k_peeling * (k / max_kc + 1)));
```

### [salykova/matmul.c](../../analyses/salykova__matmul.c.md)

- Evidence: [src/matmul.c · #define MC (16 * (40 / NTHREADS) * NTHREADS) / NC / KC 500](https://github.com/salykova/matmul.c/blob/bde9cb75edb1f74d9ee297abfeae605c0b9416fa/src/matmul.c)
- Use in training: Derive matrix-op block sizes for CPU sims backward from the cache hierarchy
- Pitfalls: README - the tile and thread strategy is specific to the 9700X and Ultra 265 - retune for other CPUs, nested parallelism recommended on many-core servers

```
#define MC (16 * (40 / NTHREADS) * NTHREADS)
#define NC (6 * (800 / NTHREADS) * NTHREADS)
#define KC 500
```

