# queryCacheSizes 로 L1/L2/L3·코어당 L3 몫을 읽어 kc(L1 에 mr×kc lhs + kc×nr rhs + 결과 블록) (`cache-size-tile-selection`)

- 분류: `cache-blocking`
- 병목: `cache-miss`, `memory-bandwidth`
- 사용 저장소: 5개

다른 이름: LLC 크기(감지 실패 시 512KB)로 N 방향 블록(x_block) 결정 / MC·NC·KC를 L1/L2/L3 용량과 스레드 수에 맞춰 정하기(BLIS 5중 루프) / k 블록 = (L1/2)/(원소크기 × max(out_width, out_height)), x 블록은 L2 의 90 % 기준 / queryCacheSizes 로 L1/L2/L3·코어당 L3 몫을 읽어 kc(L1 에 mr×kc lhs + kc×nr rhs + 결과 블록), nc(L2 절반 또는 L3 몫), mc 를 계산 / 실행 시 읽은 L2 캐시 크기로 GEMM 타일 M/N/K 결정, K는 균등 분할

## 사례

### [ARM-software/ComputeLibrary](../../analyses/ARM-software__ComputeLibrary.md)

- 근거: [src/core/NEON/kernels/arm_gemm/gemm_interleaved.hpp · get_k_block_size / get_x_block_size (L1_size, scaled_l2_size = L2*9/10)](https://github.com/ARM-software/ComputeLibrary/blob/aa3b40f2d77f9c2cc3a395ecd958ce726be906d4/src/core/NEON/kernels/arm_gemm/gemm_interleaved.hpp)
- 학습에 쓰는 법: 블록 크기를 캐시 크기에서 즉시 계산

```
k_block = (L1_size / 2) / (sizeof(Tloi) * (std::max(strategy::out_width(), strategy::out_height())));
const unsigned int scaled_l2_size = (L2_size * 9) / 10;
```

### [PaddlePaddle/Paddle-Lite](../../analyses/PaddlePaddle__Paddle-Lite.md)

- 근거: [lite/backends/arm/math/packed_sgemm.cc · sgemm_prepacked_8x12](https://github.com/PaddlePaddle/Paddle-Lite/blob/8c07d68f8508b722b903f366dc6a84efb2e086ef/lite/backends/arm/math/packed_sgemm.cc)
- 학습에 쓰는 법: 캐시 크기를 못 읽는 장비용 기본값을 둔다

```
size_t l2_cache = ctx->llc_size() > 0 ? ctx->llc_size() : 512 * 1024;
for (unsigned int x0 = 0; x0 < N; x0 += x_block) {
```

### [Tencent/ncnn](../../analyses/Tencent__ncnn.md)

- 근거: [src/layer/arm/gemm_arm.cpp · get_optimal_tile_mnk](https://github.com/Tencent/ncnn/blob/e5cf8b5fc6eef88c1bd91959ca2d17f5fcc3bc8c/src/layer/arm/gemm_arm.cpp)
- 학습에 쓰는 법: CPU 쪽 배치 행렬 연산 타일을 하드코딩하지 말고 장비 캐시에서 계산
- 함정: big.LITTLE에서 코어별 L2가 달라 빅코어 수(get_physical_big_cpu_count)를 기준으로 삼음

```
const size_t l2_cache_size = get_cpu_level2_cache_size();
int tile_size = (int)sqrtf((float)l2_cache_size / 3 / sizeof(float));
TILE_M = std::max(8, tile_size / 8 * 8);
int nn_K = (K + TILE_K - 1) / TILE_K;
TILE_K = std::min(TILE_K, ((K + nn_K - 1) / nn_K + 7) / 8 * 8);
```

### [libeigen/eigen](../../analyses/libeigen__eigen.md)

- 근거: [Eigen/src/Core/products/GeneralBlockPanelKernel.h · evaluateProductBlockingSizesHeuristic](https://github.com/libeigen/eigen/blob/4ac692e5408be98af64a5944f2ef45ad60d421f3/Eigen/src/Core/products/GeneralBlockPanelKernel.h)
- 학습에 쓰는 법: CPU 에서 MLP 정책 추론·작은 배치 학습 GEMM 블록 크기를 장비 캐시에서 계산
- 함정: AVX-512 에선 l1*=4 부풀림이 실제 L1 을 넘쳐 85 % 로 다시 제한(주석)
- 함정: 서버 L3 전체에 맞추면 다른 코어 작업집합을 밀어냄 → 코어당 L3 몫(l3_per_cpu) 사용
- 함정: 마지막 k 블록이 작게 남지 않도록 sweep 수는 유지한 채 블록을 균등화

```
// Blocking on the third dimension (i.e., k) is chosen so that an horizontal panel
// of size mr x kc of the lhs plus a vertical panel of kc x nr of the rhs both fits within L1 cache.
const Index max_kc = numext::maxi<Index>(static_cast<Index>(((l1 - k_sub) / k_div) & (~(k_peeling - 1))), 1);
// -> reduce blocking size to make sure the last block is as large as possible
k = (k % max_kc) == 0 ? max_kc : max_kc - k_peeling * ((max_kc - 1 - (k % max_kc)) / (k_peeling * (k / max_kc + 1)));
```

### [salykova/matmul.c](../../analyses/salykova__matmul.c.md)

- 근거: [src/matmul.c · #define MC (16 * (40 / NTHREADS) * NTHREADS) / NC / KC 500](https://github.com/salykova/matmul.c/blob/bde9cb75edb1f74d9ee297abfeae605c0b9416fa/src/matmul.c)
- 학습에 쓰는 법: CPU 시뮬의 행렬 연산 블록 크기를 캐시 계층에서 역산
- 함정: README: 타일·스레드 전략은 9700X·Ultra 265 전용 — 다른 CPU는 재튜닝, 서버 다코어는 중첩 병렬 권장

```
#define MC (16 * (40 / NTHREADS) * NTHREADS)
#define NC (6 * (800 / NTHREADS) * NTHREADS)
#define KC 500
```

