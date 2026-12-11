# 실행 시 읽은 L2 캐시 크기로 GEMM 타일 M/N/K 결정, K는 균등 분할 (`cache-size-tile-selection`)

- 분류: `cache-blocking`
- 병목: `cache-miss`, `memory-bandwidth`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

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

