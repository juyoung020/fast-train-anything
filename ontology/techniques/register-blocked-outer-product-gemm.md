# 스레드마다 BM×BN 출력 부분 타일을 레지스터에 두고 K 를 따라 외적 누적, 부분 타일 크기를 활용률 75%·연산 강도로 컴파일 시 선택 (`register-blocked-outer-product-gemm`)

- 분류: `cache-blocking`
- 병목: `low-occupancy`, `memory-bandwidth`, `register-pressure`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [NVIDIA/warp](../../analyses/NVIDIA__warp.md)

- 근거: [warp/native/tile_matmul.h · partitioned_gemm::scalar_matmul](https://github.com/NVIDIA/warp/blob/b23ce6a75ef9bd67f3aa95f1c259fbcc3e3ccfd8/warp/native/tile_matmul.h)
- 효과: claim: 작은 타일·일부 shape/dtype에서 cuBLASDx(libmathdx)보다 빠름 — LTO 비용과 launch 준비 비용이 없어서; source: warp/native/tile_matmul.h; conditions: 교차점은 shape·dtype 의존, 직접 벤치하라고 명시
- 학습에 쓰는 법: 작은 MLP·정책망을 시뮬 커널 안에서 돌릴 때 텐서코어 라이브러리 대신 레지스터 블록 GEMM
- 함정: 큰 K 를 완전 언롤하면 I-cache 압박 — K>32 는 컴파일러에 맡김
- 함정: M%BM==0, N%BN==0 이면 경계 검사를 if constexpr 로 제거, 아니면 0 채움 분기

```
constexpr int BM = (blocks_8x4 >= min_blocks_75) ? 8 : (blocks_4x4 >= min_blocks_75) ? 4
                 : (blocks_4x2 >= min_blocks_75) ? 4 : (blocks_2x2 >= min_blocks_full) ? 2 : 1;
T sum[BM][BN];                      // 누산기 = 레지스터
if constexpr (K <= 32) { WP_PRAGMA_UNROLL for (k...) {...} }  // 작은 K만 완전 언롤
sum[si][sj] = muladd<T>(a_reg[si], b_reg[sj], sum[si][sj]);
```

