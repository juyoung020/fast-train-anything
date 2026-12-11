# 출력 타일을 키우지 않고 워프 수를 늘리려 같은 출력 타일을 여러 워프가 k 방향으로 나눠 계산 후 공유메모리 로그 축소 (`k-split-intra-block-reduce`)

- 분류: `registers-occupancy`
- 병목: `low-occupancy`, `register-pressure`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [IST-DASLab/marlin](../../analyses/IST-DASLab__marlin.md)

- 근거: [marlin/marlin_cuda_kernel.cu · thread_block_reduce](https://github.com/IST-DASLab/marlin/blob/1f25790bdd49fba53106164a24666dade68d7c90/marlin/marlin_cuda_kernel.cu)
- 학습에 쓰는 법: 배치가 작아 m 방향 병렬성이 없을 때 k 방향 분할로 지연 숨기기용 워프를 확보한다

```
// Parallel logarithmic shared memory reduction. We make sure to avoid any unnecessary read or write iterations,
// e.g., for two warps we write only once by warp 1 and read only once by warp 0.
// 8 warps are a good choice since every SM has 4 schedulers ...
```

