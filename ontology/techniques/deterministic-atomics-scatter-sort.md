# 부동소수 원자 누적은 scatter-sort-reduce로, 카운터 할당 원자는 기록→정렬→scan→실행 2패스로 바꿔 실행마다 비트 동일 (`deterministic-atomics-scatter-sort`)

- 분류: `verification`
- 병목: `correctness-risk`, `numerical-drift`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [NVIDIA/warp](../../analyses/NVIDIA__warp.md)

- 근거: [design/deterministic-execution.md · Pattern A / Pattern B](https://github.com/NVIDIA/warp/blob/b23ce6a75ef9bd67f3aa95f1c259fbcc3e3ccfd8/design/deterministic-execution.md), [warp/native/deterministic.cu · deterministic](https://github.com/NVIDIA/warp/blob/b23ce6a75ef9bd67f3aa95f1c259fbcc3e3ccfd8/warp/native/deterministic.cu)
- 학습에 쓰는 법: RL 재현성·회귀 테스트용으로 같은 시드 같은 결과를 보장하고, 성능 빌드에서는 끔
- 함정: atomic_cas/exch, tile 원자 연산은 미지원
- 함정: 기록 버퍼 상한(deterministic_max_records) 넘침 진단 필요

```
wp.config.deterministic = wp.DeterministicMode.RUN_TO_RUN   # 또는 GPU_TO_GPU
# 정수 add 결과 미사용은 원래 원자 경로(이미 결정적) → 오버헤드 0
```

