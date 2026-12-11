# skip_not_finite/skip_large_updates — NaN·Inf·거대 업데이트를 장치 안 불리언으로 판정해 해당 스텝만 건너뜀 (`nonfinite-update-skip`)

- 분류: `convergence-control`
- 병목: `host-sync`, `numerical-drift`
- 사용 저장소: 1개

## 사례

### [google-deepmind/optax](../../analyses/google-deepmind__optax.md)

- 근거: [optax/transforms/_accumulation.py · skip_not_finite](https://github.com/google-deepmind/optax/blob/c285edbf5f66c6a99758dda3e8a75513b6dd1cc5/optax/transforms/_accumulation.py), [optax/transforms/_accumulation.py · skip_large_updates](https://github.com/google-deepmind/optax/blob/c285edbf5f66c6a99758dda3e8a75513b6dd1cc5/optax/transforms/_accumulation.py)
- 학습에 쓰는 법: 혼합 정밀도 RL 학습에서 드문 NaN 스텝 때문에 실행을 버리지 않기.
- 함정: 건너뛴 횟수는 상태(num_not_finite)로만 남음 — 호스트에서 매 스텝 확인하면 동기화

