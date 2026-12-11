# 주기 평가는 시간 간격 아닌 스텝 간격, 전체 평가셋 대신 편향 없는 표본 — 평가 배치는 학습 배치 이상(활성값 저장 불필요) (`sampled-periodic-eval-set`)

- 분류: `postprocessing-reduction`
- 병목: `gpu-idle`, `postprocessing-cost`, `wallclock-eval-cost`
- 사용 저장소: 1개

## 사례

### [google-research/tuning_playbook](../../analyses/google-research__tuning_playbook.md)

- 근거: [README.md · Setting up periodic evaluations](https://github.com/google-research/tuning_playbook/blob/7554a51f5d3002ba90308d39701b586f5a9b962e/README.md), [README.md · Choosing a sample for periodic evaluation](https://github.com/google-research/tuning_playbook/blob/7554a51f5d3002ba90308d39701b586f5a9b962e/README.md)
- 학습에 쓰는 법: 검증 상대전 수백 판 대신 고정 표본 판을 스텝 간격으로 — 학습을 멈추는 평가 시간을 줄인다.
- 함정: 표본 성능이 전체 평가셋과 어긋나지 않는지(skew) 먼저 확인
- 함정: 표본이 너무 작으면 라벨 노이즈에 묻히고, 같은 표본을 반복 사용하면 평가셋 과적합
- 함정: 시간 간격 평가는 선점·네트워크 지연 때 곡선 해석이 어려움

```
the batch size used to perform evaluations should be *at least* as large as the
batch size used for training because model activations don't need to be
maintained during evaluation
```

