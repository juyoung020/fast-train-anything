# 근위 정책 로그확률을 행동·현재 로그확률의 버전 비례 로그선형 보간으로 근사(순전파 1회 제거) (`proximal-logp-version-interpolation`)

- 분류: `training-loop`
- 병목: `compute-bound`, `wallclock-eval-cost`
- 사용 저장소: 1개

## 사례

### [areal-project/AReaL](../../analyses/areal-project__AReaL.md)

- 근거: [docs/en/algorithms/prox_approx.md · prox_logp_method loglinear](https://github.com/areal-project/AReaL/blob/792554ffe7a50fbcde5c66ab843eeb46737fffd2/docs/en/algorithms/prox_approx.md)
- 효과: claim: 300 스텝 207분 → 163분(27% 단축); source: docs/en/algorithms/prox_approx.md; conditions: GSM8K
- 학습에 쓰는 법: 오프폴리시 PPO 에서 매 스텝 별도 근위 정책 순전파를 생략한다
- 함정: 근사이므로 metrics 모드로 재계산값과 차이를 감시

```
alpha = (v_proximal - v_behave) / (v_theta - v_behave)
log pi_proximal ≈ log pi_behave + alpha * (log pi_theta - log pi_behave)
```

