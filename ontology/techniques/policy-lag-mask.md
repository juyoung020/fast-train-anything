# 오래된 정책 버전 샘플은 valids 마스크로 손실에서 제외 + V-trace 보정 (`policy-lag-mask`)

- 분류: `training-loop`
- 병목: `correctness-risk`, `sample-efficiency`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [alex-petrenko/sample-factory](../../analyses/alex-petrenko__sample-factory.md)

- 근거: [sample_factory/algo/learning/learner.py · Learner (valids & (curr_policy_version - buff["policy_version"] < max_policy_lag)), _calculate_losses (with_vtrace)](https://github.com/alex-petrenko/sample-factory/blob/cb3e914ce1134e98195e1daa247100b14c19ac74/sample_factory/algo/learning/learner.py)
- 학습에 쓰는 법: 비동기 수집을 켜면 정책 버전을 샘플에 기록해 두고 지연 상한으로 마스크
- 함정: 정책을 교체(PBT 로드)할 때 train_step 을 max_policy_lag+1 만큼 올려 기존 배치를 모두 무효화

```
buff["valids"][:, :-1] = valids & (curr_policy_version - buff["policy_version"] < self.cfg.max_policy_lag)
vtrace_rho = torch.min(rho_hat, ratios_cpu)
next_vs = curr_values + delta_s + not_done_gamma * curr_vtrace_c * (next_vs - next_values)
```

