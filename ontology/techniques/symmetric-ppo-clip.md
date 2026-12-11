# PPO 클립 하한을 1-ε 대신 1/(1+ε)로 대칭(로그 공간) 설정 (`symmetric-ppo-clip`)

- 분류: `optimizer-design`
- 병목: `sample-efficiency`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [alex-petrenko/sample-factory](../../analyses/alex-petrenko__sample-factory.md)

- 근거: [sample_factory/algo/learning/learner.py · Learner._calculate_losses (clip_ratio_low = 1.0 / clip_ratio_high)](https://github.com/alex-petrenko/sample-factory/blob/cb3e914ce1134e98195e1daa247100b14c19ac74/sample_factory/algo/learning/learner.py)
- 학습에 쓰는 법: 큰 클립 값을 써도 하한이 음수가 되지 않게

```
clip_ratio_high = 1.0 + self.cfg.ppo_clip_ratio  # e.g. 1.1
# this still works with e.g. clip_ratio = 2, while PPO's 1-r would give negative ratio
clip_ratio_low = 1.0 / clip_ratio_high
```

