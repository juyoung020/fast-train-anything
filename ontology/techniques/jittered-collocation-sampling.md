# 매 에폭 등간격·체비쇼프 점에 정규 잡음(기본 간격/4)을 더해 재표본 (`jittered-collocation-sampling`)

- 분류: `training-loop`
- 병목: `sample-efficiency`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [NeuroDiffGym/neurodiffeq](../../analyses/NeuroDiffGym__neurodiffeq.md)

- 근거: [neurodiffeq/generators.py · Generator1D (equally-spaced-noisy, chebyshev2-noisy)](https://github.com/NeuroDiffGym/neurodiffeq/blob/df47923878f39377bd45922a0654f79849488452/neurodiffeq/generators.py)
- 학습에 쓰는 법: 고정 격자 과적합 없이 표본 수를 작게 유지(초기조건 풀 지터링과 같음)

```
self.noise_std = ((t_max - t_min) / size) / 4.0
self.getter = lambda: torch.normal(mean=self.examples, std=self.noise_std)
```

