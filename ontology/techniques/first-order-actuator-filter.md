# 액추에이터를 0.9·이전 + 0.1·명령 1차 필터로 단순화 (`first-order-actuator-filter`)

- 분류: `model-reduction`
- 병목: `wallclock-eval-cost`
- 사용 저장소: 1개

## 사례

### [xuecy22/NeuralPlane](../../analyses/xuecy22__NeuralPlane.md)

- 근거: [envs/models/F16_model.py · F16Model.update](https://github.com/xuecy22/NeuralPlane/blob/29e67605c5338d5170a3a927c47d18c125a02590/envs/models/F16_model.py)
- 학습에 쓰는 법: 학습 환경에서 엔진·서보 동역학을 1차 지연으로 단순화할 때는 계수를 dt 의 함수로 둘 것.
- 함정: 필터 계수가 dt 와 무관하게 고정 — dt 를 바꾸면 시정수가 바뀜

```
T = 0.9 * self.u[:, 0].reshape(-1, 1) + 0.1 * action[:, 0].reshape(-1, 1) * 0.225 * 76300 / 0.3048
```

