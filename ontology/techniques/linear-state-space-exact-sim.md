# 선형 구조계를 상태공간으로 바꿔 lsim(이산 정확해)로 적분 (`linear-state-space-exact-sim`)

- 분류: `algo-selection`
- 병목: `iteration-count`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [sandialabs/sdynpy](../../analyses/sandialabs__sdynpy.md)

- 근거: [src/sdynpy/core/sdynpy_system.py · System.time_integrate](https://github.com/sandialabs/sdynpy/blob/6239a0a541380df4074d2b715bf8a33516d6e1ce/src/sdynpy/core/sdynpy_system.py)
- 학습에 쓰는 법: 선형(또는 선형화) 동역학은 상태천이행렬로 고정 dt 정확 적분해 ODE 적분기 반복을 없앤다.
- 함정: 입력은 표본 사이 선형 보간으로 가정 — 과소표본이면 integration_oversample 보다 처음부터 오버샘플된 하중 권장(docstring)

```
A, B, C, D = self.to_state_space(responses, references, False, extra_outputs=extra_outputs)
times_out, time_response, x_out = lsim(StateSpace(A, B, C, D), forces.T, times, initial_state)
```

