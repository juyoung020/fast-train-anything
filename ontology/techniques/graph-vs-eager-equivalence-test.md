# 같은 시간 동안 eager 와 graph 재생을 돌리며 제어를 바꾸고 위치·속도·솔버 이력 대조 (`graph-vs-eager-equivalence-test`)

- 분류: `verification`
- 병목: `correctness-risk`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [newton-physics/newton](../../analyses/newton-physics__newton.md)

- 근거: [docs/guide/performance.rst · Graph capture limitations (testcode: substeps in (4, 5))](https://github.com/newton-physics/newton/blob/97fed3200ac90944a790de47b5daa90cb8c784bc/docs/guide/performance.rst)
- 학습에 쓰는 법: graph 캡처 학습 환경은 eager 판과 짝/홀 하위스텝으로 상태 대조 테스트를 둔다.
- 함정: 캡처 실수는 거의 예외를 내지 않음 — 이 대조 없이는 못 잡음

```
for substeps in (4, 5):
    eager = Simulation(model, sim_substeps=substeps, use_graph=False)
    captured = Simulation(model, sim_substeps=substeps)
    np.testing.assert_allclose(eager.state_0.body_q.numpy(), captured.state_0.body_q.numpy(), atol=1e-5)
```

