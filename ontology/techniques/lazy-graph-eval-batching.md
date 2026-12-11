# 지연 평가로 그래프를 모은 뒤 eval — 너무 잦은 eval(고정 오버헤드)과 너무 큰 그래프 사이 균형 (`lazy-graph-eval-batching`)

- 분류: `launch-sync`
- 병목: `host-sync`, `launch-overhead`
- 사용 저장소: 1개

## 사례

### [ml-explore/mlx](../../analyses/ml-explore__mlx.md)

- 근거: [docs/src/usage/lazy_evaluation.rst · When to Evaluate](https://github.com/ml-explore/mlx/blob/245dac1470d9179e0de202fb14455556cbe539b4/docs/src/usage/lazy_evaluation.rst)
- 학습에 쓰는 법: 학습 루프에서 스텝당 eval 한 번(손실·파라미터 함께)으로 동기화 지점을 최소화
- 함정: 쓰지 않는 출력은 계산되지 않지만 그래프 생성 비용은 여전히 듦

```
The trade-off is between letting graphs get too large and not batching enough useful work.
for _ in range(100):
     a = a + b
     mx.eval(a)       # bad idea: fixed overhead with each graph evaluation
```

