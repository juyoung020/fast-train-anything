# 평가 예산·정의역 오류를 명시적 예외로 처리 (`eval-budget-domain-error`)

- 분류: `convergence-control`
- 병목: `correctness-risk`, `wallclock-eval-cost`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [turbo-sim/pysolver_view](../../analyses/turbo-sim__pysolver_view.md)

- 근거: [src/pysolver_view/roots/solvers/evaluation.py · ModelEvaluator.residual](https://github.com/turbo-sim/pysolver_view/blob/6826078ae0901e24782a804d05c90a993bec476c/src/pysolver_view/roots/solvers/evaluation.py)
- 학습에 쓰는 법: 시뮬레이터가 NaN 을 내는 파라미터 영역을 탐색할 때 조용한 발산 대신 예산 소진·정의역 실패로 구분해 빨리 끊는다.
- 함정: 비유한 잔차와 명시 DomainError 만 정의역 실패로 취급, 프로그래밍 오류는 그대로 전파

```
if self.nfev >= self.max_nfev:
    raise BudgetExhausted
if not np.all(np.isfinite(values)):
    raise DomainError("Nonfinite residual at model evaluation.")
```

