# 값싼 오차추정기로 훈련 집합 최대 오차 파라미터를 골라 기저 확장 (`weak-greedy-error-estimator`)

- 분류: `surrogate-optimization`
- 병목: `sample-efficiency`, `wallclock-eval-cost`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [pymor/pymor](../../analyses/pymor__pymor.md)

- 근거: [src/pymor/algorithms/greedy.py · weak_greedy](https://github.com/pymor/pymor/blob/f2318bdb0a050ff69b9283ff6daa5d98949887aa/src/pymor/algorithms/greedy.py), [src/pymor/algorithms/greedy.py · rb_greedy](https://github.com/pymor/pymor/blob/f2318bdb0a050ff69b9283ff6daa5d98949887aa/src/pymor/algorithms/greedy.py)
- 학습에 쓰는 법: 대리모델 학습 데이터(고충실 해)를 오차가 가장 큰 파라미터에만 생성해 샘플 수를 줄인다.
- 함정: 오차추정기 없이(use_error_estimator=False) 쓰면 매 반복 전체 모델 해가 필요

```
if atol is not None and max_err <= atol: ...
if rtol is not None and max_err / max_errs[0] <= rtol: ...
```

