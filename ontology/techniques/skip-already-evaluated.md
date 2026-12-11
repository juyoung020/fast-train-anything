# 이미 평가된 개체는 다시 평가하지 않음 (`skip-already-evaluated`)

- 분류: `training-loop`
- 병목: `wallclock-eval-cost`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [the-dual-space/pymoo](../../analyses/the-dual-space__pymoo.md)

- 근거: [pymoo/core/evaluator.py · Evaluator.eval](https://github.com/the-dual-space/pymoo/blob/e0c04bd5ba420111d31662e624f2f43c53f10425/pymoo/core/evaluator.py)
- 학습에 쓰는 법: 진화형 정책 탐색에서 생존한 부모를 재평가하지 않아 시뮬 호출을 아낀다(잡음 크면 재평가 정책 별도).
- 함정: 잡음 있는 목적(RL 수익)에서는 재평가가 필요할 수 있음 — 끄는 옵션 존재

```
if skip_already_evaluated:
    I = [i for i, ind in enumerate(pop) if not all([e in ind.evaluated for e in evaluate_values_of])]
```

