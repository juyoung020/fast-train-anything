# 모델 선택(교차검증 격자)은 끄거나 k 세대마다만 (`amortize-model-selection`)

- 분류: `hyperparameter-optimization`
- 병목: `wallclock-eval-cost`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [the-dual-space/pysamoo](../../analyses/the-dual-space__pysamoo.md)

- 근거: [docs/PERFORMANCE.md · 3. Deep dive: Bayesian Optimization](https://github.com/the-dual-space/pysamoo/blob/d7c839bcb592371398cf72693d09e2584099dda7/docs/PERFORMANCE.md), [src/pysamoo/experimental/bo.py · _infill](https://github.com/the-dual-space/pysamoo/blob/d7c839bcb592371398cf72693d09e2584099dda7/src/pysamoo/experimental/bo.py)
- 효과: claim: 세대당 2.57 s → 0.31 s (archive 22); source: docs/PERFORMANCE.md; conditions: BO n_var=10
- 학습에 쓰는 법: 학습 중 메타 결정(모델·설정 재선택)은 매 스텝이 아니라 주기적으로만 하고 사이엔 고정 설정 재적합.
- 함정: ModelSelection.do 1회가 archive 30→170 에서 2.8 s → >115 s 로 초선형 증가

```
1. model_selection=False — ~6–7× faster per generation
3. Re-select only every k generations — refit the chosen config in between;
   removes ~120 of the 121 fits on most generations.
```

