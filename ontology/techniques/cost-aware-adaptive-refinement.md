# 희소격자 적응 세분 우선순위 = 잉여(surplus)/점당 비용 (`cost-aware-adaptive-refinement`)

- 분류: `surrogate-optimization`
- 병목: `wallclock-eval-cost`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [sandialabs/pyapprox](../../analyses/sandialabs__pyapprox.md)

- 근거: [packages/pyapprox/src/pyapprox/surrogates/sparsegrids/adaptive_fitter.py · MultiFidelityAdaptiveSparseGridFitter (error_indicator, cost_model)](https://github.com/sandialabs/pyapprox/blob/0d9acd97c61ba11b478f76059d01031eed6321c5/packages/pyapprox/src/pyapprox/surrogates/sparsegrids/adaptive_fitter.py)
- 학습에 쓰는 법: 평가 비용이 다른 충실도 레벨이 섞인 대리모델 구축에서 '단위 비용당 오차 감소'가 큰 곳부터 평가한다.
- 함정: L2GlobalSurplusIndicator 는 분리 가능한 세분에서 희석 문제(docstring)

