# 대리모델·탐색 초기점을 maximin LHS 로, 기존 점 회피 증분 설계 (`space-filling-initial-design`)

- 분류: `surrogate-optimization`
- 병목: `sample-efficiency`, `wallclock-eval-cost`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [the-dual-space/pysampling](../../analyses/the-dual-space__pysampling.md)

- 근거: [src/pysampling/algorithms/lhs.py · LatinHypercubeSampling](https://github.com/the-dual-space/pysampling/blob/e509d965bc01fdca76443475c8c714e09ee55817/src/pysampling/algorithms/lhs.py)
- 효과: claim: 랜덤보다, 대개 Sobol 보다 간격·불일치도 모두 우수(문서 주장); source: src/pysampling/algorithms/lhs.py; conditions: criterion=maxmin, n_iter=20
- 학습에 쓰는 법: HPO·초기조건 풀(ic-pool) 구성에서 비싼 평가 전 초기 후보를 maximin LHS 로 뽑고, 추가분은 Xp 로 기존 점을 피한다.
- 함정: Riesz 는 최소거리는 최대지만 1차원 투영이 무너져 불일치도엔 나쁨(문서 명시)

```
``Xp`` is an optional ``(m, n_dim)`` array of existing points to keep the new
sample *away* from: under ``criterion="maxmin"`` the maximized minimum distance
spans both the new points and their distance to ``Xp``
```

