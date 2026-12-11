# 근사 제어변량(ACV)·MLMC·MFMC — 모델 비용·공분산으로 고/저충실도 표본 수를 예산 하 분산 최소화로 배분 (`acv-multifidelity-allocation`)

- 분류: `problem-structure`
- 병목: `sample-efficiency`, `wallclock-eval-cost`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [sandialabs/pyapprox](../../analyses/sandialabs__pyapprox.md)

- 근거: [packages/pyapprox/src/pyapprox/statest/acv/allocation.py · _build_allocation_result (target_cost, partition_ratios), _clone_estimator_for_torch](https://github.com/sandialabs/pyapprox/blob/0d9acd97c61ba11b478f76059d01031eed6321c5/packages/pyapprox/src/pyapprox/statest/acv/allocation.py), [packages/pyapprox/src/pyapprox/statest/acv/optimization.py · ACV 배분 최적화](https://github.com/sandialabs/pyapprox/blob/0d9acd97c61ba11b478f76059d01031eed6321c5/packages/pyapprox/src/pyapprox/statest/acv/optimization.py)
- 학습에 쓰는 법: 정책 평가(기대 리턴 추정)를 싼 시뮬(저충실도)과 비싼 시뮬(고충실도) 조합의 제어변량 추정으로 바꿔 같은 분산에 필요한 비싼 롤아웃 수를 줄인다.
- 함정: 배분 최적화는 torch 백엔드로 복제해 autograd 기울기 사용 — 정수 표본 수는 내림으로 예산 준수
- 함정: 파일럿 표본으로 추정한 공분산이 부정확하면 배분이 틀어짐(추정)

```
# Floor all partitions to stay within budget, but clamp HF (index 0)
actual_cost = bkd.to_float(bkd.sum(nsamples_per_model * est._costs))
```

