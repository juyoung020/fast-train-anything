# atol 기반 지배 판정·정렬로 사실상 같은 해 제거 (`tolerance-dominance-filter`)

- 분류: `multi-objective`
- 병목: `correctness-risk`, `numerical-drift`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [jump-dev/MultiObjectiveAlgorithms.jl](../../analyses/jump-dev__MultiObjectiveAlgorithms.jl.md)

- 근거: [src/MultiObjectiveAlgorithms.jl · filter_nondominated](https://github.com/jump-dev/MultiObjectiveAlgorithms.jl/blob/5a03dbf8605614efca19a9cd63b02132b06523d1/src/MultiObjectiveAlgorithms.jl), [src/MultiObjectiveAlgorithms.jl · _sort!](https://github.com/jump-dev/MultiObjectiveAlgorithms.jl/blob/5a03dbf8605614efca19a9cd63b02132b06523d1/src/MultiObjectiveAlgorithms.jl)
- 학습에 쓰는 법: 다목적 HPO 결과(파레토 집합)를 저장·비교할 때 허용오차 안의 중복을 제거하고 반올림 키로 정렬한다.
- 함정: HiGHS 마이너 버전 차이로 22+eps 정렬이 뒤집혀 리눅스에서만 테스트 실패(#181) → atol 자리수로 반올림 후 정렬

```
l, u = extrema(a.y - b.y)
# At least one element must be strictly better => l < -atol
return l < -atol && u <= atol
```

