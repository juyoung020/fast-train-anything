# 셀 번호를 RCM 또는 Morton 순으로 재정렬, 이웃 평균 인덱스 거리 10 % 이상 줄 때만 적용 (`mesh-locality-reorder`)

- 분류: `cache-blocking`
- 병목: `cache-miss`, `uncoalesced-access`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [mberto79/XCALibre.jl](../../analyses/mberto79__XCALibre.jl.md)

- 근거: [src/Mesh/Mesh_2_reorder.jl · reorder_mesh!(mesh; method=:rcm | :morton)](https://github.com/mberto79/XCALibre.jl/blob/e22f1a32f6fcf8812041c7fd0b5d740a855e6c45/src/Mesh/Mesh_2_reorder.jl)
- 학습에 쓰는 법: 개체(입자·셀·에이전트) 배열을 공간 이웃이 메모리에서도 가깝도록 정렬해 캐시·병합 접근을 높인다.
- 함정: 직렬 메시만, adapt·distribute 전에 호출. 출력 필드도 새 순서

```
# The mesh is left unchanged unless the new order shortens the mean index distance
# between neighbouring cells by at least 10%.
```

