# 공간채움곡선 선형 id 로 요소 정렬·저장·분할 (`space-filling-curve-ordering`)

- 분류: `memory-layout`
- 병목: `communication`, `load-imbalance`, `uncoalesced-access`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [DLR-AMR/t8code](../../analyses/DLR-AMR__t8code.md)

- 근거: [src/t8_schemes/t8_standalone/t8_standalone_implementation.hxx · element_get_linear_id](https://github.com/DLR-AMR/t8code/blob/4d2175a38868a7a75c6ec83460230e615d0ba47a/src/t8_schemes/t8_standalone/t8_standalone_implementation.hxx), [README.md · Pluggable space-filling curves (SFCs)](https://github.com/DLR-AMR/t8code/blob/4d2175a38868a7a75c6ec83460230e615d0ba47a/README.md)
- 학습에 쓰는 법: 대량 개체(입자·에이전트)를 Morton 순으로 정렬해 이웃 탐색·캐시 지역성·GPU 분할을 개선
- 함정: SFC 를 교체 가능하게 만든 대가로 가상 디스패치·일반 구현은 비트 연산 전용 구현보다 느림(추정)

```
while (ancestor.level != 0) {
  const t8_child_id childid = element_get_child_id (&ancestor);
  element_get_parent (&ancestor, &ancestor);
  for (int ichild = 0; ichild < childid; ichild++) { ... parent_id += num_child_descendants; }
  id += parent_id;
}
```

