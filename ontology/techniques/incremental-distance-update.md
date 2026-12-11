# 지역 탐색에서 바뀐 좌표만으로 거리 행렬 증분 갱신 (`incremental-distance-update`)

- 분류: `problem-structure`
- 병목: `algorithmic-complexity`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [the-dual-space/pysampling](../../analyses/the-dual-space__pysampling.md)

- 근거: [src/pysampling/algorithms/lhs.py · maximin_swap](https://github.com/the-dual-space/pysampling/blob/e509d965bc01fdca76443475c8c714e09ee55817/src/pysampling/algorithms/lhs.py)
- 효과: claim: 스왑 1회 O(n_points·n_dim) → O(n_points), 차원과 무관; source: src/pysampling/algorithms/lhs.py; conditions: Morris-Mitchell 열 내 스왑
- 학습에 쓰는 법: 보상·관측에 쌍거리(다중 에이전트 근접 등)가 있으면 움직인 개체의 행만 갱신하는 증분 방식으로 O(N²) 재계산을 피한다.
- 함정: 채택될 때만 캐시를 커밋해야 함(after<=before 일 때 D2 행·열 동시 갱신)

```
# Only coordinate j of a and b changes, so each squared distance
# updates from its cached value via that one coordinate (O(n)).
new_a = D2[a] + (vb - col) ** 2 - (va - col) ** 2
new_b = D2[b] + (va - col) ** 2 - (vb - col) ** 2
new_a[b] = new_b[a] = D2[a, b]  # the a-b distance is invariant
```

