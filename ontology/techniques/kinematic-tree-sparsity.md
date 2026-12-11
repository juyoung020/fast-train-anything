# 운동학 트리 희소성(부모 배열·서브트리 크기)으로 관성행렬 분해·곱 비용 축소 (`kinematic-tree-sparsity`)

- 분류: `problem-structure`
- 병목: `algorithmic-complexity`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [stack-of-tasks/pinocchio](../../analyses/stack-of-tasks__pinocchio.md)

- 근거: [include/pinocchio/src/algorithm/cholesky.hxx · cholesky::decompose (nvSubtree_fromRow, parents_fromRow)](https://github.com/stack-of-tasks/pinocchio/blob/eed988227087a876e9c4a1af008e0fd5720a1093/include/pinocchio/src/algorithm/cholesky.hxx)
- 학습에 쓰는 법: 다관절 로봇 시뮬에서 밀집 nv×nv 분해 대신 조상 사슬만 도는 분해를 쓰면 O(nv^3)이 트리 깊이 의존 비용으로 준다
- 함정: 트리 구조가 아닌 폐루프는 별도 알고리즘(loop-constrained-aba) 필요

```
for (int j = model.nv - 1; j >= 0; --j) {
  const int NVT = data.nvSubtree_fromRow[(size_t)j] - 1;
  for (int _i = data.parents_fromRow[(size_t)j]; _i >= 0;
       _i = data.parents_fromRow[(size_t)_i])
```

