# 노드 수 = num_simulations+1 로 트리 배열 사전 할당, UNVISITED 인덱스 마스크, batch_update 로 배치별 노드 쓰기 (`batched-preallocated-search-tree`)

- 분류: `memory-layout`
- 병목: `branch-divergence`, `python-overhead`
- 사용 저장소: 1개

## 사례

### [google-deepmind/mctx](../../analyses/google-deepmind__mctx.md)

- 근거: [mctx/_src/tree.py · Tree](https://github.com/google-deepmind/mctx/blob/428bfb7e1c931715cd3d74f9c65e9991afd86df8/mctx/_src/tree.py), [mctx/_src/search.py · search (fori_loop), simulate (vmap+while_loop), expand batch_update](https://github.com/google-deepmind/mctx/blob/428bfb7e1c931715cd3d74f9c65e9991afd86df8/mctx/_src/search.py)
- 학습에 쓰는 법: 탐색 기반 RL(AlphaZero류)을 가속기 배치로

