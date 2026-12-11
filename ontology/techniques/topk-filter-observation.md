# 거리 계산 후 lax.top_k 로 최근접 도로점 K개만 남김(무효점은 inf) (`topk-filter-observation`)

- 분류: `preprocessing-reduction`
- 병목: `memory-bandwidth`, `preprocessing-cost`
- 사용 저장소: 1개

## 사례

### [waymo-research/waymax](../../analyses/waymo-research__waymax.md)

- 근거: [waymax/datatypes/roadgraph.py · filter_topk_roadgraph_points](https://github.com/waymo-research/waymax/blob/a64dfec9be8576b60d9cecc94f406d9812d4a7d0/waymax/datatypes/roadgraph.py)
- 학습에 쓰는 법: 관측 크기를 고정 K 로 줄여 정책망 입력·메모리 축소
- 함정: 전체 거리 계산은 O(N) 그대로 — 매우 큰 지도면 공간 색인 필요

```
valid_distances = jnp.where(roadgraph.valid, distances, float('inf'))
_, top_idx = jax.lax.top_k(-valid_distances, topk)
```

