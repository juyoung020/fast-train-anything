# 컷오프에 스킨(dr_threshold)을 더해 이웃을 만들고, 최대 이동이 스킨/2 를 넘을 때만 lax.cond 로 재구성 (`verlet-skin-lazy-rebuild`)

- 분류: `divergence`
- 병목: `algorithmic-complexity`
- 사용 저장소: 1개

## 사례

### [jax-md/jax-md](../../analyses/jax-md__jax-md.md)

- 근거: [jax_md/partition.py · neighbor_list_fn (rebuild = jnp.any(dR_sq > threshold_sq))](https://github.com/jax-md/jax-md/blob/a279379b55110a9a9cb29957b9775ad7da8dbe90/jax_md/partition.py)
- 학습에 쓰는 법: 비싼 탐색(근접 쌍·충돌 후보)을 매 스텝이 아니라 필요할 때만
- 함정: vmap 아래에선 lax.cond 가 양쪽을 다 계산(select)해 이득이 사라짐(추정)
- 함정: 상자 변형 시 SVD 최소 신장률로 문턱 보정

```
cutoff = r_cutoff + dr_threshold
threshold_sq = (dr_threshold / f32(2)) ** 2
rebuild = jnp.any(dR_sq > threshold_sq)
return lax.cond(rebuild, (position, nbrs.error), partial(neighbor_fn, ...), nbrs, lambda x: x)
```

