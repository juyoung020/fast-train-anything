# 지도 테두리를 최대 시야만큼 패딩해 경계 분기 없이 dynamic_slice 로 고정 크기 시야 추출 (`pad-dynamic-slice-view`)

- 분류: `divergence`
- 병목: `branch-divergence`, `recompilation`
- 사용 저장소: 2개

다른 이름: 에이전트 방향별 시작 인덱스를 switch 로 고르고 dynamic_slice 로 시야 자르기, 가시성은 scan 마스크 / 지도 테두리를 최대 시야만큼 패딩해 경계 분기 없이 dynamic_slice 로 고정 크기 시야 추출

## 사례

### [MichaelTMatthews/Craftax](../../analyses/MichaelTMatthews__Craftax.md)

- 근거: [craftax/craftax/renderer.py · render_craftax_symbolic (jnp.pad(..., MAX_OBS_DIM + 2), jax.lax.dynamic_slice(padded_grid, tl_corner, OBS_DIM))](https://github.com/MichaelTMatthews/Craftax/blob/d8499d3da008f21c8b67404aae72551c9b1d636a/craftax/craftax/renderer.py)
- 학습에 쓰는 법: 격자 환경 관측은 경계 검사 대신 패딩 + 동적 슬라이스로 정적 형상·무분기
- 함정: 추정: 매 스텝 전체 지도를 pad 하므로 지도가 크면 메모리 트래픽이 큼 — 패딩된 지도를 상태로 들고 다니면 줄일 수 있음

```
padded_grid = jnp.pad(map, (MAX_OBS_DIM + 2, MAX_OBS_DIM + 2), constant_values=BlockType.OUT_OF_BOUNDS.value)
tl_corner = state.player_position - obs_dim_array // 2 + MAX_OBS_DIM + 2
map_view = jax.lax.dynamic_slice(padded_grid, tl_corner, OBS_DIM)
```

### [dunnolab/xland-minigrid](../../analyses/dunnolab__xland-minigrid.md)

- 근거: [src/xminigrid/core/observation.py · crop_field_of_view (jax.lax.switch, jax.lax.dynamic_slice), generate_viz_mask_minigrid](https://github.com/dunnolab/xland-minigrid/blob/0d306d1414dcb6e451358d94e7d9a91879462ee1/src/xminigrid/core/observation.py)
- 학습에 쓰는 법: 격자 관측을 정적 크기 슬라이스 + 마스크로
- 함정: 가시성 마스크가 H×W 이중 scan(순차) — 시야가 크면 비쌈

```
fov_crop = jax.lax.dynamic_slice(grid, start_indices, (height, width, 2))
fov_grid = jnp.where(mask[..., None], fov_grid, Tiles.EMPTY)
```

