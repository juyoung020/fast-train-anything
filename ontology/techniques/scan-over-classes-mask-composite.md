# 픽셀 렌더를 블록 종류마다 (index == k) 마스크 × 텍스처를 lax.scan 으로 누적 합성 (`scan-over-classes-mask-composite`)

- 분류: `preprocessing-reduction`
- 병목: `branch-divergence`, `preprocessing-cost`
- 사용 저장소: 1개

## 사례

### [MichaelTMatthews/Craftax](../../analyses/MichaelTMatthews__Craftax.md)

- 근거: [craftax/craftax/renderer.py · render_craftax_pixels (_add_block_type_to_pixels, jax.lax.scan(..., jnp.arange(len(BlockType))))](https://github.com/MichaelTMatthews/Craftax/blob/d8499d3da008f21c8b67404aae72551c9b1d636a/craftax/craftax/renderer.py)
- 학습에 쓰는 법: 픽셀 관측이 필요하면 장치 안에서 렌더해 CPU 전처리·전송 제거, 가능하면 심볼릭 관측 사용
- 함정: 연산량이 클래스 수에 비례 — gather(take) 한 번이 더 빠를 수 있음(추정). 학습엔 심볼릭 관측이 훨씬 싸다

```
def _add_block_type_to_pixels(pixels, block_index):
    return (pixels + textures["full_map_block_textures"][block_index] * (map_pixels_indexes == block_index), None)
map_pixels, _ = jax.lax.scan(_add_block_type_to_pixels, map_pixels, jnp.arange(len(BlockType)))
```

