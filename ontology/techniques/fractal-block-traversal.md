# 작업집합이 로컬 캐시를 넘으면 블록 순회를 fractal Z/U 순서, 마지막 레벨 캐시까지 넘으면 Hilbert 곡선 순서 (`fractal-block-traversal`)

- 분류: `cache-blocking`
- 병목: `cache-miss`
- 사용 저장소: 1개

## 사례

### [google/ruy](../../analyses/google__ruy.md)

- 근거: [ruy/block_map.cc · GetTraversalOrder / DecodeTraversalFractalHilbert](https://github.com/google/ruy/blob/922de128296c181e812eba5a1038898e04b51253/ruy/block_map.cc)
- 학습에 쓰는 법: 2D 타일 순회(격자 시뮬, 큰 행렬) 를 공간 채움 곡선으로 해 이웃 블록이 캐시를 공유
- 함정: 작은 문제는 선형 순서가 더 단순하고 빠름

```
if (kAnyFractal && (working_set_size > cpu_cache_params.local_cache_size)) {
  if (RUY_OPT(FRACTAL_HILBERT) && (working_set_size > cpu_cache_params.last_level_cache_size)) {
    return BlockMapTraversalOrder::kFractalHilbert;
  } else if (RUY_OPT(FRACTAL_U)) { return BlockMapTraversalOrder::kFractalU; }
```

