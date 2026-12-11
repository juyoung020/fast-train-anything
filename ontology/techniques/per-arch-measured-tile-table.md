# GPU 세대(compute capability)별 실측 블록 크기·워프 수 표 (`per-arch-measured-tile-table`)

- 분류: `autotuning`
- 병목: `cache-miss`, `low-occupancy`, `register-pressure`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [unslothai/unsloth](../../analyses/unslothai__unsloth.md)

- 근거: [unsloth/kernels/cross_entropy_loss.py · _CHUNKED_FORWARD_CONFIGS](https://github.com/unslothai/unsloth/blob/33241dcae03a0f75b42e5e8887ac6fb4c4b57653/unsloth/kernels/cross_entropy_loss.py), [unsloth/kernels/cross_entropy_loss.py · _chunked_evict_at](https://github.com/unslothai/unsloth/blob/33241dcae03a0f75b42e5e8887ac6fb4c4b57653/unsloth/kernels/cross_entropy_loss.py)
- 학습에 쓰는 법: 런타임 autotune 대신 세대별 측정표를 lru_cache 로 고정해 첫 스텝 튜닝 지연과 비결정성을 없앤다
- 함정: evict_first 캐시 힌트는 T4·A100 에 이득, H100·B200 에는 손해 — 세대마다 다시 재야 함

```
_CHUNKED_FORWARD_CONFIGS = {
    (7, 5): (16384, 8, None),
    (8, 0): (16384, 8, 163840),
    (10, 0): (8192, 4, None),
    (12, 0): (8192, 4, None),
}
# Read-once chunks: evict_first helps T4 / L4 / A100, hurts H100 and B200
```

