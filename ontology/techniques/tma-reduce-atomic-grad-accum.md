# 어텐션 역전파의 dQ(및 GQA dK/dV) 를 공유메모리 타일에서 TMA 축소 명령(원자 덧셈)으로 전역에 한 번에 누적 — 원소별 atomicAdd 대신 (`tma-reduce-atomic-grad-accum`)

- 분류: `thread-sync-reduction`
- 병목: `lock-contention`, `memory-bandwidth`
- 사용 저장소: 1개

## 사례

### [tile-ai/tilelang](../../analyses/tile-ai__tilelang.md)

- 근거: [examples/flash_attention/example_gqa_bwd_tma_reduce.py · flashattn_bwd_atomic_add](https://github.com/tile-ai/tilelang/blob/b24128c1e862baee0cfc6556d46c814cd16cd9f6/examples/flash_attention/example_gqa_bwd_tma_reduce.py)
- 학습에 쓰는 법: 여러 블록이 같은 출력 기울기에 더할 때 타일 단위 비동기 축소로 경합·명령 수 감소
- 함정: TMA 축소 위해 레이아웃을 bshd→bhld 로 바꿔야 할 수 있음(주석)
- 함정: FP32 원자 덧셈은 순서 비결정적

```
T.atomic_add(dQ[bz, k * block_N : (k + 1) * block_N, bx, :], dq_shared, use_tma=True)
T.atomic_add(dV[bz, by * block_M : (by + 1) * block_M, bx // groups, :], dv_shared, use_tma=True)
```

