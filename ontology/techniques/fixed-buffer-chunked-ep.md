# 고정 용량 대칭 버퍼 위에서 EP dispatch/combine 을 청크로 나눠 실행(최악 라우팅 불균형에 메모리 비례 안 함) (`fixed-buffer-chunked-ep`)

- 분류: `memory-saving`
- 병목: `load-imbalance`, `memory-capacity`
- 사용 저장소: 1개

## 사례

### [ByteDance-Seed/Triton-distributed](../../analyses/ByteDance-Seed__Triton-distributed.md)

- 근거: [docs/flashcomm/index.rst · EPChunkPlanner](https://github.com/ByteDance-Seed/Triton-distributed/blob/5faca681ba50fd6ac5fc7e99db6b885cdd0add2b/docs/flashcomm/index.rst)
- 학습에 쓰는 법: MoE 학습 초반 라우팅 쏠림으로 EP 수신 버퍼가 폭증해 OOM 나는 것을 막는다.
- 함정: 청크 수만큼 동기 단계가 늘어남 — 버퍼를 너무 작게 잡으면 지연 증가

```
planner = EPChunkPlanner(max_num_tokens=8192, chunk_size=1024, num_experts=256, ...)
plan = planner.build(topk_indices, recv_capacity_tokens=fixed_capacity, expert_alignment=128)
for step_layout in ep.prepare_chunk_layouts(topk_indices, offsets, plan):
    recv_step, w_step, step_layout = ep.dispatch(x_bf16, topk_indices, topk_weights, step_layout)
```

