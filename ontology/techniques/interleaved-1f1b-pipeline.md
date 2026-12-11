# 파이프라인 1F1B(워밍업 PP-rank-1개 정방향 후 1정방향1역방향) + 가상 단계 인터리브로 버블 축소 (`interleaved-1f1b-pipeline`)

- 분류: `parallelism-model`
- 병목: `load-imbalance`, `memory-capacity`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [NVIDIA/Megatron-LM](../../analyses/NVIDIA__Megatron-LM.md)

- 근거: [megatron/core/pipeline_parallel/schedules.py · get_pp_rank_microbatches / forward_backward_pipelining_with_interleaving](https://github.com/NVIDIA/Megatron-LM/blob/5dc6e1b14c65841679e3553ae4342781d56a219d/megatron/core/pipeline_parallel/schedules.py)
- 학습에 쓰는 법: 층이 많아 GPU에 나눠야 할 때. 마이크로배치 수 ≥ 단계 수여야 버블이 작다.
- 함정: 인터리브는 p2p 통신 횟수가 늘어난다 — overlap_p2p_comm 과 함께.

```
num_warmup_microbatches = (pipeline_parallel_size - pipeline_parallel_rank - 1) * 2
num_warmup_microbatches += (num_model_chunks - 1) * microbatch_group_size_per_vp_stage
```

