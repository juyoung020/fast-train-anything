# PipelineEngine의 AllForwardAllBackward / OneForwardOneBackward 엔진 (`interleaved-1f1b-pipeline`)

- 분류: `parallelism-model`
- 병목: `activation-memory`, `load-imbalance`, `memory-capacity`
- 사용 저장소: 4개

다른 이름: AFAB(전부 정방향 후 전부 역방향)와 1F1B(워밍업 min(PP-rank-1, 누적수)) 두 스케줄 / PipelineEngine의 AllForwardAllBackward / OneForwardOneBackward 엔진, TensorPointer로 다른 랭크 텐서 표시 / torch.distributed.pipelining 스케줄(1F1B, Interleaved 1F1B, ZeroBubble 등) 선택 / 파이프라인 1F1B(워밍업 PP-rank-1개 정방향 후 1정방향1역방향) + 가상 단계 인터리브로 버블 축소

## 사례

### [NVIDIA/Megatron-LM](../../analyses/NVIDIA__Megatron-LM.md)

- 근거: [megatron/core/pipeline_parallel/schedules.py · get_pp_rank_microbatches / forward_backward_pipelining_with_interleaving](https://github.com/NVIDIA/Megatron-LM/blob/5dc6e1b14c65841679e3553ae4342781d56a219d/megatron/core/pipeline_parallel/schedules.py)
- 학습에 쓰는 법: 층이 많아 GPU에 나눠야 할 때. 마이크로배치 수 ≥ 단계 수여야 버블이 작다.
- 함정: 인터리브는 p2p 통신 횟수가 늘어난다 — overlap_p2p_comm 과 함께.

```
num_warmup_microbatches = (pipeline_parallel_size - pipeline_parallel_rank - 1) * 2
num_warmup_microbatches += (num_model_chunks - 1) * microbatch_group_size_per_vp_stage
```

### [huggingface/nanotron](../../analyses/huggingface__nanotron.md)

- 근거: [src/nanotron/parallel/pipeline_parallel/engine.py · OneForwardOneBackwardPipelineEngine](https://github.com/huggingface/nanotron/blob/a1d47c7ef0f2442a25871e9d5aa4105313d1c37a/src/nanotron/parallel/pipeline_parallel/engine.py)
- 학습에 쓰는 법: 파이프라인 필요 시.

### [huggingface/picotron](../../analyses/huggingface__picotron.md)

- 근거: [picotron/pipeline_parallel/pipeline_parallel.py · train_step_pipeline_afab / train_step_pipeline_1f1b](https://github.com/huggingface/picotron/blob/59714b1bf25541dbeb6f5a721ed15f6d0768e786/picotron/pipeline_parallel/pipeline_parallel.py)
- 학습에 쓰는 법: 파이프라인 스케줄 비교 학습용.
- 함정: AFAB는 활성이 마이크로배치 수만큼 쌓인다.

### [pytorch/torchtitan](../../analyses/pytorch__torchtitan.md)

- 근거: [torchtitan/distributed/pipeline_parallel.py · pipeline schedule build](https://github.com/pytorch/torchtitan/blob/e5d06e9546f3abb5ed807706765b902e0e568fd8/torchtitan/distributed/pipeline_parallel.py)
- 효과: claim: 405B 512GPU에서 1F1B 100 → Interleaved 1F1B 128 TPS/GPU, 메모리 82.5→72.7 GiB; source: docs/benchmarks/llama3_h100_202412_torchtitan.md; conditions: FSDP8 TP8 PP8
- 학습에 쓰는 법: PP가 필요하면 인터리브부터.

