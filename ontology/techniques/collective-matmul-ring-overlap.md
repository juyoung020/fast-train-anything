# 텐서 병렬 all-gather/reduce-scatter를 GEMM과 겹치고 NCCL 채널·CTA 수를 고정 (`collective-matmul-ring-overlap`)

- 분류: `communication-overlap`
- 병목: `communication`, `network-bandwidth`
- 사용 저장소: 3개

다른 이름: AsyncTP — TP의 all-gather/reduce-scatter를 GEMM과 청크 단위로 분해해 대칭 메모리로 겹침(micro-pipelining) / TP 선형층에서 all-gather 를 ppermute 링(양방향)으로 쪼개 청크 matmul 과 겹침, rhs 를 미리 재배열 / 텐서 병렬 all-gather/reduce-scatter를 GEMM과 겹치고 NCCL 채널·CTA 수를 고정

## 사례

### [AI-Hypercomputer/JetStream](../../analyses/AI-Hypercomputer__JetStream.md)

- 근거: [experimental/jax/inference/kernel/linear/tpu/collective_matmul.py · prepare_rhs_for_all_gather_collective_matmul, fwd_lhs/bwd_lhs ppermute](https://github.com/AI-Hypercomputer/JetStream/blob/acd4f5ad50ed2fb38e0e5bd7defd81e34a62706c/experimental/jax/inference/kernel/linear/tpu/collective_matmul.py)
- 학습에 쓰는 법: TP 학습에서 AG→matmul 노출 통신을 링 단계마다 계산 뒤로 숨김
- 함정: 파일 주석: collective-permute 기반이라 GPU 에선 잘 안 됨(XLA issue 10640)

### [mlcommons/training_results_v6.0](../../analyses/mlcommons__training_results_v6.0.md)

- 근거: [NVIDIA/benchmarks/llama2_70b_lora/implementations/nemo/config_common.sh · MC_TP_OVERLAP_AG, MC_TP_OVERLAP_RS, NCCL_MIN_CTAS](https://github.com/mlcommons/training_results_v6.0/blob/eabf23a07b2a0c60a289ff871dc3a46fff0d0421/NVIDIA/benchmarks/llama2_70b_lora/implementations/nemo/config_common.sh), [NVIDIA/benchmarks/llama2_70b_lora/implementations/nemo/conf/tp_overlap/h100tp4mbs1.yaml · 층별 겹침 방식](https://github.com/mlcommons/training_results_v6.0/blob/eabf23a07b2a0c60a289ff871dc3a46fff0d0421/NVIDIA/benchmarks/llama2_70b_lora/implementations/nemo/conf/tp_overlap/h100tp4mbs1.yaml)
- 학습에 쓰는 법: 다중 GPU 학습에서 통신 채널 수·우선순위를 명시해 계산 SM과의 경쟁을 통제
- 함정: GPU·TP 크기별로 겹침 설정 파일이 따로 있음(h100tp2/tp4/tp8, b100)

```
export NCCL_MIN_P2P_NCHANNELS=32; export NCCL_MIN_CTAS=32
export MC_TP_OVERLAP_AG=True; export MC_TP_OVERLAP_RS=True
export TORCH_NCCL_HIGH_PRIORITY=1; export NCCL_NVLS_ENABLE=1
```

### [pytorch/torchtitan](../../analyses/pytorch__torchtitan.md)

- 근거: [docs/benchmarks/asyncTP_llama3_h100_2025-06_torchtitan.md · Async TP speedup table](https://github.com/pytorch/torchtitan/blob/e5d06e9546f3abb5ed807706765b902e0e568fd8/docs/benchmarks/asyncTP_llama3_h100_2025-06_torchtitan.md)
- 효과: claim: bf16 1.09~1.10x, float8 tensorwise 1.10~1.16x; source: docs/benchmarks/asyncTP_llama3_h100_2025-06_torchtitan.md; conditions: Llama3 H100
- 학습에 쓰는 법: TP를 쓸 때 통신을 GEMM 안으로 숨기는 컴파일러 패스.
- 함정: torch.compile 필수(패턴 매칭으로 융합).

