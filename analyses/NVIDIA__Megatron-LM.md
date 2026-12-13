# NVIDIA/Megatron-LM — large-scale Transformer training (Megatron Core)

## Overview
The de facto industry standard combining TP, SP, PP (interleaved 1F1B), EP, CP and a distributed optimizer. Hot paths: `megatron/core/tensor_parallel/layers.py` (order of communication and GEMM), `distributed/param_and_grad_buffer.py` (bucketed communication), `pipeline_parallel/schedules.py` (scheduling), `transformer/moe/token_dispatcher.py`.

## Speed claims
| Model | System | Precision | Tokens/s/GPU | TFLOPs/s/GPU |
|---|---|---|---|---|
| DeepSeek-V3 | GB300×256 | MXFP8 | 6,288 | 1,636 |
| DeepSeek-V3 | GB200×256 | MXFP8 | 4,912 | 1,277 |
| Qwen3-235B-A22B | GB300×256 | MXFP8 | 8,832 | 1,306 |
| Nemotron 3 Ultra | GB300×256 | NVFP4 | 3,744 | 1,348 |
(README, MoE uses forced balanced routing and no drops)

## Techniques
### 1. TP backward communication and GEMM order (`LinearWithGradAccumulationAndAsyncCommunication.backward`)
With SP, issue the input all-gather asynchronously first → dgrad GEMM → wait → dgrad reduce-scatter async → wgrad GEMM. `CUDA_DEVICE_MAX_CONNECTIONS=1` reduces the hardware queues to 1 so that "communication issued first starts first" is guaranteed.
### 2. Accumulating wgrad directly into main_grad
`fused_weight_gradient_mlp_cuda.wgrad_gemm_accum_fp32(total_input, grad_output, weight.main_grad)`: removes grad tensor allocation and addition in micro-batch accumulation.
### 3. Bucketed gradient communication (`param_and_grad_buffer.py`)
Contiguous buffer + buckets; when the last parameter's gradient is ready, they are bundled with `_coalescing_manager` and issued asynchronously. Start aligned to 64 elements, end padded with `lcm(DP,128[,2^16])`.
### 4. Distributed optimizer
Gradient reduce-scatter → shard update (FP32 master) → parameter all-gather overlapped with the next forward pass (`overlap_param_gather`).
### 5. Pipeline
Warmup micro-batches = PP−rank−1 (interleaved: ×2 + (chunks−1)×group). Sent outputs are pseudo-freed with `out.data = torch.empty((1,))` and `Variable._execution_engine.run_backward` is called directly.
### 6. Vocabulary-parallel CE
Each TP rank holds only its vocabulary slice and all-reduces only the max, sum and target logit.
### 7. MoE dispatcher
permute (fused) → all-to-all/DeepEP → experts → unpermute, with shared-expert computation overlapping communication.
### 8. Selective recomputation + RNG tracker
`CudaRNGStatesTracker` reproduces dropout per TP rank.

## Verification and measurement
unit_tests + functional_tests (golden loss curves), reproduction recipes in the Bridge performance summary.

## Anti-patterns
Overlap depends on environment variables (`CUDA_DEVICE_MAX_CONNECTIONS`): if a setting is missing, the overlap silently breaks.

## Use in training
Single-node RL / mid-size models: data parallel + bucket overlap + distributed optimizer is enough. For wide layers use TP+SP (within a node), for deep models interleaved PP.

## Sources
- https://github.com/NVIDIA/Megatron-LM/blob/5dc6e1b14c65841679e3553ae4342781d56a219d/megatron/core/tensor_parallel/layers.py
- https://github.com/NVIDIA/Megatron-LM/blob/5dc6e1b14c65841679e3553ae4342781d56a219d/megatron/core/distributed/param_and_grad_buffer.py
- https://github.com/NVIDIA/Megatron-LM/blob/5dc6e1b14c65841679e3553ae4342781d56a219d/megatron/core/optimizer/param_layout.py
- https://github.com/NVIDIA/Megatron-LM/blob/5dc6e1b14c65841679e3553ae4342781d56a219d/megatron/core/optimizer/distrib_optimizer.py
- https://github.com/NVIDIA/Megatron-LM/blob/5dc6e1b14c65841679e3553ae4342781d56a219d/megatron/core/pipeline_parallel/schedules.py
- https://github.com/NVIDIA/Megatron-LM/blob/5dc6e1b14c65841679e3553ae4342781d56a219d/megatron/core/ops/loss/cross_entropy.py
- https://github.com/NVIDIA/Megatron-LM/blob/5dc6e1b14c65841679e3553ae4342781d56a219d/megatron/core/transformer/moe/token_dispatcher.py
- https://github.com/NVIDIA/Megatron-LM/blob/5dc6e1b14c65841679e3553ae4342781d56a219d/megatron/core/tensor_parallel/random.py
- https://github.com/NVIDIA/Megatron-LM/blob/5dc6e1b14c65841679e3553ae4342781d56a219d/README.md
