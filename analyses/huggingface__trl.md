# huggingface/trl — SFT, preference-learning and online-RL trainers

## Overview
SFT/DPO/KTO/Reward/GRPO/RLOO/distillation trainers on top of the transformers Trainer. Speed and memory tips are collected in docs/source/reducing_memory_usage.md and speeding_up_training.md, and recently its own Triton kernels (trl/kernels/) and asynchronous GRPO (tree packing) were added.

## Speed claims
No repository numbers.

## Techniques
### Data shapes
- **BFD packing** (bfd-sequence-packing): bfd (discard on overflow) / bfd_split (cut and pack, tokens preserved) / wrapped (concatenate and cut; continuity breaks and performance drops).
- **Padding-free batches** (varlen-packed-sequences): flatten samples without cutting, with FA variable length for boundaries.
- **Padding to multiples of 128** (pad-to-multiple-bound-shapes): H100/B200 cuDNN SDPA keeps host memory permanently for every new length → group the length kinds. On the generation side, TORCH_CUDNN_SDPA_DEPRIORITIZED=1.

### Memory
- Activation offload (saved_tensors_hooks + stream overlap), selective checkpointing (save only attention outputs), the expandable_segments allocator, turning off weight gathering for ZeRO-3 generation, vLLM sleep mode.

### Kernels
- **fused-linear-cross-entropy** (trl/kernels/chunked_logprob.py): projects in tiles of 4096 tokens × vocabulary chunks, and one program per token accumulates online statistics (max, sum_exp, ...). Entropy, log_sum_sq_probs, mean_logits and is_top1 are constexpr flags. Key lesson: rounding the chunk product to bf16 before summing biases the entropy ever lower → `torch.addmm(..., out_dtype=torch.float32)`.
- **selective_log_softmax**: row-loop logsumexp (fp32) / per-row log_softmax (bf16).

### Online RL loop
- **generation-reuse**: `generate_every = steps_per_generation * num_iterations`: one generation is reused across accumulation steps and iterations.
- **TIS/MIS correction**: the ratio of vLLM log-probabilities to training log-probabilities is truncated to [C_min, C_max] or set to 0 outside the range (mask), at token/sequence level.
- **prefix-trie-packing** (AsyncGRPO `TreeRow`): the G responses of the same prompt and multi-turn conversation branches are folded into a trie. The node key = (token, next token), so each node has one label and each branch adds only 1 token. The token budget counts unique tokens. With tree attention, each segment sees only the K/V on its path from the root. Without sharing, it is just padding-free packing.
- **Asynchronous rollout**: a child process supplies rollouts through an MPQueue, and model_version is recorded in RolloutGroup.

## Anti-patterns
- bf16 chunk-sum bias (above). Do not share the same GPU in vLLM server mode.

## Sources
- https://github.com/huggingface/trl/blob/ac4d8de895a5435b3ca39c9a4850bf518d1d3eae/docs/source/reducing_memory_usage.md
- https://github.com/huggingface/trl/blob/ac4d8de895a5435b3ca39c9a4850bf518d1d3eae/docs/source/speeding_up_training.md
- https://github.com/huggingface/trl/blob/ac4d8de895a5435b3ca39c9a4850bf518d1d3eae/trl/kernels/chunked_logprob.py
- https://github.com/huggingface/trl/blob/ac4d8de895a5435b3ca39c9a4850bf518d1d3eae/trl/trainer/utils.py
- https://github.com/huggingface/trl/blob/ac4d8de895a5435b3ca39c9a4850bf518d1d3eae/trl/trainer/grpo_trainer.py
- https://github.com/huggingface/trl/blob/ac4d8de895a5435b3ca39c9a4850bf518d1d3eae/trl/trainer/async_grpo_trainer.py
