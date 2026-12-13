# hiyouga/LlamaFactory — integrated fine-tuning framework

## Overview
Most techniques are integrations of external libraries (unsloth, Liger, GaLore, APOLLO, BAdam, vLLM). What is implemented directly is only data packing, checkpoint offload and the LoRA+ optimizer, so relevance is partial.

## Speed claims
unsloth long-context training 117% speed and 50% memory versus FA2 (Llama-2-7B-56k, 24GB), unsloth LoRA 170% (README news entries).

## Techniques
- **greedy-knapsack-packing-bisect**: sort by length in preprocessing → repeatedly pick the largest sample that fits the remaining capacity with bisect. Offline, once.
- **neat-packing-segment-ids**: put sample numbers in attention_mask, and get_unpad_data generates indices/cu_seqlens/max_seqlen (FA varlen). But .item() synchronization.
- **Checkpoint CPU offload**: port of the unsloth 2024-07 version, using only non_blocking.
- **LoRA+**: a learning rate lr_ratio times larger for the B matrix.

## Anti-patterns
.item() in the packing-boundary computation.

## Sources
- https://github.com/hiyouga/LlamaFactory/blob/6f0ec85c4aca070985c00aaf9f4984f6d84bc759/src/llamafactory/data/processor/processor_utils.py
- https://github.com/hiyouga/LlamaFactory/blob/6f0ec85c4aca070985c00aaf9f4984f6d84bc759/src/llamafactory/model/model_utils/packing.py
- https://github.com/hiyouga/LlamaFactory/blob/6f0ec85c4aca070985c00aaf9f4984f6d84bc759/src/llamafactory/model/model_utils/checkpointing.py
- https://github.com/hiyouga/LlamaFactory/blob/6f0ec85c4aca070985c00aaf9f4984f6d84bc759/src/llamafactory/train/trainer_utils.py
- https://github.com/hiyouga/LlamaFactory/blob/6f0ec85c4aca070985c00aaf9f4984f6d84bc759/README.md
