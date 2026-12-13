# huggingface/peft — the standard for parameter-efficient fine-tuning

## Overview
Provides over 50 PEFT methods (src/peft/tuners/*) centered on LoRA. The structure wraps the base layer and only adds the adapter output, so it removes **gradient and optimizer-state memory**, but it does not fuse kernels (that is unsloth's and Liger's job). There are LoRA wrappers for each quantized base layer (bnb, GPTQ, AWQ, HQQ, torchao, TransformerEngine).

## Speed claims
No repository-level numbers. The method_comparison suite has measured notes such as a 25% reduction from length bucketing and long generations adding over 3x to validation time.

## Techniques
### LoRA (lora-low-rank-adapter)
`Linear.forward`: `result = result + lora_B(lora_A(dropout(x))) * scaling`. The input is cast to the adapter dtype (usually fp32), so the adapter recovers part of the quality lost by the quantized base. The bnb wrapper has `requires_conversion` handling that returns to the result dtype if autocast is off.

### rsLoRA (rslora-rank-stable-scaling)
scaling = alpha/sqrt(r). With alpha/r, the update shrinks as rank grows, so the learning rate must be retuned.

### DoRA (dora-detached-norm-cache)
`result_dora = (m/||W+sBA|| - 1) * base_result + m/||·|| * lora(x) * s`. The norm is `.detach()` (paper section 4.3), and `cache_decorator` reuses it during inference. For FSDP compatibility, the weight product is obtained with `lora_B(lora_A(eye))`. base_result is reused so the base matmul is not done twice.

### Mixed adapter batch (mixed-adapter-batch)
`_mixed_batch_forward`: base layer once + a sub-batch per distinct adapter. Useful when running several policies from one base at the same time.

### Merging (merge-adapter-for-inference)
`get_delta_weight` = B@A*scale; on the CPU the bf16 matmul is slow, so it is computed in fp32. safe_merge merges into a copy and checks for NaN.

### Length bucketing / evaluation generation cap
MetaMathQA comparison suite: sort only within buckets of 20x the batch → 25% shorter training time at batch 4, bucket 80. Evaluation uses the smaller of max_length and max_new_tokens; a few long generations increased validation time by over 3x.

## Verification and measurement
The comparison suite versions seeds and settings, and the result JSON records accelerator_memory_max, reserved_99th and train_time. Memory is compared by maximum and 99th percentile.

## Anti-patterns
The misconception "PEFT = memory efficient": activation memory stays the same. Long sequences need checkpointing and chunked loss (memory_efficient_training.md).

## Sources
- https://github.com/huggingface/peft/blob/4461435226634ddd12b788d5a28cad6cb0f9c412/src/peft/tuners/lora/layer.py
- https://github.com/huggingface/peft/blob/4461435226634ddd12b788d5a28cad6cb0f9c412/src/peft/tuners/lora/dora.py
- https://github.com/huggingface/peft/blob/4461435226634ddd12b788d5a28cad6cb0f9c412/src/peft/tuners/lora/bnb.py
- https://github.com/huggingface/peft/blob/4461435226634ddd12b788d5a28cad6cb0f9c412/method_comparison/MetaMathQA/README.md
- https://github.com/huggingface/peft/blob/4461435226634ddd12b788d5a28cad6cb0f9c412/docs/source/developer_guides/memory_efficient_training.md
