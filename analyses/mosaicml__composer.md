# mosaicml/composer

- URL: https://github.com/mosaicml/composer
- commit: `6405188805a0054b4551ec49e4919c54c971d0e8`
- relevance: core

## Overview

The MosaicML (Databricks) training framework (archived). A collection of "algorithms" that reduce the needed number of steps and the cost per step: sequence-length warm-up ~1.5x, selective backpropagation, progressive resolution, low-precision LayerNorm, and automatic microbatch reduction on OOM. It also honestly records what did not work (layer freezing).

## Speed claims

| Citation | Hardware | Scale | Value |
|---|---|---|---|
| Sequence Length Warmup is able to reduce the training time of GPT-style models by ~1.5x while still achieving the same loss | unknown | GPT-2 125M | 1.5 x speedup |

## Techniques

### batch-seqlen-schedule — sequence-length warm-up: increase the length linearly during the first 30% (keeping multiples of 8)

- Category `scheduling-batching`, Bottleneck sample-efficiency, compute-bound
- Evidence: [composer/algorithms/seq_length_warmup/seq_length_warmup.py · set_batch_sequence_length](https://github.com/mosaicml/composer/blob/6405188805a0054b4551ec49e4919c54c971d0e8/composer/algorithms/seq_length_warmup/seq_length_warmup.py)
- Effect: ~1.5x (GPT-2 125M)
- Use in training: make the early phase of LLM training cheap with short sequences.

### loss-based-selective-backprop — selective backpropagation: backpropagate only the top keep (0.5) fraction of examples by forward loss, only in the 50~90% range of training

- Category `training-loop`, Bottleneck compute-bound, sample-efficiency
- Evidence: [composer/algorithms/selective_backprop/selective_backprop.py · select_using_loss](https://github.com/mosaicml/composer/blob/6405188805a0054b4551ec49e4919c54c971d0e8/composer/algorithms/selective_backprop/selective_backprop.py)
- Pitfalls: the forward pass for selection costs extra: make it cheap by shrinking the input with scale_factor
- Use in training: skip backpropagation for easy samples.

### progressive-input-resizing — progressive resolution: start at 0.5x size, with the last 20% at original size (multiples of 4)

- Category `scheduling-batching`, Bottleneck compute-bound
- Evidence: [composer/algorithms/progressive_resizing/progressive_resizing.py · ProgressiveResizing](https://github.com/mosaicml/composer/blob/6405188805a0054b4551ec49e4919c54c971d0e8/composer/algorithms/progressive_resizing/progressive_resizing.py)
- Use in training: cut the early cost of training on vision and observation images.

### oom-adaptive-microbatch — device_train_microbatch_size='auto': catches CUDA OOM, halves the microbatch and reruns the same step, and synchronizes OOM on other ranks too

- Category `memory-saving`, Bottleneck memory-capacity, developer-time
- Evidence: [composer/trainer/trainer.py · _is_cuda_oom / _adjust_device_train_microbatch_size](https://github.com/mosaicml/composer/blob/6405188805a0054b4551ec49e4919c54c971d0e8/composer/trainer/trainer.py)
- Pitfalls: with FSDP the synchronization hooks must be re-registered (_readd_fsdp_sync_hooks)
- Use in training: automatically find the maximum microbatch per GPU.

### amp-dtype-per-device — low-precision LayerNorm: turn off autocast, cast the input down to bf16/fp16 and run LayerNorm (same throughput as the fused kernel)

- Category `precision`, Bottleneck memory-bandwidth
- Evidence: [composer/algorithms/low_precision_layernorm/low_precision_layernorm.py · LPLayerNorm](https://github.com/mosaicml/composer/blob/6405188805a0054b4551ec49e4919c54c971d0e8/composer/algorithms/low_precision_layernorm/low_precision_layernorm.py)
- Pitfalls: rare loss spikes
- Use in training: run in low precision the normalization that autocast promotes to fp32.

## Anti-patterns

- Layer freezing: throughput up ~5% but accuracy down 0.5-1%, no Pareto improvement (composer/algorithms/layer_freezing/README.md)

## Notes

- The repository is archived.
