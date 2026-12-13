# huggingface/nanotron — 3D parallelism + ZeRO-1 pretraining

## Overview
The HF trainer used for the SmolLM family. Hot paths: TP functions (`parallel/tensor_parallel/functional.py`), FP32 gradient accumulation (`optim/gradient_accumulator.py`), Nanoset data (`data/nanoset.py`). No numeric claims in the README.

## Techniques
1. **Overlapping all-gather with the own-shard matmul**: in column_linear forward, while the async all-gather runs, it already computes shard × weight for what it has (comment diagram w0..w3). In backward, the all-gather and reduce-scatter handles are waited on after wgrad.
2. **FP32 accumulation in a single flat buffer**: FP32 weights and gradients as views of a large buffer: no communication during accumulation, and one buffer-level all-reduce at the end.
3. **ZeRO-1** (`optim/zero.py`).
4. **Nanoset removes preprocessing**: pre-tokenization + sequential memmap reads, with a mixed-index cache (`build_nanoset_index`).
5. **PP engine**: AFAB / 1F1B.

## Use in training
Do preprocessing once, outside training (tokens and features as binaries) → the training loop only handles slices. During communication wait time, compute the parts that have already arrived first.

## Sources
- https://github.com/huggingface/nanotron/blob/a1d47c7ef0f2442a25871e9d5aa4105313d1c37a/src/nanotron/parallel/tensor_parallel/functional.py
- https://github.com/huggingface/nanotron/blob/a1d47c7ef0f2442a25871e9d5aa4105313d1c37a/src/nanotron/optim/gradient_accumulator.py
- https://github.com/huggingface/nanotron/blob/a1d47c7ef0f2442a25871e9d5aa4105313d1c37a/src/nanotron/data/nanoset.py
- https://github.com/huggingface/nanotron/blob/a1d47c7ef0f2442a25871e9d5aa4105313d1c37a/src/nanotron/optim/zero.py
