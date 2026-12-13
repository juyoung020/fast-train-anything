# mlfoundations/open_lm

## Overview
Minimal language-model training code for research (based on DCLM-family experiments). Performance contributions are the data pipeline (offline tokenization, shuffling and packing → webdataset tar + manifest), the FSDP configuration, training stabilization (z-loss), and weight averaging. relevance partial: no new algorithms in the optimizer area.

## Speed claims
None.

## Techniques
1. **Offline tokenization and shuffled shards (offline-pretokenize-shuffle-shards)**: reducing preprocessing: read with Ray (jsonl/zstd/gzip/tar) → tokenize → pack to a fixed length of 2048 → shuffle → flush a tar every 1024 buffered. Tokenization disappears from the training loop.
2. **Manifest sampling without replacement (manifest-sampling-without-replacement)**: the number of sequences per shard is recorded in advance.
3. **z-loss (z-loss-logit-regularization)**: `CE + 1e-4·mean(logsumexp²)`.
4. **poly/EMA averaging (online-weight-averaging)**.
5. **FSDP (fsdp-prefetch-limit-allgathers, ddp-no-sync-grad-accumulation)**: backward prefetch, limit_all_gathers, bf16 mixed precision, HYBRID_SHARD(_ZERO2), meta-device initialization, no_sync during accumulation.

## Verification and measurement
Separate meters for data_time, forward, backward and batch_time.

## Anti-patterns
- `global_loss_tensor.item()` (master) every step: host synchronization unrelated to the logging interval.
- Measures forward/backward time with time.time() (no synchronization): because of asynchronous kernels the values land in the wrong stage.

## Sources
- https://github.com/mlfoundations/open_lm/blob/9bb92ef1689333534b7057942a20d18a46d1fa52/open_lm/train.py
- https://github.com/mlfoundations/open_lm/blob/9bb92ef1689333534b7057942a20d18a46d1fa52/open_lm/main.py
- https://github.com/mlfoundations/open_lm/blob/9bb92ef1689333534b7057942a20d18a46d1fa52/open_lm/losses.py
- https://github.com/mlfoundations/open_lm/blob/9bb92ef1689333534b7057942a20d18a46d1fa52/open_lm/utils/averaging_utils.py
- https://github.com/mlfoundations/open_lm/blob/9bb92ef1689333534b7057942a20d18a46d1fa52/open_lm/datapreprocess/ray/tokenize_shuffle.py
