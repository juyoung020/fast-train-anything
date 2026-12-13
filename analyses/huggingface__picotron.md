# huggingface/picotron — minimal educational implementation of 4D parallelism

## Overview
DP, TP, PP and CP in a few hundred lines per file. For learning principles rather than real speed (README: 7B on 64xH100 MFU 38%, 1.7B on 8xH100 about 50%).

## Techniques
1. **Bucketed DP** (`data_parallel/data_parallel.py`, `bucket.py`): hook `grad_fn.next_functions[0][0]` (AccumulateGrad) → when a 25MB bucket fills, async all-reduce → wait in the end-of-backward callback. Synchronization skipped during accumulation.
2. **Ring attention** (`context_parallel/context_parallel.py`): K/V block rotation + `update_out_and_lse`: new_lse = lse + log(1+exp(block_lse−lse)), out = exp(lse−new_lse)·out + exp(block_lse−new_lse)·block_out (stabilized in sigmoid/logsigmoid form).
3. **PP**: AFAB and 1F1B.
4. **MFU**: 6N + 12·L·H·S FLOPs/token.

## Verification
`tests/test_tensor_parallel.py`: single-GPU comparison.

## Use in training
The shortest correct code when writing distributed training components yourself. The ring-attention merge formula applies anywhere with blockwise softmax.

## Sources
- https://github.com/huggingface/picotron/blob/59714b1bf25541dbeb6f5a721ed15f6d0768e786/README.md
- https://github.com/huggingface/picotron/blob/59714b1bf25541dbeb6f5a721ed15f6d0768e786/picotron/data_parallel/data_parallel.py
- https://github.com/huggingface/picotron/blob/59714b1bf25541dbeb6f5a721ed15f6d0768e786/picotron/context_parallel/context_parallel.py
- https://github.com/huggingface/picotron/blob/59714b1bf25541dbeb6f5a721ed15f6d0768e786/picotron/pipeline_parallel/pipeline_parallel.py
- https://github.com/huggingface/picotron/blob/59714b1bf25541dbeb6f5a721ed15f6d0768e786/picotron/utils.py
