# InternLM/xtuner

## Overview
The v1 engine is for large MoE training and RL. FSDP2 + EP (DeepEP), micro-batch overlap within a layer, FP8 fine-grained-scale grouped GEMM, sync-free chunked loss.

## Speed claims
No quantitative claims could be confirmed in this commit (speed_claims left empty).

## Techniques
- **domino EP**: multiple micro-batches in one layer call, with staged interleaved execution that hides dispatch/combine communication behind the expert computation of another batch. Forward/backward EventOverlap pairs are passed along. [moe_decoder_layer.py](https://github.com/InternLM/xtuner/blob/81d29f6eba845158c16f8219a8e3777d07ea1bcc/xtuner/v1/module/decoder_layer/moe_decoder_layer.py), [deepep.py](https://github.com/InternLM/xtuner/blob/81d29f6eba845158c16f8219a8e3777d07ea1bcc/xtuner/v1/module/dispatcher/deepep.py)
- **FP8 tile/block grouped GEMM**: 128×128 weight blocks, 1×128 activation tiles, per-expert transposed quantization extended to multiples of 128, scale computed with amax in fp64. [float8_gmm_tile_wise.py](https://github.com/InternLM/xtuner/blob/81d29f6eba845158c16f8219a8e3777d07ea1bcc/xtuner/v1/float8/float8_gmm_tile_wise.py)
- **FSDP FP8 scale batch precomputation**: weights of the same shape are stacked and processed at once; if a block straddles a shard boundary, an amax MAX all-reduce is used. [fsdp_utils.py](https://github.com/InternLM/xtuner/blob/81d29f6eba845158c16f8219a8e3777d07ea1bcc/xtuner/v1/float8/fsdp_utils.py)
- **Sync-free chunked loss**: the accumulator scalar is created on the GPU and grad is taken immediately per chunk. [chunk_loss.py](https://github.com/InternLM/xtuner/blob/81d29f6eba845158c16f8219a8e3777d07ea1bcc/xtuner/v1/loss/chunk_loss.py)

## Verification
MoE training configs in ci/config and correctness tests in the tests directory. No performance benchmark was found.

## Anti-patterns
- Copying a CPU scalar to CUDA stalls the host before the chunk loop (the code comment warns about this directly).
- A non-pinned synchronous copy remains as a TODO.

## Sources
- https://github.com/InternLM/xtuner/blob/81d29f6eba845158c16f8219a8e3777d07ea1bcc/xtuner/v1/module/decoder_layer/moe_decoder_layer.py
- https://github.com/InternLM/xtuner/blob/81d29f6eba845158c16f8219a8e3777d07ea1bcc/xtuner/v1/module/dispatcher/deepep.py
- https://github.com/InternLM/xtuner/blob/81d29f6eba845158c16f8219a8e3777d07ea1bcc/xtuner/v1/float8/float8_gmm_tile_wise.py
- https://github.com/InternLM/xtuner/blob/81d29f6eba845158c16f8219a8e3777d07ea1bcc/xtuner/v1/float8/fsdp_utils.py
- https://github.com/InternLM/xtuner/blob/81d29f6eba845158c16f8219a8e3777d07ea1bcc/xtuner/v1/loss/chunk_loss.py
