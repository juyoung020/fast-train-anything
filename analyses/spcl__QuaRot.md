# spcl/QuaRot

## Overview
A rotation-based quantization that aims for 4 bits for weights, activations and the KV cache (W4A4KV4). Multiplying the residual stream x by an orthogonal matrix Q leaves the output unchanged since (xQ)(QᵀW)=xW, and a random Hadamard rotation spreads outliers concentrated in a few channels evenly over all channels, greatly reducing 4-bit quantization error.

## Speed claims
The README gives only accuracy as numbers (LLaMa2-70B perplexity loss up to 0.29, zero-shot 99%).

## Techniques
### 1. Folding normalization → rotation (`fake_quant/rotation_utils.py`)
- `fuse_layer_norms`: the RMSNorm scale is multiplied into the q/k/v, gate/up and lm_head weights (computed in float64). This makes normalization a pure x/‖x‖ so that it commutes with the rotation.
- Input-side Linear layers use `W Q`, output-side ones (o_proj, down_proj, embedding) use `Qᵀ W`.
- If the Hadamard size is not 2ⁿ, a K x 2ⁿ decomposition (`get_hadK`).

### 2. Online Hadamard (`quarot/nn/hadamard.py`)
Where it cannot be absorbed into the weights, such as the down_proj input, fast_hadamard_transform (O(n log n)) runs at run time.

### 3. W4A4 GEMM (`kernels/gemm.cu`, `quant.cu`)
A per-token symmetric INT4 quantization kernel (nibble packing) → CUTLASS `int4b_t` tensor-core GEMM (INT32 accumulation) → row and column scale dequantization (+bias).

### 4. INT4 KV cache (`transformers/kv_cache.py`)
K and V are stored in the page cache as asymmetric INT4 after rotation (head_dim/2 bytes) and dequantized in a flashinfer-based decode kernel. The same rotation is applied to q.

## Use in training
- If activation outliers are a problem in low-precision (FP8, INT4) policy inference or low-precision training, folding the normalization scale and then inserting an orthogonal rotation is the first move that does not change the output.
- Observation-normalization constants can also be folded into the first Linear to remove the operation.

## Verification and measurement
Perplexity and zero-shot evaluation by fake-quant simulation. The benchmark wraps perf_counter with 5 warm-ups + sync.

## Anti-patterns
Splitting quantization, GEMM and dequantization into three kernels increases the round-trip cost at small batch (estimated): later QServe and nunchaku solved this with fused kernels.

## Sources
- https://github.com/spcl/QuaRot/blob/5008669b08c1f11f9b64d52d16fddd47ca754c5a/fake_quant/rotation_utils.py
- https://github.com/spcl/QuaRot/blob/5008669b08c1f11f9b64d52d16fddd47ca754c5a/quarot/kernels/gemm.cu
- https://github.com/spcl/QuaRot/blob/5008669b08c1f11f9b64d52d16fddd47ca754c5a/quarot/kernels/quant.cu
- https://github.com/spcl/QuaRot/blob/5008669b08c1f11f9b64d52d16fddd47ca754c5a/quarot/transformers/kv_cache.py
