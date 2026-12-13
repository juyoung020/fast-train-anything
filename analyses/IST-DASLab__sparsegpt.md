# IST-DASLab/sparsegpt

## Overview
Reproduction code for the SparseGPT paper (one-shot pruning without retraining). The core is `sparsegpt.py`, 150 lines: collect H=2XXᵀ/n from the layer input X, use the upper-triangular Cholesky factor of the inverse Hessian to prune (+quantize) columns one by one from the left, pushing the error onto the right columns. Same skeleton as GPTQ.

## Speed claims
The repository publishes no speed figures (accuracy-focused).

## Techniques
### 1. OBS error compensation + blockwise lazy update (`fasterprune`)
```python
H = cholesky(H); H = cholesky_inverse(H); H = cholesky(H, upper=True)
err1 = (w - q) / d
W1[:, i:] -= err1[:,None] @ Hinv1[i, i:][None]   # within a block: rank-1
W[:, i2:] -= Err1 @ Hinv[i1:i2, i2:]              # at block end: one GEMM
```
- Inside a 128-column block, rank-1 updates; for columns outside the block, one GEMM at the end of the block. A trick that turns the memory-bandwidth-bound rank-1 update into a GEMM with high arithmetic intensity.
- Damping: add 1% of the mean diagonal. Dead inputs (diagonal 0) are handled. TF32 is off.

### 2. Mask selection
- Unstructured: per block, sort the scores w²/[H⁻¹]²ᵢᵢ and take the lowest fraction.
- n:m: top-k (the smaller n) per m columns → for 2:4 sparse tensor cores.

### 3. Layer-wise sequential calibration (`opt_sequential`)
A Catcher receives the first layer's inputs into a GPU buffer; only one layer is moved to the GPU, a hook collects H, and it is compressed → forward again through the compressed layer to produce the next layer's input → the layer goes back to the CPU. Only 2 buffers are reused, via `inps, outs = outs, inps`.

## Use in training
- When sparsifying or low-bit-quantizing a trained policy network for deployment, minimize the layer-wise least-squares error using only calibration samples (a few hundred rollout observations).
- Choosing 2:4 enables Ampere+ sparse tensor-core acceleration (a separate kernel is needed).

## Verification and measurement
- Perplexity comparison (WikiText2, PTB, C4), DEBUG mode prints layer output error.

## Anti-patterns
- Magnitude pruning (GMP) is only a baseline. Calibrating the next layer with the pre-compression outputs accumulates error.

## Sources
- https://github.com/IST-DASLab/sparsegpt/blob/147d2159dc4f3e9f73e47b32c04d7b3708f44436/sparsegpt.py
- https://github.com/IST-DASLab/sparsegpt/blob/147d2159dc4f3e9f73e47b32c04d7b3708f44436/opt.py
