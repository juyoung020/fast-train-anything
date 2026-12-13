# mit-han-lab/smoothquant

## Overview
The reference implementation of SmoothQuant, W8A8 (both weights and activations INT8) LLM quantization. From the observation that activations are hard to quantize because large outliers systematically concentrate in particular channels while weights are easy, it moves the difficulty with the equivalent transform Y = (X·diag(s)⁻¹)(diag(s)·W). s is folded into the preceding LayerNorm weights, so there is no run-time cost. It is research code effectively frozen since 2024-07, but almost every later tool (llm-compressor, ModelOpt, neural-compressor) uses this formula as is.

## Speed claims
| Claim | Source | Condition |
|---|---|---|
| Up to 1.56x, memory halved | README.md | FasterTransformer integration |
| Serves with half the GPUs versus FP16 (OPT-175B 8→4) | README.md | FasterTransformer |

## Techniques
### 1. Outlier migration (`smooth_ln_fcs`)
```python
scales = act_scales.pow(alpha) / weight_scales.pow(1 - alpha)
ln.weight.div_(scales); ln.bias.div_(scales)
fc.weight.mul_(scales.view(1, -1))
```
- Linear layers that share the same LN, like q/k/v, take the maximum of the weight max jointly.
- For the Llama family, an RMSNorm (no bias) version `smooth_ln_fcs_llama_like`.
- α: per model (README table). 0.5 by default, 0.8 and so on if outliers are severe.

### 2. Quantization granularity (`fake_quant.py`)
Per-token absmax for activations and per-output-channel absmax for weights → restoring is just multiplying the INT8 GEMM result by the row scale x column scale (easy to fuse into the epilogue). Comparable with a per-tensor static scale.

### 3. Calibration (`calibration.py`)
A forward hook on every Linear accumulates per-channel max|X| over 512 samples.

## Use in training
- INT8 deployment of policy and value networks: collect max|X| with calibration rollouts, fold it into the preceding normalization layer, and run W8A8.
- The same principle in low-precision (FP8) training (migrating outlier-channel scale) is the starting point of rotation and smoothing techniques.

## Verification and measurement
WikiText2 perplexity table. The README recommends measuring real speed with the TensorRT-LLM implementation.

## Anti-patterns
LLM.int8() preserves accuracy but is slower than FP16: quantization must also be checked for "whether the integer GEMM actually runs".

## Sources
- https://github.com/mit-han-lab/smoothquant/blob/c61476d728e42ae0d8a35e7e78494edcac3237b5/smoothquant/smooth.py
- https://github.com/mit-han-lab/smoothquant/blob/c61476d728e42ae0d8a35e7e78494edcac3237b5/smoothquant/fake_quant.py
- https://github.com/mit-han-lab/smoothquant/blob/c61476d728e42ae0d8a35e7e78494edcac3237b5/smoothquant/calibration.py
