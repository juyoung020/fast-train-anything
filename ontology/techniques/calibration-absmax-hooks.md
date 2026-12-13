# Max calibrator accumulates per-axis amax per batch (torch.max), fake-quantizes to E4M3 with 448/amax, single and per-axis CUDA extension paths (`calibration-absmax-hooks`)

- Category: `quantization`
- Bottleneck: `correctness-risk`, `gpu-idle`, `host-sync`
- Repositories: 2

Also known as: Accumulate the per-channel max|X| of every Linear input over 512 calibration samples with forward hooks / With the max calibrator, accumulate the per-axis amax across batches with a running max (torch.max) and fake-quantize to E4M3 with 448/amax, branching between single-axis and per-axis CUDA extensions

## Cases

### [NVIDIA/Model-Optimizer](../../analyses/NVIDIA__Model-Optimizer.md)

- Evidence: [modelopt/torch/quantization/calib/max.py · MaxCalibrator.collect](https://github.com/NVIDIA/Model-Optimizer/blob/2d4efa1e8a8bbc726079cf5e650813f930b66181/modelopt/torch/quantization/calib/max.py), [modelopt/torch/quantization/tensor_quant.py · scaled_e4m3_impl](https://github.com/NVIDIA/Model-Optimizer/blob/2d4efa1e8a8bbc726079cf5e650813f930b66181/modelopt/torch/quantization/tensor_quant.py)
- Use in training: Reference implementation of tensor/channel-wise scale calibration in FP8 training and QAT, but remove the asserts and go async inside a training loop
- Pitfalls: The three nan/inf/negative asserts in collect cause a GPU->CPU sync every time - GPU idles if used inside a training loop (calibration only)
- Pitfalls: A very small amax for which 448/amax overflows is treated as 0 (_FP8_ZERO_AMAX_THRESHOLD)
- Pitfalls: If the CUDA extension build fails it silently falls back to the eager path - check before measuring speed

```
local_amax = quant_utils.reduce_amax(x, axis=reduce_axis).detach()
assert not torch.any(torch.isnan(local_amax))   # host sync every batch
self._calib_amax = torch.max(self._calib_amax, local_amax)
...
if amax.numel() == 1: outputs = cuda_ext_fp8.fake_e4m3fy(inputs, amax)
elif amax.squeeze().ndim == 1: outputs = cuda_ext_fp8.fake_e4m3fy_with_axis(inputs, amax.squeeze(), axis)
```

### [mit-han-lab/smoothquant](../../analyses/mit-han-lab__smoothquant.md)

- Evidence: [smoothquant/calibration.py · get_act_scales](https://github.com/mit-han-lab/smoothquant/blob/c61476d728e42ae0d8a35e7e78494edcac3237b5/smoothquant/calibration.py)
- Use in training: Calibrate on the rollout observation distribution to keep low-precision inference of an RL policy stable
- Pitfalls: If the calibration data differs from the real input distribution the scale goes wrong (default 512 samples of the pile validation set, length 512)

```
comming_max = torch.max(tensor, dim=0)[0].float().cpu()
act_scales[name] = torch.max(act_scales[name], comming_max)
```

