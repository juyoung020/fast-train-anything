# KellerJordan/cifar10-airbench

## Overview
CIFAR-10 training speedrun. 94% in 2.59 s, 96% in 27.3 s (A100). A dependency-free single-file PyTorch script containing the data pipeline, initialization, optimizer, compilation and measurement tricks: a "textbook for cutting training time". Lineage of hlb-CIFAR10, paper arXiv 2404.00498.

## Speed claims
| Script | Accuracy | Time | PFLOPs |
|---|---|---|---|
| airbench94_muon.py | 94.01% | 2.59s | 0.29 |
| airbench96_faster.py | 96.00% | 27.3s | 3.1 |
| (legacy) airbench94_compiled | 94.01% | 3.09s | 0.36 |
| Baseline ResNet-18 | 96.0% | 7 min | 32.3 |

## Techniques
### 1. GPU-resident data + batched augmentation (gpu-resident-dataset-augmentation): reducing preprocessing
```python
data = torch.load(data_path, map_location=torch.device("cuda"))
self.images = (self.images.half() / 255).permute(0, 3, 1, 2).to(memory_format=torch.channels_last)
# random translation: masks per shift amount (2r+1) times × 2, instead of per-image slices
for s in range(-r, r+1):
    mask = (shifts[:, 0] == s); images_tmp[mask] = images[mask, :, r+s:r+s+crop_size, :]
```
There is no DataLoader, worker threads, pinned memory or H2D transfer. Moving uint8 to the GPU and then transforming is faster than reading preprocessed fp16 (comment).

### 2. One-time cache of deterministic preprocessing (precompute-once-augment-cache) + alternating flip (alternating-flip-augmentation)
Normalization, random flip and reflection padding only at epoch 0. Subsequent epochs use crop + a full flip on odd epochs.

### 3. Patch whitening initialization (patch-whitening-init)
eigh of the 2×2 patch covariance → ±eigenvectors/√(λ+ε) go into the first conv, with the weights frozen. Biases are trained for only 3 epochs (via a detach argument, without recompilation).

### 4. Muon + fused SGD (newton-schulz-orthogonalized-update)
Conv filters use Muon (3 NS iterations, weight norm re-normalized to √fan_out each step); biases and the head use `SGD(fused=True)`.

### 5. Compilation (precompile-workload, static-args-recompile-guard, channels-last-cudnn-benchmark)
A max-autotune compiled model is reused over 200 runs, with the first run as a warmup using fake labels. The 96 version switches between two compiled models, bias trained/frozen, via state_dict.

### 6. Proxy-model hard-example selection (proxy-model-hard-example-selection): 96 version
A proxy model of width 32/64/64 records the top 512 losses out of a batch of 1024 as a mask (backward once every 4 steps), and the large model trains on only half using that mask.

## Verification and measurement
- Sum only the training interval with CUDA events (excluding evaluation, logging and TTA), elapsed_time after torch.cuda.synchronize.
- Mean and standard deviation over n=200, source code saved in log.pt.

## Anti-patterns
- (None): rather, a textbook example of keeping evaluation and logging outside the timer.

## Sources
- https://github.com/KellerJordan/cifar10-airbench/blob/4c1b6d1e3889b037efadcfd5c0ea65b246592362/airbench94_muon.py
- https://github.com/KellerJordan/cifar10-airbench/blob/4c1b6d1e3889b037efadcfd5c0ea65b246592362/airbench96_faster.py
- https://github.com/KellerJordan/cifar10-airbench/blob/4c1b6d1e3889b037efadcfd5c0ea65b246592362/README.md
