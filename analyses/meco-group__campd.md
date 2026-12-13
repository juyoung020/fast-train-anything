# meco-group/campd

## Overview
Generates Franka arm trajectories with a diffusion model conditioned on context (obstacles) (companion code of arXiv 2510.14615). It contains a YAML + registry configuration, HF Accelerate, TorchJD multi-objective, and **CUDA graph training and inference**. From the viewpoint of speeding up the training loop, a polished reference implementation of "how to safely put CUDA graphs into a PyTorch training step".

## Speed claims
No numbers in the repository.

## Techniques
### 1. Training-step CUDA graph (`cuda-graph-capture`)
- `src/campd/training/base.py` `_TrainCUDAGraphManager`
- Flow: 3 warm-up iterations (side stream, eager) → capture (only fwd + scaled bwd) → afterwards copy into static buffers with `copy_batch` and `replay`, and unscale/clip/`optimizer.step`/`scaler.update` outside the graph.
```python
with torch.cuda.graph(self._graph, stream=self._graph_stream):
    self.optimizer.zero_grad(set_to_none=True)
    losses_g, _, info_g = self.objective.step(self.model, batch)
    total_g.backward()
```
- Pitfalls: `capturable=True`, fixed batch (incomplete batches skipped), DDP and TorchJD not possible, the scheduler is managed outside.

### 2. Capturing the whole inference loop (`whole-sampling-loop-graph`)
- `model.py` `sample`: context embedding + all denoise steps + hard conditioning in a single graph. 5 warm-up iterations.

### 3. Side techniques
- `fixed-capacity-buffers`: pad to the maximum count per obstacle type (`context_buffer_sizes`).
- `throttled-host-logging`: loss `.item()` only every `log_every_n_steps=10`.
- `manual-gc-schedule`: `gc.collect()` between epochs after `gc.disable()`.
- `batched-cfg-doubling`: CFG conditional/unconditional in one pass with the batch doubled.
- `hoist-invariant-precompute`: context embedding once outside the loop.
- `analytical-first-denoise-step`: skip the network evaluation at the first step.
- `inference-step-count-reduction`: inference scheduler and number of steps are swappable.

## Verification and measurement
- pytest unit tests (CI), collision and feasibility verification with `FrankaTrajectoryValidator`.
- No speed measurement script.

## Use in training
If a PPO update with a small MLP is launch-bound, port it as is: static minibatch buffer + fwd/bwd capture + outer step. If a diffusion policy is used in rollouts, capture the whole sampling loop.

## Sources
- https://github.com/meco-group/campd/blob/ad0a3228791842e5d0dcb38d8fbfac78ff095e20/src/campd/training/base.py
- https://github.com/meco-group/campd/blob/ad0a3228791842e5d0dcb38d8fbfac78ff095e20/src/campd/models/diffusion/model.py
- https://github.com/meco-group/campd/blob/ad0a3228791842e5d0dcb38d8fbfac78ff095e20/examples/franka/configs/spheres/inference.yaml
