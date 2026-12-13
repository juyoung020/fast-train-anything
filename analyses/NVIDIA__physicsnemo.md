# NVIDIA/physicsnemo — physics AI training framework

## Overview
Models such as FNO, MeshGraphNet, Transolver, DoMINO and GraphCast, with data pipelines. The parts overlapping with simulation speedup are GPU data generation, CUDA graphs for training steps, and an I/O pump.

## Speed claims
No numbers in the repository code.

## Techniques
1. **On-the-fly GPU data generation** (`datapipes/benchmarks/darcy.py`): Warp kernel generates random permeability → multigrid red-black SOR → batch tensor. The convergence check runs `inf_residual.numpy()` every `iterations_per_convergence_check` iterations.
2. **Red-black multigrid SOR**: alternate color 0/1 kernels with in-place updates, `omega = min(2/(1+sin(pi/(n+1))), max)`.
3. **StaticCaptureTraining** (`utils/capture.py`): 11 warmups on a side stream, then forward+AMP is recorded as `torch.cuda.graph` on the 12th, and replayed afterwards. With DDP, barrier + 10 s delay (workaround). `zero_grad(set_to_none=True)`.
4. **IOPump** (`datapipes/io_pump.py`): dispatcher thread + semaphore depth backpressure + FIFO queue + exception propagation. dispatch_fn must not launch kernels.

## Use in training
Surrogate-model training: run the data simulation on the same GPU to remove I/O, CUDA graph for the step, and a backpressure pump for disk data.

## Sources
- https://github.com/NVIDIA/physicsnemo/blob/9e5d1e171a883940ba3cd512cabbf3abf559bac1/physicsnemo/datapipes/benchmarks/darcy.py
- https://github.com/NVIDIA/physicsnemo/blob/9e5d1e171a883940ba3cd512cabbf3abf559bac1/physicsnemo/utils/capture.py
- https://github.com/NVIDIA/physicsnemo/blob/9e5d1e171a883940ba3cd512cabbf3abf559bac1/physicsnemo/datapipes/io_pump.py
