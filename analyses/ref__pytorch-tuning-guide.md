# Reference document: PyTorch Performance Tuning Guide

Source: https://docs.pytorch.org/tutorials/recipes/recipes/tuning_guide.html

## Key points
- Data loading (reducing preprocessing): `num_workers > 0`, `pin_memory=True` (making the GPU copy asynchronous).
- Training loop:
  - At evaluation time `no_grad`, and turn off the bias of a conv before BN.
  - Remove memset with `zero_grad(set_to_none=True)`.
  - Fuse pointwise operations with torch.compile and use channels_last.
  - Turn off checkpointing and debug APIs (anomaly detection, profiler).
- CPU: pin sockets with numactl, `OMP_NUM_THREADS`, `OMP_PROC_BIND`, `OMP_SCHEDULE`, `KMP_BLOCKTIME`, jemalloc/tcmalloc. Prevents excessive threads.
- GPU:
  - `torch.set_float32_matmul_precision`(TF32), CUDA Graphs("reduce-overhead"), `cudnn.benchmark=True`.
  - Avoid synchronizations such as `.item()`, `print` and `.cpu()`, and create tensors directly on the device.
  - AMP up to 3x, dimensions in multiples of 8, and for variable lengths preallocate memory with a maximum-length batch.
- Distributed: DDP instead of DataParallel, `no_sync` during accumulation, don't use `find_unused_parameters` and match layer order, and balance load with buckets by sequence length.

## Linked techniques
- no-host-sync, ddp-no-sync-grad-accumulation, pinned-host-staging, bf16-autocast-no-scaler → stanford-cs336__assignment2-systems.yaml
