# Device thread pool with one serial worker per accelerator (submit_serial) (`per-device-serial-worker-pool`)

- Category: `thread-sync-reduction`
- Bottleneck: `gpu-idle`, `load-imbalance`, `thread-oversubscription`
- Repositories: 1

Also known as: Device thread pool with one serial worker per accelerator (submit_serial) - layer replicas on several GPUs, calibration batches forwarded data-parallel, all futures drained on failure

## Cases

### [ModelCloud/GPTQModel](../../analyses/ModelCloud__GPTQModel.md)

- Evidence: [gptqmodel/looper/forward_executor.py · ForwardExecutor (device_thread_pool.submit_serial)](https://github.com/ModelCloud/GPTQModel/blob/1165802e35751d3914929233385057207e74079a/gptqmodel/looper/forward_executor.py), [gptqmodel/utils/threadx.py · _DeviceWorker](https://github.com/ModelCloud/GPTQModel/blob/1165802e35751d3914929233385057207e74079a/gptqmodel/utils/threadx.py)
- Use in training: One thread per GPU fills multiple GPUs concurrently without thread oversubscription or context contention (multi-GPU evaluation/calibration)
- Pitfalls: Library handles such as cuSOLVER need warm-up on the worker thread (scripts/repro_cusolver_threadx_warmup.py)

```
submitter = (
    device_thread_pool.submit_serial
    if device.type in ("cuda", "xpu", "npu", "mps")
    else device_thread_pool.submit
)
# Drain every already-submitted worker before propagating the first failure
```

