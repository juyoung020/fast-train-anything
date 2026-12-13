# inject_hyperparams: move float hyperparameters such as lr and b2 into optimizer state arrays to change them during training without jit recompilation (`device-tensor-hyperparams`)

- Category: `jit-compilation`
- Bottleneck: `host-sync`, `recompilation`
- Repositories: 2

Also known as: Keep lr and step counters as device tensors so the scheduler updates them in place and graph replay reads the latest values / inject_hyperparams moves float hyperparameters like lr and b2 into optimizer state arrays so they change mid-training without jit recompilation (ints and bools stay static)

## Cases

### [google-deepmind/optax](../../analyses/google-deepmind__optax.md)

- Evidence: [optax/schedules/_inject.py · inject_hyperparams](https://github.com/google-deepmind/optax/blob/c285edbf5f66c6a99758dda3e8a75513b6dd1cc5/optax/schedules/_inject.py), [optax/schedules/_inject.py · _is_static_hyperparam](https://github.com/google-deepmind/optax/blob/c285edbf5f66c6a99758dda3e8a75513b6dd1cc5/optax/schedules/_inject.py)
- Use in training: Hot-reload lr by swapping only the state dict value.
- Pitfalls: integer args (e.g. ns_steps) remain static; changing them recompiles

### [microsoft/dion](../../analyses/microsoft__dion.md)

- Evidence: [dion/cuda_graph.py · CudaGraphOptimizer._sync_host_hyperparams](https://github.com/microsoft/dion/blob/7692479288f928a3d61d1cc58137b4dbe4f71000/dion/cuda_graph.py), [dion/scalar_opts.py · adamw_update_foreach](https://github.com/microsoft/dion/blob/7692479288f928a3d61d1cc58137b4dbe4f71000/dion/scalar_opts.py)
- Use in training: When wrapping a training loop that has an lr schedule in CUDA Graph or torch.compile, change only the values without recompiling or recapturing.
- Pitfalls: weight_decay in _fused_adamw_ is a float in every overload - tensor wd needs a separate _foreach_mul_ pass (one extra rounding)

```
torch._foreach_add_(state_steps, 1)        # bias correction step also increments on device
torch._fused_adamw_(X, ..., lr=lr_tensor, ...)  # tensor_lr overload
```

