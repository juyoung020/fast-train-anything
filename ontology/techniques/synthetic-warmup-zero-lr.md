# Before measuring, run training steps with fake batches, lr 0, beta 1 to finish kernel selection, graph capture, and allocation, then restore state (`synthetic-warmup-zero-lr`)

- Category: `launch-sync`
- Bottleneck: `gpu-idle`, `launch-overhead`, `measurement-error`, `recompilation`
- Repositories: 1

Also known as: Before measurement run training steps with fake batches, lr 0 and beta 1 to finish kernel selection, graph capture and allocation, then restore state

## Cases

### [mlcommons/training_results_v6.0](../../analyses/mlcommons__training_results_v6.0.md)

- Evidence: [NVIDIA/benchmarks/llama2_70b_lora/implementations/nemo/callback_warmup.py · create_synthetic_batch, WarmupCallback.on_data_init_start](https://github.com/mlcommons/training_results_v6.0/blob/eabf23a07b2a0c60a289ff871dc3a46fff0d0421/NVIDIA/benchmarks/llama2_70b_lora/implementations/nemo/callback_warmup.py)
- Use in training: Before RL training starts, finish torch.compile, CUDA Graph and cuBLAS selection with fake rollouts and updates, then restore the optimizer and scheduler
- Pitfalls: Even with lr 0 the Adam moments change, so state is preserved with beta=1 and bias_correction off
- Pitfalls: The validation path is warmed up separately (WARMUP_VALIDATION_STEPS=5)

```
group["betas"] = [1.0, 1.0]; group["bias_correction"] = False
group["lr"] = 0.0; group["weight_decay"] = 0.0
scheduler_state = context.scheduler.state_dict()
for step_idx in range(self.train_steps): train_module.train_step(...)
context.scheduler.load_state_dict(scheduler_state)   # restore state changed by warmup
```

