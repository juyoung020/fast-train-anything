# Enable TF32 matmul and cuDNN autotune to speed up convolutions and matmuls (`tf32-cudnn-autotune`)

- Category: `precision`
- Bottleneck: `memory-bandwidth`
- Repositories: 1

Also known as: Enable torch float32 matmul 'high' (TF32) + cudnn.benchmark

## Cases

### [google-deepmind/mujoco_playground](../../analyses/google-deepmind__mujoco_playground.md)

- Evidence: [mujoco_playground/_src/xpu.py · configure_torch_backends](https://github.com/google-deepmind/mujoco_playground/blob/6f0fd184bcc6e14d2cc30cb14a64b3fb0a16c918/mujoco_playground/_src/xpu.py)
- Use in training: Enable TF32 and cuDNN autotuning for PPO policy/value net training.
- Pitfalls: TF32 loses some policy-net precision; physics side stays Warp fp32

```
torch.set_float32_matmul_precision("high")
torch.backends.cudnn.benchmark = True
```

