# Train with 100 steps, infer with fewer num_inference_steps/timesteps or a different scheduler (DPM-Solver etc.) (`inference-step-count-reduction`)

- Category: `model-reduction`
- Bottleneck: `algorithmic-complexity`
- Repositories: 1

Also known as: 100 training steps; inference reduced via num_inference_steps/timesteps or swapped to another scheduler (DPM-Solver etc.)

## Cases

### [meco-group/campd](../../analyses/meco-group__campd.md)

- Evidence: [src/campd/models/diffusion/model.py · SamplingCfg.num_inference_steps / timesteps / inference_scheduler_cls](https://github.com/meco-group/campd/blob/ad0a3228791842e5d0dcb38d8fbfac78ff095e20/src/campd/models/diffusion/model.py), [examples/franka/configs/spheres/inference.yaml · sampling_cfg](https://github.com/meco-group/campd/blob/ad0a3228791842e5d0dcb38d8fbfac78ff095e20/examples/franka/configs/spheres/inference.yaml)
- Use in training: When using a diffusion policy for RL rollout action generation, switch to a scheduler with fewer inference steps and judge by success rate.
- Pitfalls: The example config uses DDPMScheduler as is, so the user must turn on the inference-step savings

