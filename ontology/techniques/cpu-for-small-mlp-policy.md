# CPU recommended for on-policy MLP policy training (warns on GPU) (`cpu-for-small-mlp-policy`)

- Category: `algo-selection`
- Bottleneck: `launch-overhead`, `low-occupancy`, `pcie-transfer`
- Repositories: 1

Also known as: CPU recommended for on-policy MLP policy training (warns when using GPU)

## Cases

### [DLR-RM/stable-baselines3](../../analyses/DLR-RM__stable-baselines3.md)

- Evidence: [stable_baselines3/common/on_policy_algorithm.py · OnPolicyAlgorithm.__init__](https://github.com/DLR-RM/stable-baselines3/blob/928637704bac7a3334a82c5f01b5f022d514384c/stable_baselines3/common/on_policy_algorithm.py)
- Use in training: If the policy is small and the env is on CPU, keep the device on CPU, or conversely move the env to GPU too to eliminate transfers (no mixing).
- Pitfalls: With CPU NumPy envs and small batches, GPU launch/transfer overhead exceeds compute

```
"but it is primarily intended to run on the CPU when not using a CNN policy "
"Note: The model will train, but the GPU utilization will be poor and "
"the training might take longer than on CPU."
```

