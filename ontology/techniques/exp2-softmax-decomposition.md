# Decompose softmax into max subtract, x/ln2, exp2, multiply by reciprocal sum (matching accelerator primitives) (`exp2-softmax-decomposition`)

- Category: `precision`
- Bottleneck: `instruction-throughput`, `numerical-drift`
- Repositories: 1

Also known as: Decompose softmax into max subtraction -> x/ln2 -> exp2 -> multiply by reciprocal of sum (matching accelerator primitive ops)

## Cases

### [apple-aiml-research/ml-stable-diffusion](../../analyses/apple-aiml-research__ml-stable-diffusion.md)

- Evidence: [python_coreml_stable_diffusion/attention.py · softmax (SPLIT_SOFTMAX)](https://github.com/apple-aiml-research/ml-stable-diffusion/blob/ea2805dc1945be20561c77e5f6d1d9a5a637cda2/python_coreml_stable_diffusion/attention.py)
- Use in training: In custom kernels write softmax as exp2 + reciprocal multiply (instead of division) and prevent FP16 overflow with max subtraction
- Pitfalls: Default SPLIT_SOFTMAX=False; enable after confirming gain on device

```
max_x = x.max(dim=dim, keepdim=True).values
x -= max_x
scaled_x = x * (1 / math.log(2))
exp_act = torch.exp2(scaled_x)
exp_sum_inv = 1 / exp_act.sum(dim=dim, keepdims=True)
return exp_act * exp_sum_inv
```

