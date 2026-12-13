# Importance ratio as length-normalized sequence likelihood ratio, clipping at sequence level (range 3e-4/4e-4) (`gspo-sequence-level-ratio`)

- Category: `optimizer-design`
- Bottleneck: `numerical-drift`, `sample-efficiency`
- Repositories: 1

Also known as: Importance ratio as a length-normalized sequence probability ratio, with clipping also at the sequence level (range 3e-4/4e-4)

## Cases

### [ref/alibaba](../../analyses/ref__alibaba.md)

- Evidence: [https://arxiv.org/abs/2507.18071 · GSPO](https://arxiv.org/abs/2507.18071)
- Effect: claim: No Routing Replay needed in MoE RL (about 10% of active experts change per update), inference-engine probabilities can be used as is; source: https://arxiv.org/abs/2507.18071; conditions: Qwen3-30B-A3B
- Use in training: Skip recomputing log-probabilities in the training engine to shorten the RL iteration time.
- Pitfalls: The clip range has completely different units from GRPO (0.2/0.27)

```
s_i = (pi_theta(y_i|x) / pi_old(y_i|x))^(1/|y_i|) = exp(mean token log-ratio)
```

