# LAMB allows 4x batch, cutting pipeline bubbles 87.5% at the same PP (`lamb-large-batch-fewer-bubbles`)

- Category: `optimizer-design`
- Bottleneck: `gpu-idle`
- Repositories: 1

Also known as: Enlarge the batch 4x with LAMB to cut pipeline bubbles 87.5% at the same PP

## Cases

### [ref/bytedance](../../analyses/ref__bytedance.md)

- Evidence: [https://arxiv.org/abs/2402.15627 · LAMB](https://arxiv.org/abs/2402.15627)
- Effect: claim: Bubbles reduced 87.5%; source: https://arxiv.org/abs/2402.15627; conditions: 175B
- Use in training: Scale the batch in settings with large PP bubbles.
- Pitfalls: The text says 4x while the ablation experiment says 3x

