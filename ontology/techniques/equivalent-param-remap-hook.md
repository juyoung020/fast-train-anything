# Remap parameters via a state_dict load hook so optimized modules accept original weights unchanged (`equivalent-param-remap-hook`)

- Category: `verification`
- Bottleneck: `correctness-risk`
- Repositories: 1

Also known as: Convert parameters via a state_dict load hook so the optimized module accepts the original weights unchanged

## Cases

### [apple-aiml-research/ml-ane-transformers](../../analyses/apple-aiml-research__ml-ane-transformers.md)

- Evidence: [ane_transformers/huggingface/distilbert.py · correct_for_bias_scale_order_inversion](https://github.com/apple-aiml-research/ml-ane-transformers/blob/590eb35913622cdef217ebc5329047aab389ac98/ane_transformers/huggingface/distilbert.py)
- Use in training: When moving a trained policy into a restructured deployment module, convert parameters with a load hook and verify equivalence by output PSNR
- Pitfalls: Division is unstable when weight is near 0

```
# torch.nn.LayerNorm and LayerNormANE apply scale and bias terms in opposite orders.
state_dict[prefix + 'bias'] = state_dict[prefix + 'bias'] / state_dict[prefix + 'weight']
```

