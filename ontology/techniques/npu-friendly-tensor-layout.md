# Convert to accelerator-preferred layout: (B,S,C) to (B,C,1,S), Linear to 1x1 Conv2d (`npu-friendly-tensor-layout`)

- Category: `memory-layout`
- Bottleneck: `memory-bandwidth`, `tensor-core-underuse`
- Repositories: 1

Also known as: Convert to accelerator-preferred layout - (B,S,C) to (B,C,1,S), Linear to 1x1 Conv2d

## Cases

### [apple-aiml-research/ml-ane-transformers](../../analyses/apple-aiml-research__ml-ane-transformers.md)

- Evidence: [ane_transformers/reference/layer_norm.py · LayerNormANE.forward](https://github.com/apple-aiml-research/ml-ane-transformers/blob/590eb35913622cdef217ebc5329047aab389ac98/ane_transformers/reference/layer_norm.py), [ane_transformers/reference/multihead_attention.py · MultiHeadAttention.__init__](https://github.com/apple-aiml-research/ml-ane-transformers/blob/590eb35913622cdef217ebc5329047aab389ac98/ane_transformers/reference/multihead_attention.py)
- Use in training: Define policies for NPU/mobile deployment with accelerator-preferred layouts and ops (1x1 conv) from training time to avoid conversion loss
- Pitfalls: ANE pads the last axis to 64-byte alignment, so a small last axis (e.g. C last) inflates memory a lot (per research article, estimated basis)
- Pitfalls: LayerNorm must be implemented directly as a mean over the channel axis (dim=1)

```
# Principle 1: Picking the Right Data Format
# Migrate the data format from BSC to BC1S (most conducive to ANE)
inputs = inputs.transpose(1, 2).unsqueeze(2)
self.q_proj = nn.Conv2d(embed_dim, self.d_qk, 1)
```

