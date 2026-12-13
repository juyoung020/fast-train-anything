# Use pretrained MTP layers as speculative decoding drafts for rollout (about 90% one-layer acceptance) (`mtp-speculative-rollout`)

- Category: `speculative-decoding`
- Bottleneck: `latency-bound`
- Repositories: 1

Also known as: Use the pretraining MTP layer as the rollout speculative-decoding draft (layer-1 acceptance rate about 90%)

## Cases

### [ref/xiaomi](../../analyses/ref__xiaomi.md)

- Evidence: [https://arxiv.org/abs/2505.07608 · MTP](https://arxiv.org/abs/2505.07608)
- Effect: claim: AIME24 acceptance rate about 90% at layer 1, above 75% at layer 3; source: https://arxiv.org/abs/2505.07608; conditions: MiMo-7B
- Use in training: Speed up RL rollout decode.

