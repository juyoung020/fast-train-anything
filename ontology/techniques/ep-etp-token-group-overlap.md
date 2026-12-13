# Separate ETP and EDP groups for MoE, overlapping all-to-all with expert compute per token group (`ep-etp-token-group-overlap`)

- Category: `communication-overlap`
- Bottleneck: `communication`
- Repositories: 1

Also known as: Give MoE separate ETP and EDP groups and overlap all-to-all with expert computation per token group

## Cases

### [ref/minimax](../../analyses/ref__minimax.md)

- Evidence: [https://arxiv.org/abs/2501.08313 · EP-ETP overlap](https://arxiv.org/abs/2501.08313)
- Effect: claim: Pure MoE communication burden down 50%; source: https://arxiv.org/abs/2501.08313; conditions: 1,500-2,500 H800
- Use in training: Hide MoE training communication.

