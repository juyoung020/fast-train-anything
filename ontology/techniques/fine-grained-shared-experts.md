# Split experts finely to increase active combinations; isolate common knowledge in always-on shared experts (`fine-grained-shared-experts`)

- Category: `model-reduction`
- Bottleneck: `compute-bound`
- Repositories: 1

Also known as: Split experts finely to increase active combinations and isolate common knowledge into always-on shared experts

## Cases

### [deepseek-ai/DeepSeek-MoE](../../analyses/deepseek-ai__DeepSeek-MoE.md)

- Evidence: [README.md · fine-grained expert segmentation and shared experts isolation](https://github.com/deepseek-ai/DeepSeek-MoE/blob/66edeee5a4f75cbd76e0316229ad101805a90e01/README.md)
- Effect: claim: Matches 7B dense at ~40% compute; source: README.md; conditions: 2T tokens
- Use in training: Architecture choice that increases capacity at the same FLOPs.

