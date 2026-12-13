# Group experts by node, keep top topk_groups groups by group score (sum of top 2), then top-k within them (`node-limited-group-routing`)

- Category: `parallelism-model`
- Bottleneck: `communication`, `network-bandwidth`
- Repositories: 1

Also known as: Group experts by node, keep only the top topk_groups groups by group score (sum of top 2), then top-k within — caps nodes per token (V3 training M=4)

## Cases

### [deepseek-ai/DeepSeek-V3](../../analyses/deepseek-ai__DeepSeek-V3.md)

- Evidence: [inference/model.py · Gate.forward](https://github.com/deepseek-ai/DeepSeek-V3/blob/9b4e9788e4a3a731f7567338ed15d3ec549ce03b/inference/model.py)
- Effect: claim: Max 4 nodes per token, avg 3.2 experts per node → up to 13 experts at the same comm cost; source: https://arxiv.org/abs/2412.19437; conditions: IB 50GB/s vs NVLink 160GB/s
- Use in training: Cap slow-link (IB) traffic at the routing stage.

```
group_scores = scores.topk(2, dim=-1)[0].sum(dim=-1)
indices = group_scores.topk(self.topk_groups, dim=-1)[1]
mask = scores.new_ones(x.size(0), self.n_groups, dtype=bool).scatter_(1, indices, False)
```

