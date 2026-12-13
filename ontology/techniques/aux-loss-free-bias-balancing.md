# Add per-expert bias to gate scores for top-k selection only, weights from original scores; bias -γ if overloaded, +γ if underloaded (`aux-loss-free-bias-balancing`)

- Category: `optimizer-design`
- Bottleneck: `load-imbalance`
- Repositories: 3

Also known as: Add per-expert bias to gate scores used only for selection (top-k), with weights from the original scores — bias updated -gamma if overloaded, +gamma if underloaded / MoE load balancing by a selection-bias update (gamma=0.001) instead of an auxiliary loss, with the sequence-level auxiliary loss minimal at alpha=0.0001 / Router bias used only for selection; gate weights from unbiased softmax (DeepSeek-V3 style)

## Cases

### [deepseek-ai/DeepSeek-V3](../../analyses/deepseek-ai__DeepSeek-V3.md)

- Evidence: [inference/model.py · Gate.forward (scores + self.bias, weights = original_scores.gather)](https://github.com/deepseek-ai/DeepSeek-V3/blob/9b4e9788e4a3a731f7567338ed15d3ec549ce03b/inference/model.py), [https://arxiv.org/abs/2412.19437 · 2.1.2 Auxiliary-Loss-Free Load Balancing](https://arxiv.org/abs/2412.19437)
- Effect: claim: vs aux loss HumanEval 40.2→46.3, GSM8K 70.7→74.5 (228.7B MoE); source: https://arxiv.org/abs/2412.19437; conditions: gamma=0.001 (14.3T tokens), then 0
- Use in training: Move load balancing out of the loss (bias updates) so an auxiliary loss does not hurt performance.

```
original_scores = scores
if self.bias is not None:
    scores = scores + self.bias
...
weights = original_scores.gather(1, indices)
```

### [kyegomez/OpenMythos](../../analyses/kyegomez__OpenMythos.md)

- Evidence: [open_mythos/main.py · MoEFFN.forward](https://github.com/kyegomez/OpenMythos/blob/155430a88d2a98322fc4c79b2a067792c3c9579a/open_mythos/main.py)
- Use in training: Balances expert load without an auxiliary loss, raising expert utilization without gradient contamination.

```
scores = F.softmax(logits, dim=-1)
_, topk_idx = (logits + self.router_bias).topk(self.topk, dim=-1)
topk_scores = scores.gather(-1, topk_idx)
```

### [ref/deepseek](../../analyses/ref__deepseek.md)

- Evidence: [https://arxiv.org/abs/2412.19437 · 2.1.2](https://arxiv.org/abs/2412.19437)
- Effect: claim: 1B MoE validation loss 2.258 (sequence auxiliary loss) -> 2.253; source: https://arxiv.org/abs/2412.19437; conditions: ablation
- Use in training: Keep the balancing term out of the loss so it does not hurt the main objective.

