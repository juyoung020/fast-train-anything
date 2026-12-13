# Fold rollouts sharing prefixes into a trie so shared tokens are forwarded once (tree attention) (`prefix-trie-packing`)

- Category: `scheduling-batching`
- Bottleneck: `activation-memory`, `compute-bound`
- Repositories: 1

Also known as: Fold rollouts sharing common prefixes into a trie so shared tokens are forwarded once (tree attention)

## Cases

### [huggingface/trl](../../analyses/huggingface__trl.md)

- Evidence: [trl/trainer/async_grpo_trainer.py · TreeRow](https://github.com/huggingface/trl/blob/ac4d8de895a5435b3ca39c9a4850bf518d1d3eae/trl/trainer/async_grpo_trainer.py), [trl/trainer/async_grpo_trainer.py · tree_attention](https://github.com/huggingface/trl/blob/ac4d8de895a5435b3ca39c9a4850bf518d1d3eae/trl/trainer/async_grpo_trainer.py)
- Use in training: Cuts prompt forward passes G× for GRPO groups (G responses per prompt) and multi-turn rollouts
- Pitfalls: Node key must be (token, next token) so each node has one next-token label — costs one extra token per branch
- Pitfalls: Token budget counts unique tokens, not raw; same group_id goes to the same row

```
One DP rank's forward: its samples folded into a prefix trie, so a token shared by several samples is forwarded
once. ... the decoder's per-token work drops by the packing ratio (raw tokens ÷ unique tokens).
A node is keyed on its token *and* the next one, so samples share a token only when they also agree on what follows
```

