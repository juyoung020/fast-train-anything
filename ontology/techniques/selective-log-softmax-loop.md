# Replace log_softmax->gather with a row loop + logsumexp to cut peak memory (`selective-log-softmax-loop`)

- Category: `memory-saving`
- Bottleneck: `activation-memory`
- Repositories: 1

Also known as: Replace log_softmax→gather with a row loop and logsumexp to cut peak memory

## Cases

### [huggingface/trl](../../analyses/huggingface__trl.md)

- Evidence: [trl/trainer/utils.py · selective_log_softmax](https://github.com/huggingface/trl/blob/ac4d8de895a5435b3ca39c9a4850bf518d1d3eae/trl/trainer/utils.py)
- Use in training: Avoid materializing the full [B,T,V] log_softmax tensor when computing policy log-probs
- Pitfalls: logsumexp approach is unstable in bf16 → falls back to per-row log_softmax

```
selected_logits = torch.gather(logits, dim=-1, index=index)
# loop to reduce peak mem consumption
logsumexp_values = torch.stack([torch.logsumexp(lg, dim=-1) for lg in logits])
per_token_logps = selected_logits - logsumexp_values.unsqueeze(-1)
```

