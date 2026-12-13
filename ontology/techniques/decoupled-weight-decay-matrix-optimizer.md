# Decoupled weight decay for orthogonalizing optimizers too (large-scale training stability) (`decoupled-weight-decay-matrix-optimizer`)

- Category: `optimizer-design`
- Bottleneck: `numerical-drift`
- Repositories: 1

## Cases

### [MoonshotAI/Moonlight](../../analyses/MoonshotAI__Moonlight.md)

- Evidence: [examples/toy_train.py · Muon.step](https://github.com/MoonshotAI/Moonlight/blob/c2ad5b20c605086526a179d36901bfc41b52b44b/examples/toy_train.py)
- Use in training: Prevents weight/activation RMS from growing beyond the bf16 range in long training (one of the README's 'two keys to scaling up').
- Pitfalls: wd is multiplied by the pre-correction lr while the update uses the post-correction lr - mixing them makes decay depend on matrix size

```
p.data.mul_(1 - lr * wd)
p.data.add_(u, alpha=-adjusted_lr)
```

