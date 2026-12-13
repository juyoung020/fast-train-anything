# scale_by_shape: width transfer (sqrt(out/in)) or RMS matching (0.2·sqrt(max)) scaling (`update-rms-shape-scaling`)

- Category: `optimizer-design`
- Bottleneck: `developer-time`, `sample-efficiency`
- Repositories: 3

Also known as: Per-shape lr correction matching matrix update RMS to the AdamW level (0.2~0.4) / Scale update size by matrix shape (fan_out/fan_in) to make the learning rate width-independent / scale_by_shape with width transfer (sqrt(out/in)) or RMS matching (0.2·sqrt(max)) scaling

## Cases

### [KellerJordan/Muon](../../analyses/KellerJordan__Muon.md)

- Evidence: [muon.py · muon_update](https://github.com/KellerJordan/Muon/blob/f98f1cacc0263b04290753e32be8d498c1efc806/muon.py)
- Use in training: Built-in muP-style correction that reduces lr retuning when widening the model.
- Pitfalls: README: lr is in 'spectral norm units per update' — numeric scale differs from AdamW lr (default 0.02)

```
update = zeropower_via_newtonschulz5(update, steps=ns_steps)
update *= max(1, update.size(-2) / update.size(-1))**0.5
```

### [MoonshotAI/Moonlight](../../analyses/MoonshotAI__Moonlight.md)

- Evidence: [examples/toy_train.py · Muon.adjust_lr_for_muon](https://github.com/MoonshotAI/Moonlight/blob/c2ad5b20c605086526a179d36901bfc41b52b44b/examples/toy_train.py)
- Effect: claim: AdamW hyperparameters (lr, wd) reused as is for Muon, about 52% of FLOPs by scaling law; source: README.md; conditions: compute-optimal training
- Use in training: When switching an existing AdamW recipe to Muon, reuse the same lr and wd without re-tuning lr.
- Pitfalls: The RMS of an orthogonal matrix is 1/sqrt(max(A,B)), so multiplying by sqrt(max) gives RMS≈0.2 - the lr scale is completely different from the KellerJordan version (max(1,A/B)^0.5)
- Pitfalls: README warning: may not work well with small batches or when fine-tuning pretrained models (unverified)

```
A, B = param_shape[:2]
adjusted_ratio = 0.2 * math.sqrt(max(A, B))
adjusted_lr = lr * adjusted_ratio
```

### [google-deepmind/optax](../../analyses/google-deepmind__optax.md)

- Evidence: [optax/contrib/_muon.py · scale_by_shape](https://github.com/google-deepmind/optax/blob/c285edbf5f66c6a99758dda3e8a75513b6dd1cc5/optax/contrib/_muon.py)
- Use in training: Reuse AdamW lr directly for the Muon group.

