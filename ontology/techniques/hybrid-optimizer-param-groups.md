# multi_transform/masked: different transforms per parameter label (matrices=Muon, rest=Adam) (`hybrid-optimizer-param-groups`)

- Category: `optimizer-design`
- Bottleneck: `developer-time`, `sample-efficiency`
- Repositories: 3

Also known as: Optimizer split by parameter type (2D hidden = Muon, embed, lm_head, 1D = AdamW) / Separate optimizers per parameter type (hidden 2D = Muon; embeddings, head, gains, biases = AdamW) / multi_transform/masked apply different transforms per parameter label (matrices=Muon, rest=Adam)

## Cases

### [KellerJordan/Muon](../../analyses/KellerJordan__Muon.md)

- Evidence: [muon.py · MuonWithAuxAdam](https://github.com/KellerJordan/Muon/blob/f98f1cacc0263b04290753e32be8d498c1efc806/muon.py)
- Use in training: Run two rules in one optimizer to keep a single step() call; Muon only for hidden layers of policy/value nets, Adam for input/output layers.
- Pitfalls: explicitly states Muon on the first conv filters, embeddings or output head hurts — groups must be separated
- Pitfalls: group keys strictly checked with assert (no keys besides lr, momentum, weight_decay, use_muon)

```
adam_groups = [dict(params=head_params, lr=0.22), dict(params=embed_params, lr=0.6), dict(params=scalar_params, lr=0.04)]
muon_group = dict(params=hidden_matrix_params, lr=0.05, momentum=0.95, use_muon=True)
```

### [MoonshotAI/Moonlight](../../analyses/MoonshotAI__Moonlight.md)

- Evidence: [examples/toy_train.py · get_optimizer](https://github.com/MoonshotAI/Moonlight/blob/c2ad5b20c605086526a179d36901bfc41b52b44b/examples/toy_train.py)
- Use in training: Classified automatically by name rules (embed_tokens, lm_head) and ndim.

### [google-deepmind/optax](../../analyses/google-deepmind__optax.md)

- Evidence: [optax/transforms/_combining.py · partition](https://github.com/google-deepmind/optax/blob/c285edbf5f66c6a99758dda3e8a75513b6dd1cc5/optax/transforms/_combining.py), [optax/transforms/_masking.py · masked](https://github.com/google-deepmind/optax/blob/c285edbf5f66c6a99758dda3e8a75513b6dd1cc5/optax/transforms/_masking.py)
- Use in training: Muon+AdamW mix.

