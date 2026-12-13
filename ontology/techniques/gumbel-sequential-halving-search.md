# Sample Gumbel-top-k candidates at the root and allocate simulations by sequential halving → policy improvement with few simulations (`gumbel-sequential-halving-search`)

- Category: `algo-selection`
- Bottleneck: `sample-efficiency`, `wallclock-eval-cost`
- Repositories: 1

Also known as: Sample Gumbel-top-k candidates at root and allocate simulations by sequential halving, improving policy even with few simulations

## Cases

### [google-deepmind/mctx](../../analyses/google-deepmind__mctx.md)

- Evidence: [mctx/_src/policies.py · gumbel_muzero_policy](https://github.com/google-deepmind/mctx/blob/428bfb7e1c931715cd3d74f9c65e9991afd86df8/mctx/_src/policies.py), [mctx/_src/seq_halving.py · score_considered](https://github.com/google-deepmind/mctx/blob/428bfb7e1c931715cd3d74f9c65e9991afd86df8/mctx/_src/seq_halving.py)
- Use in training: Search-based training with a much smaller simulation budget

