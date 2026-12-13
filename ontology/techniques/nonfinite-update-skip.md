# skip_not_finite/skip_large_updates: detect NaN, Inf, and huge updates with an on-device boolean and skip just that step (`nonfinite-update-skip`)

- Category: `convergence-control`
- Bottleneck: `host-sync`, `numerical-drift`
- Repositories: 1

Also known as: skip_not_finite/skip_large_updates decide NaN, Inf and huge updates as on-device booleans and skip only that step

## Cases

### [google-deepmind/optax](../../analyses/google-deepmind__optax.md)

- Evidence: [optax/transforms/_accumulation.py · skip_not_finite](https://github.com/google-deepmind/optax/blob/c285edbf5f66c6a99758dda3e8a75513b6dd1cc5/optax/transforms/_accumulation.py), [optax/transforms/_accumulation.py · skip_large_updates](https://github.com/google-deepmind/optax/blob/c285edbf5f66c6a99758dda3e8a75513b6dd1cc5/optax/transforms/_accumulation.py)
- Use in training: Do not discard a mixed-precision RL run over rare NaN steps.
- Pitfalls: skip count lives only in state (num_not_finite); checking it on host every step forces sync

