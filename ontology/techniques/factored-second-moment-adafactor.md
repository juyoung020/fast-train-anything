# Factor second moment into row and column vectors (above min_dim_size_to_factor), decay 0.8, scaled by parameter scale (`factored-second-moment-adafactor`)

- Category: `optimizer-design`
- Bottleneck: `optimizer-state-memory`
- Repositories: 1

Also known as: Factor second moments into row/column vectors (at or above min_dim_size_to_factor), decay 0.8, multiply by parameter scale

## Cases

### [google-research/t5x](../../analyses/google-research__t5x.md)

- Evidence: [t5x/adafactor.py · Adafactor (factored, v_row/v_col, decay_rate=0.8)](https://github.com/google-research/t5x/blob/2045b332cf19887885a74ef1bd6b2adb2a7ca634/t5x/adafactor.py)
- Use in training: Optimizer state memory O(n+m)

