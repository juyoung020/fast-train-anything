# Split the time domain into windows trained sequentially, using the previous window's end prediction as the next initial condition (`time-window-marching`)

- Category: `warm-start-continuation`
- Bottleneck: `ill-conditioning`, `iteration-count`
- Repositories: 1

Also known as: Split the time domain into windows trained sequentially, using the previous window's final prediction as the next window's initial condition

## Cases

### [PINNeAPPle-Labs/PINNeAPPle](../../analyses/PINNeAPPle-Labs__PINNeAPPle.md)

- Evidence: [pinneapple_neural/trainer/time_marching.py · TimeMarchingTrainer.march](https://github.com/PINNeAPPle-Labs/PINNeAPPle/blob/78ab9dd54942c4f0fb6f090b25f0947aaf487681/pinneapple_neural/trainer/time_marching.py)
- Use in training: Split long-horizon problems into a curriculum of short windows.
- Pitfalls: A new network per window (model_factory) -> error accumulates at window boundaries

