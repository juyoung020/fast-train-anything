# Grow the result buffer in chunks estimated from remaining time fraction (`geometric-result-buffer-growth`)

- Category: `memory-layout`
- Bottleneck: `memory-bandwidth`
- Repositories: 1

Also known as: Grow the result buffer in chunks, estimated from the remaining-time ratio

## Cases

### [simupy/simupy](../../analyses/simupy__simupy.md)

- Evidence: [simupy/block_diagram.py · SimulationResult.allocate_space](https://github.com/simupy/simupy/blob/1c2c43af5d2363b8e85628a0681d2598ee00dd00/simupy/block_diagram.py)
- Use in training: When recording trajectories of unknown length, preallocate the expected length instead of appending every step
- Pitfalls: Concatenating with np.r_ copies everything every time

```
more_rows = int((self.tF - t) * self.t.size / (t - self.t0)) + 1
more_rows = max(min(more_rows, self.max_allocation), 1)
```

