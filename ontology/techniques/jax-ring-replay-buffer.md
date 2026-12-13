# Fixed-size pytree ring buffer (.at[idx % size].set) + on-device uniform sampling (`jax-ring-replay-buffer`)

- Category: `memory-layout`
- Bottleneck: `host-sync`, `memory-capacity`
- Repositories: 1

## Cases

### [keraJLi/rejax](../../analyses/keraJLi__rejax.md)

- Evidence: [src/rejax/buffers.py · CircularBuffer.append / extend, ReplayBuffer.sample](https://github.com/keraJLi/rejax/blob/d7510951b7a89ca8463cb2a6d18e21750ec454ff/src/rejax/buffers.py)
- Use in training: Put even the replay of off-policy algorithms inside jit to remove host round trips
- Pitfalls: Large buffers multiply memory by the number of vmapped members — README recommends shrinking the buffer

```
idx = idx % self.size
data = jax.tree.map(lambda arr, b: arr.at[idx].set(b), self.data, batch)
next_index = (self.index + batch_size) % self.size
```

