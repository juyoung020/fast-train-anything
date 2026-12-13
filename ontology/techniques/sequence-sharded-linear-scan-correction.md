# Shard sequence across devices, scan each with h0=0, correct y afterwards with the previous shard's last h and cumulative product prod(a) (`sequence-sharded-linear-scan-correction`)

- Category: `multi-device`
- Bottleneck: `algorithmic-complexity`, `communication`
- Repositories: 1

Also known as: Split the sequence across devices, each scans with h0=0, then post-correct y using the previous shard's last h and cumulative product prod(a)

## Cases

### [google-deepmind/recurrentgemma](../../analyses/google-deepmind__recurrentgemma.md)

- Evidence: [recurrentgemma/jax/pallas.py · multi_shard_correction, linear_rnn_shard_corrected_pallas_call](https://github.com/google-deepmind/recurrentgemma/blob/2efa84dac0e68e63547a27a18fa943c98f1c312e/recurrentgemma/jax/pallas.py)
- Use in training: Sequence-parallel training of long-sequence RNN/SSM

```
h[shard+1, t] = prod(a[shard+1, :t]) * h[shard, -1] + f(a, x)
```

