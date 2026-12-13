# Vectorize a sequential recurrence as one cumulative XOR (scan) (`prefix-scan-vectorization`)

- Category: `vectorization`
- Bottleneck: `python-overhead`
- Repositories: 1

Also known as: Vectorize a sequential recursion with a single cumulative XOR (scan)

## Cases

### [the-dual-space/pysampling](../../analyses/the-dual-space__pysampling.md)

- Evidence: [src/pysampling/algorithms/sobol.py · SobolSampling._sample](https://github.com/the-dual-space/pysampling/blob/e509d965bc01fdca76443475c8c714e09ee55817/src/pysampling/algorithms/sobol.py)
- Use in training: Turn associative sequential updates (discounted cumulative reward, part of GAE) into accumulate/associative_scan.
- Pitfalls: highest_bit is still a Python loop (per point) - inferred remaining bottleneck

```
# _X[i, j] = _X[i-1, j] ^ V[C[i-1]] is a cumulative XOR down the
# column ... XOR-accumulate the per-step generators in one vectorized pass
_X[1:, j] = np.bitwise_xor.accumulate(V[C[: n_sequence - 1]])
```

