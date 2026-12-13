# Hash n-gram tokens with per-layer multipliers and XOR, mod a per-head prime, for embedding lookup: O(1) memory lookup instead of compute (`hashed-ngram-embedding-lookup`)

- Category: `model-reduction`
- Bottleneck: `compute-bound`
- Repositories: 1

Also known as: Mix n-gram tokens with per-layer multipliers and XOR, mod by a different prime per head to get hash addresses for embedding lookup; O(1) memory lookup instead of compute

## Cases

### [deepseek-ai/Engram](../../analyses/deepseek-ai__Engram.md)

- Evidence: [engram_demo_v1.py · NgramHashMapping._get_ngram_hashes, find_next_prime](https://github.com/deepseek-ai/Engram/blob/fb7f84a21f91223715394a33a1dc24bbfb7f788e/engram_demo_v1.py)
- Use in training: Replace static patterns with hash lookups instead of compute; deterministic addresses allow prefetching.
- Pitfalls: Demo hash runs in numpy (CPU); production uses the TileKernels engram_hash kernel.

```
mix = (tokens[0] * multipliers[0])
for k in range(1, n):
    mix = np.bitwise_xor(mix, tokens[k] * multipliers[k])
head_hash = mix % mod
```

