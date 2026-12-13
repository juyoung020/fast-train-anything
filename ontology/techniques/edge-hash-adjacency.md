# Build adjacency in O(N) via vertex-pair hash (KA·a+KB·b) (`edge-hash-adjacency`)

- Category: `algo-selection`
- Bottleneck: `algorithmic-complexity`
- Repositories: 1

Also known as: Build adjacency in O(N) with a vertex-pair hash (KA·a+KB·b)

## Cases

### [MmgTools/mmg](../../analyses/MmgTools__mmg.md)

- Evidence: [src/common/hash.c · MMG5_mmgHashTria](https://github.com/MmgTools/mmg/blob/8ed2259164fa4c90be6301d247ecb1db7bd61228/src/common/hash.c)
- Use in training: Use a hash instead of sorting to deduplicate contact pairs and neighbor pairs
- Pitfalls: If collision-chain space runs out, reallocate (hash->max) - initial size estimate matters

```
key = (MMG5_KA*(int64_t)ia + MMG5_KB*(int64_t)ib) % hash->siz;
```

