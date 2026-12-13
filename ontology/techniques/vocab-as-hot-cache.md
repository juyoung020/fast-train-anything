# Use vocabulary table lookup itself as the cache instead of an LRU (RwLock) BPE cache: return immediately if a piece is a whole token (`vocab-as-hot-cache`)

- Category: `preprocessing-reduction`
- Bottleneck: `lock-contention`, `preprocessing-cost`
- Repositories: 1

Also known as: Use the vocabulary-table lookup itself as the cache instead of a BPE-result LRU cache (RwLock) - return immediately if a piece is a whole token

## Cases

### [openai/tiktoken](../../analyses/openai__tiktoken.md)

- Evidence: [src/lib.rs · Caching comment / encode_ordinary](https://github.com/openai/tiktoken/blob/79dc2c0533685b893616c78160b5d9e40876e724/src/lib.rs)
- Effect: claim: FxHashMap gives a 5-10% gain, 3x for a simple regex grammar; source: src/lib.rs; conditions: The author's measurement in a comment
- Use in training: Before building a preprocessing cache as a locked shared cache, see whether a static table can replace it.
- Pitfalls: An RwLock cache degraded multi-thread performance even for reads only (author's observation)

```
// we could get rid of the cache, if we treat the set of tokens as a cache!
```

