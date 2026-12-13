# openai/tiktoken

- URL: https://github.com/openai/tiktoken
- commit: `79dc2c0533685b893616c78160b5d9e40876e724`
- relevance: partial

## Overview

The OpenAI BPE tokenizer (Rust core). A textbook of reducing preprocessing (tokenization) cost: per-thread regex clones remove lock contention, GIL release + a Python thread pool, caching the vocabulary itself instead of an LRU cache, FxHash.

## Speed claims

| Citation | Hardware | Scale | Value |
|---|---|---|---|
| tiktoken is between 3-6x faster than a comparable open source tokeniser | unknown | 1GB of text, GPT-2 tokenizer | 6 x speedup |

## Techniques

### per-thread-clone-shared-state — clone the shared regex object as many times as the thread count (128) and pick one by the hash of the thread ID: removes internal scratch lock contention

- Category `thread-sync-reduction`, Bottleneck lock-contention, preprocessing-cost
- Evidence: [src/lib.rs · MAX_NUM_THREADS / _get_tl_regex / hash_current_thread](https://github.com/openai/tiktoken/blob/79dc2c0533685b893616c78160b5d9e40876e724/src/lib.rs)

```
&self.regex_tls[hash_current_thread() % MAX_NUM_THREADS]
regex_tls: (0..MAX_NUM_THREADS).map(|_| regex.clone()).collect(),
```
- Pitfalls: fancy_regex find_at contends on the regex's internal mutable scratch: 'absolutely kills performance'
- Use in training: in multithreaded preprocessing, clone shared objects per thread.

### offthread-native-call — release the GIL during the Rust call (py.detach) + batch encoding with a Python ThreadPoolExecutor (num_threads=8); rayon was removed because it gave no gain

- Category `cpu-parallel`, Bottleneck python-overhead, preprocessing-cost
- Evidence: [src/py.rs · py.detach](https://github.com/openai/tiktoken/blob/79dc2c0533685b893616c78160b5d9e40876e724/src/py.rs)
- Evidence: [tiktoken/core.py · encode_batch](https://github.com/openai/tiktoken/blob/79dc2c0533685b893616c78160b5d9e40876e724/tiktoken/core.py)
- Use in training: parallelize the tokenization data loader with threads instead of processes.

### vocab-as-hot-cache — instead of an LRU cache (RwLock) of BPE results, make the vocabulary table lookup itself the cache: if a piece is a whole token, return immediately

- Category `preprocessing-reduction`, Bottleneck lock-contention, preprocessing-cost
- Evidence: [src/lib.rs · Caching comment / encode_ordinary](https://github.com/openai/tiktoken/blob/79dc2c0533685b893616c78160b5d9e40876e724/src/lib.rs)

```
// we could get rid of the cache, if we treat the set of tokens as a cache!
```
- Effect: FxHashMap gives 5-10% gain, 3x with a simple regex grammar (author's measurement in a comment)
- Pitfalls: an RwLock cache degraded multithreaded performance even for reads only (author's observation)
- Use in training: before making a preprocessing cache a lock-protected shared cache, see whether a static table can replace it.

## Verification

- unit: tests/test_encoding.py: encode-decode round trip

## Measurement method

- scripts/benchmark.py: 1GB text throughput

## Anti-patterns

- BPE merging as an O(mn) vector: a deliberate choice since n is small and cache locality beats a heap; large pieces branch to _byte_pair_merge_large (src/lib.rs)

