# Clone a shared regex object per thread (128) and select by thread ID hash, removing internal scratch lock contention (`per-thread-clone-shared-state`)

- Category: `thread-sync-reduction`
- Bottleneck: `lock-contention`, `preprocessing-cost`
- Repositories: 1

Also known as: Clone the shared regex object as many times as the thread count (128) and pick by thread-ID hash - removes internal scratch lock contention

## Cases

### [openai/tiktoken](../../analyses/openai__tiktoken.md)

- Evidence: [src/lib.rs · MAX_NUM_THREADS / _get_tl_regex / hash_current_thread](https://github.com/openai/tiktoken/blob/79dc2c0533685b893616c78160b5d9e40876e724/src/lib.rs)
- Use in training: In multi-thread preprocessing, clone shared objects per thread.
- Pitfalls: fancy_regex find_at contends on the regex's internal mutable scratch - 'absolutely kills performance'

```
&self.regex_tls[hash_current_thread() % MAX_NUM_THREADS]
regex_tls: (0..MAX_NUM_THREADS).map(|_| regex.clone()).collect(),
```

