# Retry only retryable errors with exponential backoff (`async-retry-exponential-backoff`)

- Category: `data-pipeline`
- Bottleneck: `tail-latency`
- Repositories: 1

## Cases

### [llnl/hubcast](../../analyses/llnl__hubcast.md)

- Evidence: [src/hubcast/retry.py · retry_async](https://github.com/llnl/hubcast/blob/bbf25150f59f81b0941c77c30ce250027f20d96f/src/hubcast/retry.py), [src/hubcast/clients/utils.py · with_retries](https://github.com/llnl/hubcast/blob/bbf25150f59f81b0941c77c30ce250027f20d96f/src/hubcast/clients/utils.py)
- Use in training: Wrap distributed training/remote eval workers so they do not die on transient errors (storage, HTTP 429). Unrelated to training speed itself.
- Pitfalls: Without narrowing retry targets via retry_if, permanent errors are retried too, only adding latency.

```
RETRYABLE_STATUSES = frozenset({429, 500, 502, 503, 504})
delay = 2**attempt
```

