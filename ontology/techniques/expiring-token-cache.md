# Token cache keyed on expiry time (with margin for needed time) (`expiring-token-cache`)

- Category: `data-pipeline`
- Bottleneck: `wallclock-eval-cost`
- Repositories: 1

Also known as: Token cache based on expiry time (with required time margin)

## Cases

### [llnl/hubcast](../../analyses/llnl__hubcast.md)

- Evidence: [src/hubcast/clients/utils.py · TokenCache.get](https://github.com/llnl/hubcast/blob/bbf25150f59f81b0941c77c30ce250027f20d96f/src/hubcast/clients/utils.py)
- Use in training: Estimate: minor auxiliary use such as not reissuing remote experiment-tracking/storage auth tokens on every request.

