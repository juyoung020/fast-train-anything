# llnl/hubcast (relevance: none)

- An aiohttp service that verifies webhooks between GitHub (source) and GitLab (internal CI), mirrors branches, and sends CI status back (`docs/ARCHITECTURE.md`).
- No training or simulation performance techniques. There are only two small operational ones: retrying only retryable errors such as 429/5xx with exponential backoff (`2**attempt`) (`src/hubcast/retry.py::retry_async`, `clients/utils.py::with_retries`), and a token cache that leaves headroom on the expiry time (`clients/utils.py::TokenCache`).
- Use in training: wrap remote evaluation or storage workers so they do not die on transient errors. Unrelated to speed.
- Source: https://github.com/llnl/hubcast/blob/bbf25150f59f81b0941c77c30ce250027f20d96f/src/hubcast/retry.py
