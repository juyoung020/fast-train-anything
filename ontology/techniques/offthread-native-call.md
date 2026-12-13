# Release the GIL during Rust calls (py.detach) + Python ThreadPoolExecutor (num_threads=8) batch encoding (`offthread-native-call`)

- Category: `cpu-parallel`
- Bottleneck: `preprocessing-cost`, `python-overhead`, `tail-latency`
- Repositories: 2

Also known as: Release the GIL during Rust calls (py.detach) + batch encoding with a Python ThreadPoolExecutor (num_threads=8), rayon removed for no gain / Run long native simulation calls on libuv worker threads (not blocking the event loop)

## Cases

### [openai/tiktoken](../../analyses/openai__tiktoken.md)

- Evidence: [src/py.rs · py.detach](https://github.com/openai/tiktoken/blob/79dc2c0533685b893616c78160b5d9e40876e724/src/py.rs), [tiktoken/core.py · encode_batch](https://github.com/openai/tiktoken/blob/79dc2c0533685b893616c78160b5d9e40876e724/tiktoken/core.py)
- Use in training: Parallelize a tokenization data loader with threads instead of processes.

### [radarsimx/radarsimapp](../../analyses/radarsimx__radarsimapp.md)

- Evidence: [bridge.ts · callAsync](https://github.com/radarsimx/radarsimapp/blob/58b5cc357e8d0af581f96123752c86e0c2ad299f/bridge.ts)
- Use in training: Send simulation calls to a separate thread in training UIs and viewers so the dashboard does not freeze.
- Pitfalls: Argument buffers must not be touched until the callback, and two calls may interleave (comment)

```
function callAsync<T>(fn: NativeFunction, ...args: unknown[]): Promise<T> {
  fn.async(...args, (err, result) => ...)
```

