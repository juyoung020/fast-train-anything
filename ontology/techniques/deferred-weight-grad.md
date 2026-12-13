# Split backward into input grad (B) and weight grad (W), queue W and run it in bubbles (zero bubble) (`deferred-weight-grad`)

- Category: `async-pipelining`
- Bottleneck: `load-imbalance`
- Repositories: 1

Also known as: Split backward into input grad (B) and weight grad (W), queue W and run it in bubble slots (zero bubble)

## Cases

### [deepseek-ai/DualPipe](../../analyses/deepseek-ai__DualPipe.md)

- Evidence: [dualpipe/utils.py · WeightGradStore (put / flush / pop)](https://github.com/deepseek-ai/DualPipe/blob/030ce4325f4ebeb437da4ebc6d00a70469dd58ae/dualpipe/utils.py), [dualpipe/dualpipev.py · _backward_compute_chunk(enable_zb), _weight_chunk](https://github.com/deepseek-ai/DualPipe/blob/030ce4325f4ebeb437da4ebc6d00a70469dd58ae/dualpipe/dualpipev.py)
- Use in training: In pipelined or multi-stage models, send the dgrad the next stage waits on first, and do wgrad in idle time.
- Pitfalls: Activations and inputs must stay alive during the W delay, increasing memory.

```
class WeightGradStore:
    cache: List[Callable] = []
    funcs_queue = queue.Queue()
```

