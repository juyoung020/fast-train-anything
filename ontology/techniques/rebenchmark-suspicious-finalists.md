# Measure quickly during search, then re-measure only the top candidates (default 8) with standard repetitions in a separate worker process to filter lucky configs (`rebenchmark-suspicious-finalists`)

- Category: `autotuning`
- Bottleneck: `developer-time`
- Repositories: 1

Also known as: Measure fast during the search and re-measure only the top candidates (default 8) with the standard repeat count in separate worker processes to filter out settings that happened to be timed fast

## Cases

### [pytorch/helion](../../analyses/pytorch__helion.md)

- Evidence: [helion/autotuner/base_search.py · _FINAL_REBENCHMARK_TOP_K_DEFAULT](https://github.com/pytorch/helion/blob/17a8d6d2ddd6f2b34f2a4e3b7de4f5734609cad1/helion/autotuner/base_search.py)
- Use in training: In your own tuner too, re-measure only the final top few in isolation so as not to be fooled by measurement noise
- Pitfalls: Re-measurement launches a new process per candidate and is expensive

```
# Use the standard do_bench effort for confirmation instead of the adaptive
# rebenchmark repeat, which can amplify a single optimistic subprocess timing.
```

