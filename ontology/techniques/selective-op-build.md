# Register and link only kernels in the operator list extracted from the model (smaller binary) (`selective-op-build`)

- Category: `codegen`
- Bottleneck: `developer-time`, `memory-capacity`
- Repositories: 1

Also known as: Register and link only the needed kernels from the operator list extracted from the model (smaller binary)

## Cases

### [pytorch/executorch](../../analyses/pytorch__executorch.md)

- Evidence: [docs/source/kernel-library-selective-build.md · High Level Architecture](https://github.com/pytorch/executorch/blob/5c1e0df609ffae5c6373f5fbbebb28de1ddb6efd/docs/source/kernel-library-selective-build.md)
- Effect: claim: Core library about 50kB (without operators or delegates); source: docs/source/kernel-library-selective-build.md; conditions: kernel library not included
- Use in training: Link only the operator kernels actually used in the deployed policy binary

```
1. For each of the models we plan to run, we extract op info from it ...
2. An op info aggregator will collect these model op info and merge them
3. A kernel resolver ... makes a decision on which kernels to be registered
```

