# Preload all surrogate weights (.npz) and distribution stats into memory at module import to remove inference latency (`eager-npz-weight-preload`)

- Category: `data-pipeline`
- Bottleneck: `latency-bound`, `serialization`
- Repositories: 1

## Cases

### [jxjo/AirfoilEditor](../../analyses/jxjo__AirfoilEditor.md)

- Evidence: [airfoileditor/model/neuralfoil_core/neuralfoil/core_api.py · _nn_parameters](https://github.com/jxjo/AirfoilEditor/blob/6d3686e499452650c194cd26fd0f8ab1e43eb36b/airfoileditor/model/neuralfoil_core/neuralfoil/core_api.py)
- Use in training: In worker processes or eval loops, keep small surrogates/tables memory-resident instead of reading from disk each call, and lazy-cache (LRU) multiple model sizes to cut startup cost.
- Pitfalls: Eagerly loads all sizes (8 variants xxsmall-xxxlarge) even unused, needlessly increasing process startup time and RAM (a lazy cache may be better)

```
_nn_parameters = {
    model_size: dict(np.load(parameter_file))
    for model_size, parameter_file in _nn_parameter_file_by_model_size.items()
}
```

