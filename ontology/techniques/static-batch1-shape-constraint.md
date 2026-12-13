# NPU compilation needs batch 1 and static shapes: fix dummy input batch to 1 at export and check input names (`static-batch1-shape-constraint`)

- Category: `verification`
- Bottleneck: `correctness-risk`, `developer-time`
- Repositories: 1

Also known as: NPU compilation supports only batch 1 and static shapes - fix the dummy input to batch 1 on export and check input names match

## Cases

### [DEEPX-AI/dx-compiler](../../analyses/DEEPX-AI__dx-compiler.md)

- Evidence: [.deepx/memory/common_pitfalls.md · 1. Batch Size Must Be 1 / 4. Dynamic Shapes Not Supported](https://github.com/DEEPX-AI/dx-compiler/blob/3213281dc77030eeaf4d9d12c058d303a1c7ac05/.deepx/memory/common_pitfalls.md)
- Use in training: Add batch-1, static-shape and input-name checks to the board policy export script
- Pitfalls: Input names can change after onnx-simplifier - recheck config inputs keys

```
for inp in model.graph.input:
    shape = [d.dim_value for d in inp.type.tensor_type.shape.dim]
    assert shape[0] == 1
```

