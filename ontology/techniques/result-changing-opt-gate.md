# Judge result-changing optimizations by accuracy (`result-changing-opt-gate`)

- Category: `measurement`
- Bottleneck: `correctness-risk`, `measurement-error`
- Repositories: 4

Also known as: Precision A/B comparing the results of two builds in dBc relative to the peak / Record accuracy (numerics.yaml) and latency (perf.yaml) together per device, runtime and precision / Split optimizations into result-preserving (graph, sync removal, debug off) and result-changing (substeps, iterations, collision frequency, shape simplification), checking the latter against a converged reference run and metrics

## Cases

### [PINNeAPPle-Labs/PINNeAPPle](../../analyses/PINNeAPPle-Labs__PINNeAPPle.md)

- Evidence: [benchmarks/_out/native_backend.md · max abs difference](https://github.com/PINNeAPPle-Labs/PINNeAPPle/blob/78ab9dd54942c4f0fb6f090b25f0947aaf487681/benchmarks/_out/native_backend.md)
- Use in training: Put a max-absolute-difference column of the two implementations in the speed table so a wrong fast result is not reported as a win.

### [newton-physics/newton](../../analyses/newton-physics__newton.md)

- Evidence: [docs/guide/performance.rst · Choose an accuracy metric](https://github.com/newton-physics/newton/blob/97fed3200ac90944a790de47b5daa90cb8c784bc/docs/guide/performance.rst)
- Use in training: Build a reference run before cutting substeps and iterations

### [qualcomm/ai-hub-models](../../analyses/qualcomm__ai-hub-models.md)

- Evidence: [src/qai_hub_models/models/yolov11_det/numerics.yaml · device_metrics](https://github.com/qualcomm/ai-hub-models/blob/f590637b947711f203b6eb99a0a417cd2c73ebe8/src/qai_hub_models/models/yolov11_det/numerics.yaml), [src/qai_hub_models/models/yolov11_det/perf.yaml · performance_metrics](https://github.com/qualcomm/ai-hub-models/blob/f590637b947711f203b6eb99a0a417cd2c73ebe8/src/qai_hub_models/models/yolov11_det/perf.yaml)
- Use in training: Leave results-altering optimizations such as quantization and low precision with speed and accuracy in the same table

```
- device: Samsung Galaxy S25  partial_metric: 46.1  precision: PRECISION_FLOAT  runtime: RUNTIME_TFLITE
- device: Samsung Galaxy S25  partial_metric: 37.2  precision: PRECISION_W8A8   runtime: RUNTIME_TFLITE
```

### [radarsimx/radarsimpy](../../analyses/radarsimx__radarsimpy.md)

- Evidence: [benchmarks/precision_ab.py · capture / compare](https://github.com/radarsimx/radarsimpy/blob/ed8310e6a2c0d6d77675cc278e8413c08448d807/benchmarks/precision_ab.py)
- Use in training: For precision-lowering optimizations, save same-scene results and judge by error relative to the peak
- Pitfalls: Laptop-GPU wall clock shakes by a few percent between builds - only larger differences are meaningful (file comment)

