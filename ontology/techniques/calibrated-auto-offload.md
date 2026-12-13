# Calibrate and persist per-element and per-FLOP CPU cost constants and auto-place on CPU/GPU by size threshold (`calibrated-auto-offload`)

- Category: `scheduling-batching`
- Bottleneck: `launch-overhead`, `pcie-transfer`
- Repositories: 1

Also known as: Calibrate per-element and per-FLOP CPU cost constants, store them on disk and place work on CPU/GPU automatically by a size threshold

## Cases

### [runmat-org/runmat](../../analyses/runmat-org__runmat.md)

- Evidence: [crates/runmat-accelerate/src/native_auto.rs · ThresholdConfig, DEFAULT_CPU_ELEM_PER_ELEM, refresh_auto_offload_calibration](https://github.com/runmat-org/runmat/blob/6bd84db710142e9ed7d4a486fd7635925bc5d67f/crates/runmat-accelerate/src/native_auto.rs)
- Use in training: Automatically choose the sim path - CPU when entity counts are small, GPU when large (avoiding GPU loss on small batches)
- Pitfalls: Calibration results must be invalidated by device identity and version (CALIBRATION_VERSION)

```
const DEFAULT_CPU_ELEM_PER_ELEM: f64 = 1.0e-7;
const DEFAULT_CPU_REDUCTION_PER_ELEM: f64 = 1.2e-7;
const DEFAULT_CPU_MATMUL_PER_FLOP: f64 = 2.5e-11;
const SMALL_BATCH_DEFAULT_MIN_ELEMS: usize = 1_048_576;
```

