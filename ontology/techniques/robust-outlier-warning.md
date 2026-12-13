# Detect modified Z-score outliers (10x 1.4826·MAD) and abnormally slow first runs; recommend warmup and cache priming (`robust-outlier-warning`)

- Category: `measurement`
- Bottleneck: `measurement-error`, `tail-latency`
- Repositories: 1

Also known as: Detect modified-Z-score (1.4826 x MAD, 10x criterion) outliers and unusually slow first runs and recommend warmup and cache preparation

## Cases

### [sharkdp/hyperfine](../../analyses/sharkdp__hyperfine.md)

- Evidence: [src/outlier_detection.rs · OUTLIER_THRESHOLD](https://github.com/sharkdp/hyperfine/blob/c5161524980522320c7d3425e714cc0965a869a5/src/outlier_detection.rs), [src/output/warnings.rs · Warnings::InitialRunOutlier](https://github.com/sharkdp/hyperfine/blob/c5161524980522320c7d3425e714cc0965a869a5/src/output/warnings.rs)
- Use in training: If the first step (compilation, allocation) spikes, drop it with warmup, and treat middle outliers as system interference and re-measure

```
pub const OUTLIER_THRESHOLD: f64 = 1.4826 * 10.0;
```

