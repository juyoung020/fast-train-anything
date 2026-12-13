# Choose activation range calibration among ema (default), minmax, iqr (25-75 percentile, outlier-robust); tune representative data and count (`calibration-range-method-choice`)

- Category: `quantization`
- Bottleneck: `correctness-risk`
- Repositories: 1

Also known as: Choose activation range calibration among ema (default), minmax and iqr (25-75 percentile, outlier robust); tune representative data and count

## Cases

### [DEEPX-AI/dx-compiler](../../analyses/DEEPX-AI__dx-compiler.md)

- Evidence: [.deepx/toolsets/config-schema.md · calibration_method / calibration_num](https://github.com/DEEPX-AI/dx-compiler/blob/3213281dc77030eeaf4d9d12c058d303a1c7ac05/.deepx/toolsets/config-schema.md), [.deepx/memory/common_pitfalls.md · 3. Calibration Data Must Be Representative](https://github.com/DEEPX-AI/dx-compiler/blob/3213281dc77030eeaf4d9d12c058d303a1c7ac05/.deepx/memory/common_pitfalls.md)
- Use in training: Draw int8 policy deployment calibration data from real rollout observations and compare accuracy across range estimators
- Pitfalls: Calibrating with random or out-of-domain images compiles fine but accuracy collapses

```
| "iqr" | Interquartile Range (25th–75th percentile) — more robust to outliers than minmax |
calibration_num defaults to 100; the manual suggests trying several values (e.g. 1, 5, 10, 100, 1000)
```

