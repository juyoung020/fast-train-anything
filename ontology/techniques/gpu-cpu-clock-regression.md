# Incremental linear regression (Deming) correction when converting GPU timestamps to the CPU clock (`gpu-cpu-clock-regression`)

- Category: `measurement`
- Bottleneck: `measurement-error`
- Repositories: 1

Also known as: Calibrate GPU timestamps to the CPU clock with incremental linear regression (Deming)

## Cases

### [wolfpld/tracy](../../analyses/wolfpld__tracy.md)

- Evidence: [public/tracy/TracyCUDA.hpp · IncrementalRegression, tracyFromCUpti](https://github.com/wolfpld/tracy/blob/74af82a55a5a51318b57f5bc7cf32716311029c7/public/tracy/TracyCUDA.hpp)
- Use in training: When overlaying GPU kernel intervals and CPU environment steps on one timeline, calibrate both offset and slope
- Pitfalls: The two clocks drift, so subtracting a one-time offset alone makes GPU intervals slip in long runs

```
x_mean += (x - x_mean) / n;  y_mean += (y - y_mean) / n;
xy_scov += (x - x_mean_prev) * (y - y_mean);
float_t slope = (k + sqrt(k * k + 4 * delta * xy_scov * xy_scov)) / (2 * xy_scov);
double y_hat = slope * cuptiTime + intercept;
```

