# Compress long-data Hankel matrices by computing only the R factor (mode="r") (`r-only-qr-compression`)

- Category: `linear-algebra`
- Bottleneck: `algorithmic-complexity`, `memory-capacity`
- Repositories: 1

## Cases

### [dagghe/pyOMA2](../../analyses/dagghe__pyOMA2.md)

- Evidence: [src/pyoma2/functions/ssi.py · build_hank (method 'dat': np.linalg.qr(Ys.T, mode='r'))](https://github.com/dagghe/pyOMA2/blob/8aad6c402dd2220daaff5d498498a2f5beded314/src/pyoma2/functions/ssi.py)
- Use in training: When fitting linear models to long trajectory data, keep only R without forming Q so memory is independent of data length.
- Pitfalls: ValueError if too little data per block — reduce nb and br

```
R21 = np.linalg.qr(Ys.T, mode="r").T
```

