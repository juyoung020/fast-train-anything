# Write fields as binary (tobytes), optional compression (`binary-format-io`)

- Category: `data-pipeline`
- Bottleneck: `serialization`
- Repositories: 1

## Cases

### [gerlero/foamlib](../../analyses/gerlero__foamlib.md)

- Evidence: [src/foamlib/_files/_encoding.py · format_ == 'binary' → value.tobytes()](https://github.com/gerlero/foamlib/blob/7d082beaead1883a0be73e83a19f2b388add3d03/src/foamlib/_files/_encoding.py)
- Use in training: Store bulk sim snapshots in binary instead of ASCII to cut read/write cost.

