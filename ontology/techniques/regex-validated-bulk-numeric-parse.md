# Validate numeric blocks with a regex, then bulk-convert with np.fromstring/np.frombuffer (`regex-validated-bulk-numeric-parse`)

- Category: `preprocessing-reduction`
- Bottleneck: `preprocessing-cost`, `python-overhead`, `serialization`
- Repositories: 1

Also known as: Validate only numeric blocks with a regex, then bulk-convert with np.fromstring/np.frombuffer

## Cases

### [gerlero/foamlib](../../analyses/gerlero__foamlib.md)

- Evidence: [src/foamlib/_files/_parsing/_parser.py · _POSSIBLE_FLOAT, np.fromstring(data, sep=' '), _parse_binary_numeric_list (np.frombuffer)](https://github.com/gerlero/foamlib/blob/7d082beaead1883a0be73e83a19f2b388add3d03/src/foamlib/_files/_parsing/_parser.py)
- Use in training: When reading CFD/sim output as training data, convert byte blocks to NumPy in one shot instead of token-level parsing, and store in binary when possible.
- Pitfalls: If the binary integer width (int32/int64) is unknown, try candidate dtypes in turn

```
_POSSIBLE_FLOAT = re.compile(rb"[0-9.\-+einfatyEINFATY]++", re.ASCII)
...
ret = np.fromstring(data, sep=" ", dtype=self._dtype)
...
ret = np.frombuffer(contents, dtype=dtype, count=items, offset=pos).copy()
```

