# Codegen expensive functions as piecewise polynomial approximations (`polyfit-approx-function`)

- Category: `precision`
- Bottleneck: `fp64-throughput`
- Repositories: 1

Also known as: Code-generate expensive functions as piecewise polynomial approximations

## Cases

### [PyFR/PyFR](../../analyses/PyFR__PyFR.md)

- Evidence: [pyfr/backends/base/makoutil.py · polyfit](https://github.com/PyFR/PyFR/blob/6c98fd739dbd1e275484343b9a81891952abaa96/pyfr/backends/base/makoutil.py)
- Use in training: Bake 1D functions such as atmospheric density and thrust curves as Horner polynomials to replace table lookups and transcendental functions
- Pitfalls: Error blows up for inputs outside the interval, so interval guarantees are needed

```
coeffs = np.polynomial.polynomial.polyfit(x, y, n)
pfexpr = f' + {var}*('.join(str(c) for c in coeffs) + ')'*n
```

