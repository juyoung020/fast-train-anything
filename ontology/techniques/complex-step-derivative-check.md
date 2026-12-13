# Machine-precision derivative checks with a complex-step build (TacsScalar=complex) (`complex-step-derivative-check`)

- Category: `verification`
- Bottleneck: `correctness-risk`
- Repositories: 2

Also known as: Complexify the whole object and verify the entire tool chain with complex step / Verify derivatives to machine precision with a complex-step build (TacsScalar=complex)

## Cases

### [mdolab/pygeo](../../analyses/mdolab__pygeo.md)

- Evidence: [pygeo/parameterization/DVGeo.py · DVGeo.__init__(isComplex), _complexifyCoef](https://github.com/mdolab/pygeo/blob/c3dc89f78add0aa040e6647512a164c0c91076c3/pygeo/parameterization/DVGeo.py)
- Use in training: Compare the entire differentiable pipeline against complex step in one pass
- Pitfalls: Debugging only - in production runs complex arithmetic costs 2-4x (inferred)

### [smdogroup/tacs](../../analyses/smdogroup__tacs.md)

- Evidence: [src/TacsComplexStep.h · TacsRealPart, atan(complex)](https://github.com/smdogroup/tacs/blob/3bd1f4dfc415aec3e58a2dec3d48219cb393635c/src/TacsComplexStep.h)
- Use in training: Check hand-written sim derivatives and adjoints against complex step to verify without FD noise
- Pitfalls: Complex-analytic extensions such as abs and atan are needed differently from the standard library (redefined)

```
// There are issues with noise in the complex version of std::arctan
inline std::complex<double> atan(const std::complex<double> &c) { ... }
```

