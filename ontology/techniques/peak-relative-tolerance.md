# Floats rel 1e-9, absolute tolerance scaled by the max magnitude of the same list or array (1e-9*scale) (`peak-relative-tolerance`)

- Category: `verification`
- Bottleneck: `correctness-risk`, `numerical-drift`
- Repositories: 2

Also known as: Tolerate relative error against the expected-signal peak instead of element-wise comparison / float rel 1e-9, absolute tolerance scaled by max magnitude of the same list/array (1e-9*scale), -0.0≠0.0, 3≠3.0, matching NaN positions, matching dtype/shape

## Cases

### [EL4CTEO/fast-anything](../../analyses/EL4CTEO__fast-anything.md)

- Evidence: [src/python/runner.py · same / largest / same_floats](https://github.com/EL4CTEO/fast-anything/blob/27cb75353acedd90265336cb78297d2052f60275/src/python/runner.py)
- Use in training: Compare mixed-magnitude arrays like observation vectors by error relative to the array max to avoid relative-error blowup near zero
- Pitfalls: 2D arrays use one scale for the whole array, looser than nested lists (code comment)
- Pitfalls: tolerance fixed at 1e-9, not user-configurable

### [radarsimx/radarsimpy](../../analyses/radarsimx__radarsimpy.md)

- Evidence: [CHANGELOG.md · Tests now allow an error relative to the peak of the expected signal (1e-6 ... 3e-5 for the mesh tests)](https://github.com/radarsimx/radarsimpy/blob/ed8310e6a2c0d6d77675cc278e8413c08448d807/CHANGELOG.md)
- Use in training: Design regression-test tolerances that do not break after FP32 conversion or operation-order changes

