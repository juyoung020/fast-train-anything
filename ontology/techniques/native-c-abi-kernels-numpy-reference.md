# NumPy implementation as definition, C kernels as accelerator: versioned C ABI, ctypes loading, fall back to reference without a compiler (`native-c-abi-kernels-numpy-reference`)

- Category: `codegen`
- Bottleneck: `python-overhead`
- Repositories: 1

Also known as: NumPy implementation as the definition, C kernels as the accelerator - versioned C ABI, ctypes loading, fall back to the reference if no compiler

## Cases

### [PINNeAPPle-Labs/PINNeAPPle](../../analyses/PINNeAPPle-Labs__PINNeAPPle.md)

- Evidence: [pinneapple_core/native/csrc/kernels.c · jacobi_2d](https://github.com/PINNeAPPle-Labs/PINNeAPPle/blob/78ab9dd54942c4f0fb6f090b25f0947aaf487681/pinneapple_core/native/csrc/kernels.c), [changelog.d/native-backends.added.md · pp_abi_version](https://github.com/PINNeAPPle-Labs/PINNeAPPle/blob/78ab9dd54942c4f0fb6f090b25f0947aaf487681/changelog.d/native-backends.added.md)
- Effect: claim: 5.6-15.7x vs NumPy (median) on iterative kernels; source: benchmarks/_out/native_backend.md; conditions: Apple arm64, 129/513 grids
- Use in training: Move Python-environment hot loops to C ABI kernels while keeping the NumPy version as the ground truth and fallback path.
- Pitfalls: -fno-fast-math keeps agreement with the reference at machine-epsilon level (bit-identical for the Laplacian)
- Pitfalls: Damped Jacobi omega>1 diverged to inf on the first run -> the range is placed in the contract

```
Build: cc -O3 -fPIC -shared -std=c11 -fno-fast-math
AbiVersionMismatch refuses a library built for another version
PINNEAPPLE_NATIVE=0 opts out ... a machine without one gets the NumPy reference with the reason
```

