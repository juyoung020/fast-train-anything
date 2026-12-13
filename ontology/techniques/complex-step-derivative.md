# Compute constitutive tensors (material tangent) via complex-step (`complex-step-derivative`)

- Category: `differentiation`
- Bottleneck: `developer-time`, `numerical-drift`
- Repositories: 3

Also known as: Complex-step differentiation / Complex-step partials only for scalar inputs, analytic for the rest / Compute the constitutive tensor (material tangent) with complex-step

## Cases

### [ONSAS/ONSAS](../../analyses/ONSAS__ONSAS.md)

- Evidence: [src/math/complexStepConsMat.m · complexStepConsMat](https://github.com/ONSAS/ONSAS/blob/20ff7941dba283810d8b9dd035e18c07a2a81d23/src/math/complexStepConsMat.m)
- Use in training: Get the tangent of a material model that is tedious to differentiate by hand at machine precision, keeping Newton convergence quadratic.
- Pitfalls: The stress function must be analytic for complex inputs (non-analytic functions like abs and max are forbidden)

```
compStep = 1e-10;
EgreenComp = Egreen + compStep * direction * j;
Scomp = feval(stressFun, consParams, EgreenComp, 0);
dsde = mat2voigt(imag(Scomp) / compStep, 1);
```

### [mdolab/OpenAeroStruct](../../analyses/mdolab__OpenAeroStruct.md)

- Evidence: [openaerostruct/aerodynamics/eval_mtx.py · declare_partials(vel_mtx_name, "alpha", method="cs")](https://github.com/mdolab/OpenAeroStruct/blob/011f43c8b79af91c1bbb50e27b0a242b8f5f1b98/openaerostruct/aerodynamics/eval_mtx.py)
- Use in training: For terms with a 1-dimensional input, do not hand-write the analytic derivative - get the exact derivative with a single complex step.

### [turbo-sim/turboflow](../../analyses/turbo-sim__turboflow.md)

- Evidence: [turboflow/pysolver_view/numerical_differentiation.py · complex_step_derivative](https://github.com/turbo-sim/turboflow/blob/cd4b28be47ede0922389490ee755e9b26c9fb964/turboflow/pysolver_view/numerical_differentiation.py)
- Use in training: A way to get truncation-error-free gradients in legacy models without automatic differentiation. For system-identification gradient verification
- Pitfalls: Cannot be used if the function contains real-only calls such as abs, comparisons or CoolProp
- Pitfalls: Forward-difference default step sqrt(eps) and central-difference eps^(1/3) are distinguished

```
abs_step = np.finfo(float).eps
x_step = x.astype(np.complex128)
x_step[i] += abs_step[i] * 1j
df[:, i] = np.imag(np.atleast_1d(function_handle(x_step))) / abs_step[i]
```

