# Dense Jacobian in one tape pass via CppAD multi-direction single sweep Forward(1, n, I) instead of n repeats (`single-sweep-vector-forward-jacobian`)

- Category: `differentiation`
- Bottleneck: `memory-bandwidth`, `wallclock-eval-cost`
- Repositories: 1

Also known as: Compute the dense Jacobian with one tape traversal using CppAD multi-direction single-sweep Forward(1, n, I) instead of n repetitions

## Cases

### [onurtuncer/Aetherion](../../analyses/onurtuncer__Aetherion.md)

- Evidence: [Aetherion/ODE/RKMK/Core/Newton.h · tape_jacobian](https://github.com/onurtuncer/Aetherion/blob/50611b6fa2c8e54343a89fd62c512cf1867628ee/Aetherion/ODE/RKMK/Core/Newton.h), [Aetherion/ODE/RKMK/Core/NewtonOptions.h · NewtonOptions](https://github.com/onurtuncer/Aetherion/blob/50611b6fa2c8e54343a89fd62c512cf1867628ee/Aetherion/ODE/RKMK/Core/NewtonOptions.h)
- Use in training: For AD Jacobians of small and medium states (e.g., 3-stage Radau IIA 39x39), cut tape memory traffic by n-fold to speed up implicit steps and linearization.
- Pitfalls: If the input dimension n exceeds the non-constant output dimension, reverse mode is better, so it must conditionally fall back to the default driver

```
std::vector<double> directions(n * n, 0.0);
for (std::size_t j = 0; j < n; ++j) directions[n * j + j] = 1.0;
return tape.Forward(1, n, directions); // [n * i + j] = dy_i / dx_j
```

