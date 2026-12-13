# Cache implicit RK stage AD tapes across steps via CppAD dynamic parameters (new_dynamic); auto re-record on branch change (`parametric-ad-tape-reuse`)

- Category: `differentiation`
- Bottleneck: `recompilation`, `wallclock-eval-cost`
- Repositories: 1

Also known as: Cache the implicit-RK stage AD tape across steps with CppAD dynamic parameters (new_dynamic) and re-record automatically on branch change

## Cases

### [onurtuncer/Aetherion](../../analyses/onurtuncer__Aetherion.md)

- Evidence: [Aetherion/ODE/RKMK/Core/TapeParameters.h · TapeParameter](https://github.com/onurtuncer/Aetherion/blob/50611b6fa2c8e54343a89fd62c512cf1867628ee/Aetherion/ODE/RKMK/Core/TapeParameters.h), [Aetherion/ODE/RKMK/Core/Newton.h · forward_or_retape](https://github.com/onurtuncer/Aetherion/blob/50611b6fa2c8e54343a89fd62c512cf1867628ee/Aetherion/ODE/RKMK/Core/Newton.h), [Aetherion/ODE/RKMK/Integrators/RadauIIA_RKMK_ProductSE3.h · RadauIIA_RKMK_ProductSE3::step](https://github.com/onurtuncer/Aetherion/blob/50611b6fa2c8e54343a89fd62c512cf1867628ee/Aetherion/ODE/RKMK/Integrators/RadauIIA_RKMK_ProductSE3.h)
- Use in training: In implicit physics integrators and differentiable simulators, inject only the start state, time and control input as dynamic parameters instead of re-recording the computation graph (AD tape) every step, cutting Jacobian cost a lot.
- Pitfalls: When a stale tape executes an operation undefined in the new region (e.g., a negative sqrt), the CppAD NaN check aborts before compare_change_number can be checked, so check_for_nan must be briefly turned off at the first zeroth-order evaluation and the branch-change check done first
- Pitfalls: A cached tape is not thread-safe, so parallel rollouts need a separate integrator instance per worker

```
tape.check_for_nan(false);
std::vector<double> yd = tape.Forward(0, xd);
tape.check_for_nan(check);
if (tape.compare_change_number() > 0) {
    tape = std::forward<BuildTape>(build)(xd);
    ++retapes;
    return tape.Forward(0, xd);
}
```

