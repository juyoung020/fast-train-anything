# google-deepmind/optax

## Overview
A JAX gradient-transformation composition library. Every transformation is a pure (init, update) function so it fits inside a jit graph, and branches and hyperparameter changes are also handled with device arrays, avoiding recompilation and host synchronization.

## Speed claims
No numbers.

## Techniques
1. **Muon NS** (_muon.py): `a = x @ x.T; b = c1*a + c2*a@a; return c0*x + b@x`. Since f(X)=f(Xᵀ)ᵀ, if rows>cols it transposes so that only the Gram matrix of the shorter side is used. Only the first iteration gets AOL/Schatten preconditioning (`lax.cond(i==0, ...)`). MuonDimensionNumbers rearranges arbitrary tensor axes into a matrix. scale_by_shape provides width transfer and RMS matching.
2. **MultiSteps branchless accumulation** (branchless-emit-mask-accumulation): `emit = mini_step == k-1`, the state is `jnp.where(emit, new, old)`, the accumulation buffer is reset with `(1-emit)*ga`, and the update is `emit*ga`. One graph, so no recompilation. In exchange, the inner optimizer is computed at every mini step (wasteful for an expensive optimizer).
3. **Skipping non-finite updates** (nonfinite-update-skip): a device boolean skips the step.
4. **inject_hyperparams** (device-tensor-hyperparams): real hyperparameters become state → swapping lr during training needs no recompilation. Integers, bools and callables are static.
5. **microbatch** (scan-microbatch-accumulation): the batch is folded into (n, m) with fori_loop. The grad must be microbatched on the outside to avoid an explosion of stored residuals.
6. **multi_transform / masked**: mixed Muon+Adam groups.
7. **flatten** (flatten-params-single-vector): concatenates parameters into one vector to reduce kernel calls over many small tensors.
8. contrib: schedule_free, sophia, prodigy, dadapt, mechanic, ademamix, adopt, galore, etc.

## Use in training
- Make hot-reload lr follow the inject_hyperparams pattern (device tensors).
- Put accumulation in one graph with an emit mask.
- Ignore NaN steps on the device with skip_not_finite.

## Sources
- https://github.com/google-deepmind/optax/blob/c285edbf5f66c6a99758dda3e8a75513b6dd1cc5/optax/contrib/_muon.py
- https://github.com/google-deepmind/optax/blob/c285edbf5f66c6a99758dda3e8a75513b6dd1cc5/optax/transforms/_accumulation.py
- https://github.com/google-deepmind/optax/blob/c285edbf5f66c6a99758dda3e8a75513b6dd1cc5/optax/schedules/_inject.py
- https://github.com/google-deepmind/optax/blob/c285edbf5f66c6a99758dda3e8a75513b6dd1cc5/optax/microbatching/_microbatching.py
- https://github.com/google-deepmind/optax/blob/c285edbf5f66c6a99758dda3e8a75513b6dd1cc5/optax/transforms/_layouts.py
