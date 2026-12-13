# sandialabs/UnsteadyKineticRotorDynamics.jl

- Commit `73faed72`, Julia, one source file. relevance: partial (one case of model reduction).
- Technique: replaces unsteady rotor dynamics with "the steady CCBlade solution + a first-order low-pass" (`quasi-steady-lowpass-rom`). The update formula is `prev .= prev .* w .+ cur .* (1-w)`, w=exp(-dt/τ), and τ is nondimensionalized by Rtip/V_wake. Because it is an in-place broadcast, there is no allocation per step (`inplace-broadcast-update`).
- Verification: ForwardDiff↔FiniteDiff Jacobian comparison (rtol 1e-2). No speed claims or benchmarks.
- Source: https://github.com/sandialabs/UnsteadyKineticRotorDynamics.jl/blob/73faed7239206b012e98d62e2f5787abe978d0b8/src/UnsteadyKineticRotorDynamics.jl, https://github.com/sandialabs/UnsteadyKineticRotorDynamics.jl/blob/73faed7239206b012e98d62e2f5787abe978d0b8/docs/src/theory.md
