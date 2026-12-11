# Verification — the only gate

`tfa verify` stages inputs in `verify_in/`, runs `native/run --fta-verify` (the binary never sees truth), compares
`verify_out/` in a separate process and is the sole writer of `native/status.json`.

| layer | what | pass |
|---|---|---|
| L1 | one contract case = a few kernels on recorded inputs, at the spec's problem size | every element `|native − ref_hi| ≤ 2·|ref_lowp − ref_hi| + 4 ULP`; exact match where the reference is exact (ints, indices) |
| L2 | whole training steps from recorded state, recorded RNG injected | exact comparison up to the divergence horizon (`horizon.json`), distributions after it |
| L3 | statistics of a run (episode return/length, spec invariants) | same distribution as the reference |
| L4 | training outcome (`tfa train-eq`, background) | non-inferior at the same sample count; also compared at the same wall time |

Built into every L1 case:
- Outputs are prefilled with sentinels (NaN / 0xA5): an output never written fails ("sentinel left").
- `~env<e>` cases perturb one env; only that env's outputs may change (batch independence).
- `~h<s>` cases come from held-out seeds the workers never see; passing visible cases only means the result does not depend on the inputs.
- The tolerance comes from the reference's own low-precision error, so legitimate fusion and reordering pass.

Failure output names buffer, step, env, first bad index, error and limit, the owning file, a reproduce command and a hint.
`tfa verify --module <m> --fast` checks one module (other modules replay recorded tensors). `tfa bisect` narrows an integration failure to flags (`FTA_OFF`) or modules (oracle mixing).
