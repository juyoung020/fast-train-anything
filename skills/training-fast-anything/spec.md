# spec.yaml — what the reference computes

Written once by `tfa baseline` (the shim records the reference during the start measurement) to `.tfa/baseline/spec.yaml`.
Type: `harness/src/spec_types.rs`. Full example: `harness/tests/fixtures/cartpole_ppo/spec.yaml`. Read-only for every role but the planner,
who owns the computation description: it adds items (what is computed: equations, constants, order of operations)
and, when the reference computes from data files (model tables, aircraft/robot descriptions), transcribes what is
computed into `.tfa/baseline/spec.d/` so workers never need the reference. Recorded truth stays locked.

| key | content |
|---|---|
| `entry`, `seeds`, `k` | reference command as run, recorded seeds, recorded training steps |
| `step_unit`, `env_per_step` | what one measured step is (`iteration`) and how many env steps it holds |
| `dims`, `problem_size` | named sizes; `problem_size` is the size verification runs at (the contract's dims must equal it) |
| `state` | tensors that persist across steps, with `role` (sim_state, params, opt_state, …) |
| `step_fns` | each hooked function: `where`, `clock` (env_step, minibatch, iteration, once), calls, input/output tensors |
| `rng_sites` | each random draw: `<calling fn>.<method>`, kind, dtype, args; recorded draws are injected under verification |
| `hyperparameters`, `network` | every hyperparameter; network graph and parameter packing |
| `invariants` | quantities L3 compares as distributions (episode return/length, `inv/<name>`) |
| `fp32_ok`, `algo_guess` | whether fp64 state stays within fp32 tolerance over the horizon; algorithm guess |

Truth tensor names: `<fn>/in/<arg>@<call>`, `<fn>/out/<pos>@<call>` (`interfaces.md` §3).
