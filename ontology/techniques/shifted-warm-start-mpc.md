# 10 Hz replanning CEM MPC: shift previous distribution by 0.1 s, seed from a maneuver library, two elite mean/variance updates, C++ reduced predictor (`shifted-warm-start-mpc`)

- Category: `warm-start-continuation`
- Bottleneck: `iteration-count`, `sample-efficiency`, `tail-latency`, `wallclock-eval-cost`
- Repositories: 6

Also known as: 10 Hz replanning CEM MPC; start from the previous distribution shifted by 0.1 s, seed with a maneuver library, update elite mean/variance twice, reduced C++ predictor / Reuse the previous solution (restart_filename case file) as the optimization initial value / Shift the previous solution by one step as the next MPC solve's initial guess / Shift the previous solution one step and repeat the last value as the initial guess for the next period / Warm-start by resampling the previous nominal policy to the current time (time shift); sample 0 is the noise-free nominal / Warm-start the next MPC solve by advancing the previous solution one step

## Cases

### [JuliaControl/ModelPredictiveControl.jl](../../analyses/JuliaControl__ModelPredictiveControl.jl.md)

- Evidence: [src/controller/transcription.jl · set_warmstart!](https://github.com/JuliaControl/ModelPredictiveControl.jl/blob/6542fb7638d9ff793c30af873b38ed64c6716592/src/controller/transcription.jl)
- Use in training: When running an MPC teacher or safety filter for an RL policy every step, shift warm start cuts iterations.
- Pitfalls: multiple shooting/collocation shift each block of states, algebraic vars and collocation points separately and duplicate the last block
- Pitfalls: on failure reset_optimizer drops the warm start (comment: set_start_value.(nothing) is buggy)

```
Z̃s[1:(nΔU-nu)] .= @views mpc.Z̃[nu+1:nΔU]
Z̃s[(nΔU-nu+1):(nΔU)] .= 0
mpc.nϵ == 1 && (Z̃s[end] = mpc.Z̃[end])
JuMP.set_start_value.(Z̃var, Z̃s)
```

### [OpenMDAO/Aviary](../../analyses/OpenMDAO__Aviary.md)

- Evidence: [aviary/core/aviary_problem.py · AviaryProblem.run_aviary_problem (restart_filename)](https://github.com/OpenMDAO/Aviary/blob/6d00a271db151abe465a7f121c61ee997e4fc350/aviary/core/aviary_problem.py)
- Use in training: Start repeated optimizations with similar settings from the previous solution

### [google-deepmind/mujoco_mpc](../../analyses/google-deepmind__mujoco_mpc.md)

- Evidence: [mjpc/planners/sampling/planner.cc · UpdateNominalPolicy / Rollouts (i != 0 noise)](https://github.com/google-deepmind/mujoco_mpc/blob/ff572a21e7c2bf9fda62e1862a758da7e9a8719b/mjpc/planners/sampling/planner.cc)
- Use in training: When using MPC as teacher/explorer, time-shift the last solution as init and always include it among candidates to keep improvement monotonic.

```
// resample nominal policy to current time
this->UpdateNominalPolicy(horizon);
if (i != 0) s.AddNoiseToPolicy(time, i);
```

### [gyuLee21/2026_AI_Pilot_Challenge-1st_Solution](../../analyses/gyuLee21__2026_AI_Pilot_Challenge-1st_Solution.md)

- Evidence: [controllers/mpc/release/src/mpc/planner.py · MPCPlanner._shift_warm_start](https://github.com/gyuLee21/2026_AI_Pilot_Challenge-1st_Solution/blob/6c315a2e54b51b20bebc4f6ef5f8dd2199d063ac/controllers/mpc/release/src/mpc/planner.py), [controllers/mpc/release/native/reduced_predictor/reduced_predictor.cpp · reduced predictor](https://github.com/gyuLee21/2026_AI_Pilot_Challenge-1st_Solution/blob/6c315a2e54b51b20bebc4f6ef5f8dd2199d063ac/controllers/mpc/release/native/reduced_predictor/reduced_predictor.cpp)
- Use in training: Sampling MPC used alongside the policy fits real time (16.67 ms) via shifted-distribution warm start and a native reduced model.
- Pitfalls: opponent extrapolation decays exponentially; far-future predictions are not trusted

### [meco-group/CCTA-impact-2026](../../analyses/meco-group__CCTA-impact-2026.md)

- Evidence: [alvik_mpc_tutorial/mpc.py · MPCSolver.solve](https://github.com/meco-group/CCTA-impact-2026/blob/415bf1aa33a5ad2141e480be68cc8b949379a965/alvik_mpc_tutorial/mpc.py)
- Use in training: When running an MPC-based opponent/teacher every rollout step in a training environment, cut iterations with a shifted warm start and reset immediately on a failure flag.
- Pitfalls: Warm-starting from a failed iterate lets one failure ruin every later period -> reset to the cold-start guess on failure

```
if ok:
    self._guess = (np.r_[vs[1:N], vs[N - 1]].reshape(1, N), ...
                   np.r_[xs[1:], xs[-1]].reshape(1, N + 1), ...)
else:
    # never seed the next solve from a failed iterate
    self._reset_guess(pose, goal, v_max)
```

### [meco-group/fatrop](../../analyses/meco-group__fatrop.md)

- Evidence: [examples/ocp/quadrotor_mpc_example.cpp · set_warm_xk / set_warm_uk / enable_warm_start](https://github.com/meco-group/fatrop/blob/cdc9ee048d08fb7a3a9eb993b0dad1e595df7373/examples/ocp/quadrotor_mpc_example.cpp)
- Effect: claim: with warm starting solves take a handful of iterations; source: examples/ocp/quadrotor_mpc_example.cpp; conditions: Comment in the quadrotor Lie-model MPC example, no figures
- Use in training: For per-step optimization during rollout (MPC teacher, safety filter), use the previous solution time-shifted as the initial value
- Pitfalls: Create the OCP object once and reuse it every control step (avoids reconstruction cost)

```
ocp->set_warm_xk(k, xsol.data() + info.offsets_primal_x[k + 1]);
ocp->set_warm_xk(K - 1, xsol.data() + info.offsets_primal_x[K - 1]);
ocp->enable_warm_start(true);
```

