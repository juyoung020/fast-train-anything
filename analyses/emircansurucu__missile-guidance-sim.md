# emircansurucu/missile-guidance-sim analysis

## Overview
An educational simulation repository that implements 3D relative motion, sensors and filters (alpha-beta / 3-state Kalman), first-order lag dynamics and Monte Carlo evaluation in 12 MATLAB functions. It has no serious numerical or parallel acceleration techniques, but shows a basic multirate, two-level step design and a typical bottleneck example of a serial Monte Carlo hot loop. relevance: partial.

## Speed claims
None (the README only has a note that the Monte Carlo run takes 30~60 seconds).

## Techniques
- **Two-level time-step switching (`two-tier-event-dt`)**: in `sim_engine.m`, only when the relative distance is below a threshold, `dt=0.01s` refines to `dt_fine=0.0002s` by a factor of 50, reducing the total number of integration steps. However, in GPU batch training, per-entity step branching creates warp divergence.
- **Multirate filter update (`multirate-sensor-update`)**: `sim_engine.m` separates the physics step (`dt`) and the filter update period (`filter_Ts=0.01s`) with `sample_counter`, keeping the filter operation frequency constant even in the fine integration interval.
- **Preallocated interval logging (`preallocated-decimated-logging`)**: `sim_engine.m` preallocates the log array with `zeros(1, n_log)` and records only at `log_interval` intervals, trimming the unused tail after the loop ends.

## Verification and measurement method
No automated tests or benchmark scripts. Only basic numerical stability is reinforced with covariance symmetrization (`0.5*(P+P')`) in `kalman_guidance_filter.m`.

## Anti-patterns
- **Serial Monte Carlo + unnecessary logging (`monte_carlo_run.m`)**: runs serially with `for i = 1:N_runs` and discards the time series with `[miss, ~] = sim_engine(cfg)`, yet still performs log-buffer allocation, recording and trimming every run. For training/evaluation rollouts, the `record=false` path and batch vectorization are essential.
- **Redundant hot-loop computation and string branching (`sim_engine.m`)**: `engagement_geometry` is called twice per step, for the dt switch decision and for the main computation, and `strcmpi(cfg.filter_type, 'kalman')` is compared repeatedly inside the loop. It should be fixed outside the loop with an integer enum or a function handle.

## Sources
- https://github.com/emircansurucu/missile-guidance-sim/blob/ed26e8b8c29d588211186762e0877dbffdb5ee61/sim_engine.m
- https://github.com/emircansurucu/missile-guidance-sim/blob/ed26e8b8c29d588211186762e0877dbffdb5ee61/monte_carlo_run.m
- https://github.com/emircansurucu/missile-guidance-sim/blob/ed26e8b8c29d588211186762e0877dbffdb5ee61/kalman_guidance_filter.m
- https://github.com/emircansurucu/missile-guidance-sim/blob/ed26e8b8c29d588211186762e0877dbffdb5ee61/missile_update.m
