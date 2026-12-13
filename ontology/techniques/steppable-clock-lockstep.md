# Separate the real-time clock from an external step clock (ContinueForNBaseSteps, ContinueUntilSimTime) so the trainer owns time (`steppable-clock-lockstep`)

- Category: `training-loop`
- Bottleneck: `host-sync`, `wallclock-eval-cost`
- Repositories: 1

Also known as: Separate real-time clock from external step clock (ContinueForNBaseSteps·ContinueUntilSimTime) so the trainer owns time

## Cases

### [iamaisim/ProjectAirSim](../../analyses/iamaisim__ProjectAirSim.md)

- Evidence: [core_sim/src/clock.cpp · SteppableClock::ContinueForNBaseSteps, SetExternallySteppedOnly, RealTimeClock](https://github.com/iamaisim/ProjectAirSim/blob/ae986603f3df84e3fba387fbd5c96c5a0a839163/core_sim/src/clock.cpp), [client/python/example_user_scripts/clock_manual_step.py · (manual step example)](https://github.com/iamaisim/ProjectAirSim/blob/ae986603f3df84e3fba387fbd5c96c5a0a839163/client/python/example_user_scripts/clock_manual_step.py)
- Use in training: RL training uses the steppable clock for deterministic lockstep; real time only for demos
- Pitfalls: If render engine frames are coupled to physics steps, rendering caps speed even when running faster than real time

