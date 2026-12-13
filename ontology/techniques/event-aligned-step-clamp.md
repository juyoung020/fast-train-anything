# Align step end with the next event time (`event-aligned-step-clamp`)

- Category: `divergence`
- Bottleneck: `correctness-risk`, `iteration-count`
- Repositories: 1

Also known as: Align the step end to the next event time

## Cases

### [openrocket/openrocket](../../analyses/openrocket__openrocket.md)

- Evidence: [core/src/main/java/info/openrocket/core/simulation/BasicEventSimulationEngine.java · simulateLoop (maxStepTime = nextEvent.getTime() - t)](https://github.com/openrocket/openrocket/blob/e91a3a29f004c9a56726038ccfac1aec56df2885/core/src/main/java/info/openrocket/core/simulation/BasicEventSimulationEngine.java), [core/src/main/java/info/openrocket/core/simulation/AbstractRKSimulationStepper.java · computeTimeStep (minTimeStep = timeStep/20 snap)](https://github.com/openrocket/openrocket/blob/e91a3a29f004c9a56726038ccfac1aec56df2885/core/src/main/java/info/openrocket/core/simulation/AbstractRKSimulationStepper.java)
- Use in training: In environments with discrete events such as stage separation and parachute deployment, aligning step boundaries with an event queue reduces event-time error without root-finding iterations.
- Pitfalls: Snaps to the event time if closer than dt/20, and a too-small dt may be grown backwards and slightly overshoot the event (stated in a code comment)

