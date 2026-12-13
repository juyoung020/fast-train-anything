# EdanToledo/Stoix — Anakin and Sebulba architecture JAX RL

## Overview
- Anakin: env is also JAX → entire training under pmap+scan.
- Sebulba: CPU env. Actor threads (inference on actor devices, CPU env steps) ↔ learner thread (pmap on training devices). Trajectories go through a queue of size 1.

## Speed claims
None.

## Techniques
1. **actor-learner-device-split**: [ff_ppo.py](https://github.com/EdanToledo/Stoix/blob/8fff19c94a478c1e1ff75fbf10396d488aa25d70/stoix/systems/ppo/sebulba/ff_ppo.py) actor/learner threads, separate device ids.
2. **bounded-queue-backpressure**: [sebulba_utils.py](https://github.com/EdanToledo/Stoix/blob/8fff19c94a478c1e1ff75fbf10396d488aa25d70/stoix/utils/sebulba_utils.py) per-actor `queue.Queue(maxsize=1)`: no shared-queue lock contention, policy lag limited to 1.
3. **shard-to-learner-in-actor**: the actor finishes `jnp.split` + `device_put_sharded`, so GPU preprocessing on the learner is 0.
4. **layered-profiling**: interval timers for inference/D2H/env/storage/prepare/queue. Caution: `np.asarray` waits for the asynchronous result, so inference time may be booked under D2H (estimated).

## Sources
- https://github.com/EdanToledo/Stoix/blob/8fff19c94a478c1e1ff75fbf10396d488aa25d70/stoix/systems/ppo/sebulba/ff_ppo.py
- https://github.com/EdanToledo/Stoix/blob/8fff19c94a478c1e1ff75fbf10396d488aa25d70/stoix/utils/sebulba_utils.py
