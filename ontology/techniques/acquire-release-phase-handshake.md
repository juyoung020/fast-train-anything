# Lock-free transaction protocol passing one atomic phase value (posted/complete) with acquire/release (`acquire-release-phase-handshake`)

- Category: `thread-sync-reduction`
- Bottleneck: `latency-bound`, `lock-contention`
- Repositories: 1

Also known as: A transaction protocol exchanging a single atomic phase value (posted/complete) with acquire/release, without locks

## Cases

### [onurtuncer/Hemerion](../../analyses/onurtuncer__Hemerion.md)

- Evidence: [sim/i2c_shm/src/i2c_shm_link.cpp · bus.phase.store(phase_value(BusPhase::kTransactionComplete), std::memory_order_release)](https://github.com/onurtuncer/Hemerion/blob/685657d1e344ad1faaec7d096f73c2005fb40961/sim/i2c_shm/src/i2c_shm_link.cpp), [sim/i2c_shm/include/hemerion/sim/i2c_shm/i2c_shm_protocol.h · BusPhase](https://github.com/onurtuncer/Hemerion/blob/685657d1e344ad1faaec7d096f73c2005fb40961/sim/i2c_shm/include/hemerion/sim/i2c_shm/i2c_shm_protocol.h)
- Use in training: Do step exchange between environment and policy processes with one phase flag instead of a mutex.
- Pitfalls: Assumes a single producer and single consumer. Shutdown is signaled separately via the kShutdownRequested phase.

