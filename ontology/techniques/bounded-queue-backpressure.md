# Bound the wait queue with maxQueueSize but keep slightly more than batchSize so workers never starve (`bounded-queue-backpressure`)

- Category: `thread-sync-reduction`
- Bottleneck: `load-imbalance`, `lock-contention`, `memory-capacity`, `sample-efficiency`
- Repositories: 2

Also known as: Bound the pending queue with maxQueueSize but keep slightly more than batchSize so workers never starve / Per-actor maxsize=1 queues (trajectories, params) minimize producer-consumer sync and cap the lag

## Cases

### [EdanToledo/Stoix](../../analyses/EdanToledo__Stoix.md)

- Evidence: [stoix/utils/sebulba_utils.py · OnPolicyPipeline.__init__ (queue.Queue(maxsize=queue_maxsize)), ParameterServer._create_param_queues](https://github.com/EdanToledo/Stoix/blob/8fff19c94a478c1e1ff75fbf10396d488aa25d70/stoix/utils/sebulba_utils.py)
- Use in training: In async collection keep queues shallow (size 1-2) to avoid stale data and memory blowup
- Pitfalls: separate queue per actor avoids lock contention on one shared queue; queue size 1 limits policy lag to 1

```
for _ in range(total_num_actors):
    self.rollout_queues.append(queue.Queue(maxsize=queue_maxsize))
```

### [idaholab/raven](../../analyses/idaholab__raven.md)

- Evidence: [ravenframework/JobHandler.py · JobHandler.maxQueueSize](https://github.com/idaholab/raven/blob/804e722fac09b51c475a70884aad38560f40675f/ravenframework/JobHandler.py)
- Use in training: Bound async eval queues but size them slightly above worker count to prevent idling.

