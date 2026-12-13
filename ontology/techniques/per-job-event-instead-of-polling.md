# Replace N waiting threads polling under the queue lock with per-job threading.Event.wait(), removing lock acquisition (`per-job-event-instead-of-polling`)

- Category: `thread-sync-reduction`
- Bottleneck: `lock-contention`, `thread-oversubscription`
- Repositories: 1

Also known as: Replace N waiting threads grabbing the queue lock to poll completion with per-job threading.Event.wait(), eliminating lock acquisition

## Cases

### [idaholab/raven](../../analyses/idaholab__raven.md)

- Evidence: [ravenframework/JobHandler.py · JobHandler.__jobEvents](https://github.com/idaholab/raven/blob/804e722fac09b51c475a70884aad38560f40675f/ravenframework/JobHandler.py)
- Effect: claim: Eliminates permanent hang at N≈100 threads; source: ravenframework/JobHandler.py; conditions: EnsembleModel parallelStrategy 2
- Use in training: Dozens of eval workers polling a shared queue lock starve the scheduler thread — switch completion signals to Event/condition to remove locks from the wait path.
- Pitfalls: Event is not picklable — excluded in __getstate__
- Pitfalls: Events must be cleaned up in getFinished·terminateAll

```
#   each call isThisJobFinished() in a busy-wait loop.  Every call
#   acquires __queueLock, and when N is large (e.g. 100) the resulting
#   lock contention can starve the single polling thread in startLoop(),
#   preventing it from running cleanJobQueue().  Jobs then never
#   transition from __running to __finished, causing a permanent hang.
#   Each job gets a threading.Event created in reAddJob().  Waiting
#   threads call event.wait() instead of polling isThisJobFinished(),
```

