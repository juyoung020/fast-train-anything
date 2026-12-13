# One owning thread per datum; other threads read only immutable snapshots and send commands via queues (`single-writer-snapshot-threads`)

- Category: `cpu-parallel`
- Bottleneck: `host-sync`
- Repositories: 1

Also known as: One owner thread per data item, other threads read only immutable snapshots and send commands through queues

## Cases

### [Xarin94/Corv-GCS](../../analyses/Xarin94__Corv-GCS.md)

- Evidence: [docs/IMPLEMENTATION.md · Lo stato si legge, non si interroga / I comandi vanno in coda](https://github.com/Xarin94/Corv-GCS/blob/4532a304e8480df1e09f2ce5622dcad52f285a61/docs/IMPLEMENTATION.md)
- Use in training: In asynchronous collection (actor, runner, learner), remove contention with an owner thread + snapshot publishing instead of locking shared state

