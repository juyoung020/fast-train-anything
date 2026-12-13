# Serialize target data to a memento and clone the task, run the copy on QThreadPool, merge only the initial/result memento diff back (`snapshot-run-diff-merge`)

- Category: `thread-sync-reduction`
- Bottleneck: `lock-contention`
- Repositories: 1

Also known as: On task run, serialize target data to a memento and clone the task → run on the copy in QThreadPool → apply only the initial/result memento diff to the original model (no model lock during run), per-project run guard

## Cases

### [dlr-gtlab/gtlab-core](../../analyses/dlr-gtlab__gtlab-core.md)

- Evidence: [src/core/process_management/gt_taskrunner.cpp · GtTaskRunner::run (toMemento, cloneTask, QThreadPool::globalInstance()->start) / dataDiffFor](https://github.com/dlr-gtlab/gtlab-core/blob/eee986b379c1f4f3e2b88de6ef73306e527d566c/src/core/process_management/gt_taskrunner.cpp), [src/core/gt_coreprocessexecutor.cpp · GtCoreProcessExecutor::handleTaskFinishedHelper (applyDiff) / GtProjectExecutionGuard::tryAcquire](https://github.com/dlr-gtlab/gtlab-core/blob/eee986b379c1f4f3e2b88de6ef73306e527d566c/src/core/gt_coreprocessexecutor.cpp)
- Use in training: Estimate: a GUI/viewer reading training state could take a snapshot copy instead of a lock and apply only the result diff.
- Pitfalls: Copy serialization and diff cost scale with data size (estimate: dominates preprocessing for large models)
- Pitfalls: Concurrent runs of the same project are rejected as Busy

