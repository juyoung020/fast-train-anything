# Parse logs in a worker thread, return per-field Float64Array columns via transfer (zero copy) (`worker-columnar-transfer`)

- Category: `postprocessing-reduction`
- Bottleneck: `postprocessing-cost`, `serialization`
- Repositories: 1

Also known as: Parse logs in a worker thread, build the result as per-field Float64Array columns and return them by transfer (zero-copy)

## Cases

### [rubenCodeforges/ardudeck](../../analyses/rubenCodeforges__ardudeck.md)

- Evidence: [apps/desktop/src/main/log-worker.ts · toColumns / parentPort.postMessage(..., transfer)](https://github.com/rubenCodeforges/ardudeck/blob/f3f5f2d8f06dacfc1fdd9b1228f70408eaf0c3a5/apps/desktop/src/main/log-worker.ts)
- Use in training: Build training-log and trajectory post-processing into column arrays in a separate worker and hand them over zero-copy so the main loop is not blocked.
- Pitfalls: After transfer the worker-side buffer is unusable (ownership moves)

```
const timeUs = new Float64Array(count);
...
transfer.push(cols.timeUs.buffer as ArrayBuffer);
for (const col of Object.values(cols.num)) transfer.push(col.buffer as ArrayBuffer);
parentPort!.postMessage({ type: 'complete', log: serialized, healthResults, summary }, transfer);
```

