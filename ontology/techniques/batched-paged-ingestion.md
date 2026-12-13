# Batch ingestion per page token + in-batch dedup, then bulk write (`batched-paged-ingestion`)

- Category: `data-pipeline`
- Bottleneck: `serialization`
- Repositories: 1

Also known as: Batch harvesting per page token + in-batch dedup followed by bulk writes

## Cases

### [DLR-SC/VESA2](../../analyses/DLR-SC__VESA2.md)

- Evidence: [BACKEND/src/ingestion/SyncOrchestrator.ts · batchSize = 100, interBatchSleepMs = 1000, fetchPage](https://github.com/DLR-SC/VESA2/blob/976d12f80317cf1ef68a32cbaa8d681f99ca5536/BACKEND/src/ingestion/SyncOrchestrator.ts), [BACKEND/src/ingestion/services/GraphWriter.ts · writeBatch](https://github.com/DLR-SC/VESA2/blob/976d12f80317cf1ef68a32cbaa8d681f99ca5536/BACKEND/src/ingestion/services/GraphWriter.ts)
- Use in training: When loading large logs/trajectories into a DB, use batch writes instead of per-record writes, with resumable page tokens.
- Pitfalls: ArangoDB rejects the same key twice in one save call -> in-batch dedupe required (comment)

