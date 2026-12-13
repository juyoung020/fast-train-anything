# DLR-SC/VESA2 (relevance: none)
A web app that collects scientific data repository metadata via OAI-PMH and similar, loads it into an ArangoDB graph, and offers visual search.
The only things that qualify as techniques are the page-token batch collection in `BACKEND/src/ingestion/SyncOrchestrator.ts` (batchSize 100, 1 s wait between batches) and the in-batch deduplication followed by bulk saving in `GraphWriter.writeBatch`.
Tests: jest + bruno.
Source: https://github.com/DLR-SC/VESA2/blob/976d12f80317cf1ef68a32cbaa8d681f99ca5536/BACKEND/src/ingestion/SyncOrchestrator.ts
