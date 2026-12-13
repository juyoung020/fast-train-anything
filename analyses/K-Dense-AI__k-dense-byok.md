# K-Dense-AI/k-dense-byok (relevance: none)
A local AI research assistant desktop app (TypeScript, commit `6a55f5c`). No training or simulation hot loops.
What is worth taking: in `docs/performance.md`, the preview job queue (2 concurrent), sharing of identical requests, and an LRU versioned by input metadata (64 entries/16MiB/5 min); this could inform the design of a result cache for an evaluation server (estimated).
The CompBioBench accuracy table is not speed data, so it is not recorded.
Source: https://github.com/K-Dense-AI/k-dense-byok/blob/6a55f5ce6f4bd9ac7ff75d01ec20d7f27073a9f0/docs/performance.md
