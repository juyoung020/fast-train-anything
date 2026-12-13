# Check the condition with a plain load before atomic RMW to avoid cache-line ping-pong and counter overflow (`read-before-atomic`)

- Category: `thread-sync-reduction`
- Bottleneck: `cache-miss`, `lock-contention`
- Repositories: 1

## Cases

### [jrouwe/JoltPhysics](../../analyses/jrouwe__JoltPhysics.md)

- Evidence: [Jolt/Physics/LargeIslandSplitter.cpp · FetchNextBatch (doing a read to avoid hammering an atomic with an atomic subtract)](https://github.com/jrouwe/JoltPhysics/blob/6c9f691d604c3395d2da896122f03f0b195684dd/Jolt/Physics/LargeIslandSplitter.cpp)
- Use in training: When many threads poll the same counter, put a read-only check first

