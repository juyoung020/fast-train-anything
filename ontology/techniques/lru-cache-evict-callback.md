# Fixed-capacity LRU cache with eviction callback that frees GPU resources (`lru-cache-evict-callback`)

- Category: `memory-layout`
- Bottleneck: `memory-capacity`
- Repositories: 1

Also known as: Fixed-capacity LRU cache that releases GPU resources via a callback on eviction

## Cases

### [Xarin94/Corv-GCS](../../analyses/Xarin94__Corv-GCS.md)

- Evidence: [libs/core/LruCache.h · LruCache (capacity 1500 satellite textures)](https://github.com/Xarin94/Corv-GCS/blob/4532a304e8480df1e09f2ce5622dcad52f285a61/libs/core/LruCache.h)
- Use in training: When uploading terrain, texture and dataset pieces to the GPU, keep the VRAM cap with a fixed-capacity cache and eviction callbacks

