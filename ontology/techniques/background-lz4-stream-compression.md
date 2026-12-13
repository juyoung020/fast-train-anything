# Collector thread LZ4-stream-compresses fixed frames and sends them (decoupled from calling thread) (`background-lz4-stream-compression`)

- Category: `postprocessing-reduction`
- Bottleneck: `network-bandwidth`, `postprocessing-cost`, `serialization`
- Repositories: 1

Also known as: The collector thread compresses to an LZ4 stream in fixed frame units and sends (separate from the calling thread)

## Cases

### [wolfpld/tracy](../../analyses/wolfpld__tracy.md)

- Evidence: [public/client/TracyProfiler.cpp · Profiler::CommitData (LZ4_compress_fast_continue, TargetFrameSize)](https://github.com/wolfpld/tracy/blob/74af82a55a5a51318b57f5bc7cf32716311029c7/public/client/TracyProfiler.cpp)
- Use in training: Compress training logs and rollout streams with LZ4 in a separate thread to reduce PCIe, network and disk load
- Pitfalls: Reuses previous frames as a dictionary with a 3x-size ring buffer

```
if( m_bufferOffset > TargetFrameSize * 2 ) m_bufferOffset = 0;
const lz4sz_t lz4sz = LZ4_compress_fast_continue( (LZ4_stream_t*)m_stream, data, m_lz4Buf + sizeof( lz4sz_t ), (int)len, LZ4Size, 1 );
```

