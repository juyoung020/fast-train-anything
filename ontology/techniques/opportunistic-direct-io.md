# Read only the page-aligned middle of a file range with O_DIRECT, unaligned ends via buffered I/O, through an aligned bounce buffer if the buffer is unaligned (`opportunistic-direct-io`)

- Category: `data-pipeline`
- Bottleneck: `cache-miss`, `memory-roundtrip`
- Repositories: 1

Also known as: Of a file span, read only the page-aligned middle with O_DIRECT and the unaligned head and tail with buffered I/O, going through an aligned bounce buffer if the buffer is unaligned

## Cases

### [rapidsai/kvikio](../../analyses/rapidsai__kvikio.md)

- Evidence: [cpp/include/kvikio/detail/posix_io.hpp · posix_host_io (Direct pread with bounce)](https://github.com/rapidsai/kvikio/blob/54e10142fe644e846e4547e958506d963c991d54/cpp/include/kvikio/detail/posix_io.hpp)
- Use in training: For large data read only once, use Direct I/O so as not to pollute the page cache

```
// Buffer not page-aligned: use bounce buffer for Direct I/O
auto bounce_buffer = BounceBufferPoolType::instance().get();
auto* aligned_buf  = bounce_buffer.get();
```

