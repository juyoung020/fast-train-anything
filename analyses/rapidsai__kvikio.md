# rapidsai/kvikio analysis

Commit 54e10142fe644e846e4547e958506d963c991d54 · relevance partial

## Techniques
- **GDS direct read (gpudirect-storage-read)**: cuFile, with a pinned bounce buffer (16MiB) if unsupported.
- **Parallel chunked pread (parallel-chunked-pread)**: 4MiB tasks, thread pool bypassed below 1MiB.
- **Opportunistic Direct I/O (opportunistic-direct-io)**: O_DIRECT only for the aligned middle, with a bounce for unaligned buffers.
- NVTX colors mark the work bundles of each call.

## Sources
- https://github.com/rapidsai/kvikio/blob/54e10142fe644e846e4547e958506d963c991d54/cpp/include/kvikio/defaults.hpp
- https://github.com/rapidsai/kvikio/blob/54e10142fe644e846e4547e958506d963c991d54/cpp/include/kvikio/detail/parallel_operation.hpp
- https://github.com/rapidsai/kvikio/blob/54e10142fe644e846e4547e958506d963c991d54/cpp/include/kvikio/detail/posix_io.hpp
