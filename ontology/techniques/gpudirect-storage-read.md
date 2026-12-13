# cuFile (GPUDirect Storage) DMAs files straight to GPU memory without CPU bounce; pinned bounce buffer compat mode when unsupported (`gpudirect-storage-read`)

- Category: `preprocessing-reduction`
- Bottleneck: `dataloader-stall`, `memory-roundtrip`, `pcie-transfer`
- Repositories: 1

Also known as: DMA files directly into GPU memory with no CPU bounce via cuFile (GPUDirect Storage), with a pinned-bounce-buffer compatibility mode when unsupported

## Cases

### [rapidsai/kvikio](../../analyses/rapidsai__kvikio.md)

- Evidence: [cpp/include/kvikio/file_handle.hpp · FileHandle::pread / pwrite](https://github.com/rapidsai/kvikio/blob/54e10142fe644e846e4547e958506d963c991d54/cpp/include/kvikio/file_handle.hpp), [cpp/include/kvikio/compat_mode.hpp · CompatMode](https://github.com/rapidsai/kvikio/blob/54e10142fe644e846e4547e958506d963c991d54/cpp/include/kvikio/compat_mode.hpp), [cpp/include/kvikio/bounce_buffer.hpp · bounce buffer pool](https://github.com/rapidsai/kvikio/blob/54e10142fe644e846e4547e958506d963c991d54/cpp/include/kvikio/bounce_buffer.hpp)
- Use in training: Read large offline datasets and checkpoints straight into the GPU, removing one CPU-memory copy step
- Pitfalls: Without GDS driver and file-system support it switches automatically to compatibility mode (POSIX + bounce) and the expected performance may not be reached

