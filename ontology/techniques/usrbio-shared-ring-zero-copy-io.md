# FUSE path handles only metadata ops; data goes through user-daemon shared-memory Iov (`usrbio-shared-ring-zero-copy-io`)

- Category: `data-pipeline`
- Bottleneck: `dataloader-stall`, `lock-contention`, `memory-roundtrip`
- Repositories: 1

Also known as: FUSE path handles metadata ops only; data uses user-daemon shared memory Iov (IB-registered) + shared ring Ior for io_uring-like batched submission (io_depth) zero-copy async I/O

## Cases

### [deepseek-ai/3FS](../../analyses/deepseek-ai__3FS.md)

- Evidence: [src/lib/api/UsrbIo.md · hf3fs_iorcreate4, hf3fs_iov](https://github.com/deepseek-ai/3FS/blob/e23f2af4a0c39a4270888737a35a7327a5e59a5d/src/lib/api/UsrbIo.md), [docs/design_notes.md · Asynchronous zero-copy API](https://github.com/deepseek-ai/3FS/blob/e23f2af4a0c39a4270888737a35a7327a5e59a5d/docs/design_notes.md)
- Effect: claim: FUSE saturates at ~400K/s 4KiB reads due to kernel spinlock contention; source: docs/design_notes.md; conditions: Linux 5.x FUSE
- Use in training: Dataloaders with many small random sample reads fill SSD/RDMA bandwidth via shared-ring batched submission instead of POSIX read. Shuffle/prefetch layers become unnecessary.
- Pitfalls: One ring per thread — sharing rings costs synchronization (design notes).
- Pitfalls: fd must be registered to use USRBIO.

```
int hf3fs_iorcreate4(struct hf3fs_ior *ior, const char *hf3fs_mount_point,
                     int entries, bool for_read, int io_depth,
                     int timeout, int numa, uint64_t flags);
```

