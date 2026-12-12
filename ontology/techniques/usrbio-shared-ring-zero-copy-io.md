# FUSE 경로는 메타 연산만, 데이터는 사용자-데몬 공유 메모리 Iov (`usrbio-shared-ring-zero-copy-io`)

- 분류: `data-pipeline`
- 병목: `dataloader-stall`, `lock-contention`, `memory-roundtrip`
- 사용 저장소: 1개

다른 이름: FUSE 경로는 메타 연산만, 데이터는 사용자-데몬 공유 메모리 Iov(IB 등록) + 공유 링 Ior 로 io_uring 처럼 일괄 제출(io_depth)하는 제로카피 비동기 I/O

## 사례

### [deepseek-ai/3FS](../../analyses/deepseek-ai__3FS.md)

- 근거: [src/lib/api/UsrbIo.md · hf3fs_iorcreate4, hf3fs_iov](https://github.com/deepseek-ai/3FS/blob/e23f2af4a0c39a4270888737a35a7327a5e59a5d/src/lib/api/UsrbIo.md), [docs/design_notes.md · Asynchronous zero-copy API](https://github.com/deepseek-ai/3FS/blob/e23f2af4a0c39a4270888737a35a7327a5e59a5d/docs/design_notes.md)
- 효과: claim: FUSE 는 4KiB 읽기 약 400K/s 에서 커널 스핀락 경합으로 포화; source: docs/design_notes.md; conditions: Linux 5.x FUSE
- 학습에 쓰는 법: 작은 임의 샘플 읽기가 많은 데이터로더는 POSIX read 대신 공유 링 일괄 제출로 SSD·RDMA 대역을 채운다. 셔플·프리페치 계층이 필요 없어진다.
- 함정: 링은 스레드마다 따로 — 링 공유는 동기화 비용(설계 노트).
- 함정: fd 를 등록해야 USRBIO 사용 가능.

```
int hf3fs_iorcreate4(struct hf3fs_ior *ior, const char *hf3fs_mount_point,
                     int entries, bool for_read, int io_depth,
                     int timeout, int numa, uint64_t flags);
```

