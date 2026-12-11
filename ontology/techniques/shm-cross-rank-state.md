# 같은 노드 랭크·워커들이 공유 메모리 배열·스칼라·장벽으로 에폭·샤드 상태와 로컬 캐시를 공유(중복 다운로드 제거) (`shm-cross-rank-state`)

- 분류: `thread-sync-reduction`
- 병목: `lock-contention`, `network-bandwidth`
- 사용 저장소: 1개

## 사례

### [mosaicml/streaming](../../analyses/mosaicml__streaming.md)

- 근거: [streaming/base/shared/memory.py · SharedMemory](https://github.com/mosaicml/streaming/blob/1381ca1213fc95b6573efb44e5ec9f85c765ce1c/streaming/base/shared/memory.py), [streaming/base/dataset.py · SharedArray / SharedBarrier / SharedScalar (_next_epoch, cache filelock)](https://github.com/mosaicml/streaming/blob/1381ca1213fc95b6573efb44e5ec9f85c765ce1c/streaming/base/dataset.py)
- 학습에 쓰는 법: 한 노드 여러 GPU 프로세스가 같은 데이터를 쓰면 공유 메모리 캐시 하나로 다운로드·디코딩을 한 번만
- 함정: 다운로드·삭제는 파일 락으로 보호 — 락 구간을 짧게 유지해야 함

