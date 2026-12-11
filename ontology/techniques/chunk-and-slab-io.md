# 큰 텐서는 512MB 청크로 쪼개 병렬 I/O(랭크당 동시성 16), 작은 텐서는 128MB 슬랩으로 묶어 I/O 횟수 감소 (`chunk-and-slab-io`)

- 분류: `data-pipeline`
- 병목: `latency-bound`, `postprocessing-cost`
- 사용 저장소: 1개

## 사례

### [meta-pytorch/torchsnapshot](../../analyses/meta-pytorch__torchsnapshot.md)

- 근거: [torchsnapshot/knobs.py · _DEFAULT_MAX_CHUNK_SIZE_BYTES / _DEFAULT_SLAB_SIZE_THRESHOLD_BYTES / _DEFAULT_MAX_PER_RANK_IO_CONCURRENCY](https://github.com/meta-pytorch/torchsnapshot/blob/271ba4ee23217ad3a9a3afb67aca073ee2eba26c/torchsnapshot/knobs.py), [torchsnapshot/batcher.py · batch_write_requests](https://github.com/meta-pytorch/torchsnapshot/blob/271ba4ee23217ad3a9a3afb67aca073ee2eba26c/torchsnapshot/batcher.py)
- 학습에 쓰는 법: 작은 파라미터 텐서 수백 개를 파일 하나로 묶어 저장 지연을 줄인다
- 함정: 슬랩 묶음은 바이트 구간이 연속이어야 함(batcher 검증)

```
_DEFAULT_MAX_CHUNK_SIZE_BYTES: int = 512 * 1024 * 1024
_DEFAULT_SLAB_SIZE_THRESHOLD_BYTES: int = 128 * 1024 * 1024
_DEFAULT_MAX_PER_RANK_IO_CONCURRENCY: int = 16
```

