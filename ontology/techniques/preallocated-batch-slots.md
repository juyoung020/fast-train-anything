# 파이프라인 출력 메모리를 (batches_ahead+2) 슬롯으로 미리 잡고 슬롯마다 CUDA 스트림·이벤트를 돌려 씀 (`preallocated-batch-slots`)

- 분류: `memory-layout`
- 병목: `dataloader-stall`, `host-sync`
- 사용 저장소: 1개

## 사례

### [libffcv/ffcv](../../analyses/libffcv__ffcv.md)

- 근거: [ffcv/loader/epoch_iterator.py · EpochIterator.__init__ (allocate_memory, cuda_streams)](https://github.com/libffcv/ffcv/blob/3a12966b3afe3a81733a732e633317d747bfaac7/ffcv/loader/epoch_iterator.py)
- 학습에 쓰는 법: 롤아웃·배치 버퍼를 링 슬롯으로 미리 할당하고 슬롯마다 스트림으로 H2D 를 겹친다

```
self.cuda_streams = [(ch.cuda.Stream() if IS_CUDA else None)
                     for _ in range(self.loader.batches_ahead + 2)]
self.memory_allocations = self.loader.graph.allocate_memory(
    self.loader.batch_size, self.loader.batches_ahead + 2)
```

