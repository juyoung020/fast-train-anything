# 작은 파일 다수를 큰 tar 샤드로 묶어 순차 읽기만 하게 하고 샤드를 노드·워커에 islice 로 분배 (`sharded-sequential-io`)

- 분류: `data-pipeline`
- 병목: `dataloader-stall`, `latency-bound`
- 사용 저장소: 1개

## 사례

### [webdataset/webdataset](../../analyses/webdataset__webdataset.md)

- 근거: [src/webdataset/shardlists.py · split_by_node / split_by_worker](https://github.com/webdataset/webdataset/blob/e0953f9bba17b416d5792d5a263b171c266e78be/src/webdataset/shardlists.py), [src/webdataset/tariterators.py · tar 스트림 반복자](https://github.com/webdataset/webdataset/blob/e0953f9bba17b416d5792d5a263b171c266e78be/src/webdataset/tariterators.py)
- 학습에 쓰는 법: 오프라인 RL·모방 학습 궤적을 수백 MB 샤드로 묶어 원격·HDD 에서도 순차 대역폭으로 읽는다
- 함정: 샤드 수가 (노드 x 워커) 보다 적으면 노는 워커가 생김, 랭크마다 표본 수가 달라 에폭 끝 불균형
- 함정: resampled(복원 추출)로 에폭 개념 없이 무한 스트림을 만들어 불균형 회피

```
yield from islice(src, rank, None, world_size)      # split_by_node
yield from islice(src, worker, None, num_workers)   # split_by_worker
```

