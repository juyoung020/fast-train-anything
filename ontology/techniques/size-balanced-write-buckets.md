# 텐서 쓰기 항목을 크기 내림차순 탐욕(LPT)으로 쓰기 스레드·파일에 균형 분배 (`size-balanced-write-buckets`)

- 분류: `data-pipeline`
- 병목: `load-imbalance`, `straggler`
- 사용 저장소: 1개

## 사례

### [ByteDance-Seed/ByteCheckpoint](../../analyses/ByteDance-Seed__ByteCheckpoint.md)

- 근거: [bytecheckpoint/engine/store_engine.py · _split_by_size_and_type](https://github.com/ByteDance-Seed/ByteCheckpoint/blob/6f00167c153f3e65a67240aaa5ef4850a1c740fd/bytecheckpoint/engine/store_engine.py)
- 학습에 쓰는 법: 병렬 쓰기에서 가장 느린 스레드가 전체 저장 시간을 결정하므로 크기 기준 균형을 맞춘다.
- 함정: 바이트(BYTE_IO) 항목은 라운드로빈 — 큰 pickle 객체가 있으면 불균형

```
tensor_w.sort(key=_item_size, reverse=True)
for wi in tensor_w:
    idx = min(enumerate(bucket_sizes), key=lambda x: x[1])[0]
    buckets[idx].append(wi); bucket_sizes[idx] += _item_size(wi)
```

