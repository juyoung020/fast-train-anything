# 샤드 표본을 block_size 범위 안에서만 흩뜨리는 블록 셔플로 동시에 필요한 샤드 수(캐시 하한)를 제한 (`block-shuffle-cache-limit`)

- 분류: `data-pipeline`
- 병목: `dataloader-stall`, `memory-capacity`, `network-bandwidth`
- 사용 저장소: 1개

## 사례

### [mosaicml/streaming](../../analyses/mosaicml__streaming.md)

- 근거: [streaming/base/shuffle/py1e.py · block_size (1 << 18) 가우스 이동](https://github.com/mosaicml/streaming/blob/1381ca1213fc95b6573efb44e5ec9f85c765ce1c/streaming/base/shuffle/py1e.py), [streaming/base/dataset.py · cache_limit 검사(최대 샤드의 4배 이상)](https://github.com/mosaicml/streaming/blob/1381ca1213fc95b6573efb44e5ec9f85c765ce1c/streaming/base/dataset.py)
- 학습에 쓰는 법: 디스크가 작은 노드에서 큰 데이터셋을 쓸 때 셔플 범위로 캐시 크기를 조절한다
- 함정: cache_limit 이 최대 샤드 크기의 4배 미만이면 ValueError — 낮으면 다운로드·삭제 반복(thrashing)

