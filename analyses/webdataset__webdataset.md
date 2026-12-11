# webdataset/webdataset 분석

커밋 e0953f9bba17b416d5792d5a263b171c266e78be · relevance partial

## 개요
tar 샤드 + IterableDataset. 무작위 접근(작은 파일 수백만 개 열기)을 순차 스트리밍으로 바꾸는 것이 핵심.

## 기법
- **샤드 순차 I/O (sharded-sequential-io)**: `split_by_node`/`split_by_worker` 가 `islice(src, rank, None, world)` 로 샤드 분배. resampled 로 무한 스트림.
- **스트리밍 셔플 버퍼 (streaming-shuffle-buffer)**: `filters.py::_shuffle` — 버퍼 bufsize, initial 만 차면 출력 시작, 한 번에 둘씩 채움.
- **정렬 이진 텐서 (aligned-binary-tensor-format)**: tenbin, 64B 배수 청크, mmap·RDMA 직접 사용.

## 반면교사
시드 없는 셔플 → 재현 불가.

## 출처
- https://github.com/webdataset/webdataset/blob/e0953f9bba17b416d5792d5a263b171c266e78be/src/webdataset/filters.py
- https://github.com/webdataset/webdataset/blob/e0953f9bba17b416d5792d5a263b171c266e78be/src/webdataset/shardlists.py
- https://github.com/webdataset/webdataset/blob/e0953f9bba17b416d5792d5a263b171c266e78be/src/webdataset/tenbin.py
