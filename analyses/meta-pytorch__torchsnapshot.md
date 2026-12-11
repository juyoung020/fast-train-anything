# meta-pytorch/torchsnapshot 분석

커밋 271ba4ee23217ad3a9a3afb67aca073ee2eba26c · relevance partial

## 개요
분산 체크포인트(후처리) 비용 줄이기.

## 기법 (후처리 줄이기 관점)
- **비동기 스테이징 파이프라인 (async-checkpoint-writer)**: D2H 스테이징 / 쓰기를 asyncio 로 겹침, 랭크 메모리 예산 = 가용 메모리 x 계수 / 로컬 랭크 수.
- **복제 쓰기 분산 (replicated-tensor-dedup-save)**: 부하 최소 랭크 배정.
- **청크·슬랩 (chunk-and-slab-io)**: 512MB 청크, 128MB 슬랩, 랭크당 I/O 동시성 16.
- **제로카피 직렬화 (zero-copy-serialization)**.

## 출처
- https://github.com/meta-pytorch/torchsnapshot/blob/271ba4ee23217ad3a9a3afb67aca073ee2eba26c/torchsnapshot/scheduler.py
- https://github.com/meta-pytorch/torchsnapshot/blob/271ba4ee23217ad3a9a3afb67aca073ee2eba26c/torchsnapshot/partitioner.py
- https://github.com/meta-pytorch/torchsnapshot/blob/271ba4ee23217ad3a9a3afb67aca073ee2eba26c/torchsnapshot/knobs.py
