# mosaicml/streaming 분석

커밋 1381ca1213fc95b6573efb44e5ec9f85c765ce1c · relevance partial

## 개요
원격 객체 저장소 스트리밍 데이터셋(MDS 샤드). 핵심은 **탄력적 결정론**: 노드 수가 바뀌어도 같은 표본 순서·중간 재개.

## 기법
- **정준 노드 결정론 셔플 (elastic-deterministic-shuffle)**: `py1e.py` — 실행 시드로 샤드 순서 고정, 정준 노드 경계로 나눔, 에폭 시드로 노드 안 순서만 섞음.
- **블록 셔플·캐시 상한 (block-shuffle-cache-limit)**: block_size(2^18) 범위 가우스 이동, cache_limit ≥ 최대 샤드 x4.
- **predownload (async-prefetch-overlap)**: 기본 8 x 배치.
- **공유 메모리 상태 (shm-cross-rank-state)**: 노드 랭크들이 SharedArray/Barrier/Scalar 로 상태 공유, 다운로드 중복 제거.

## 학습에 쓰는 법
스팟 인스턴스 재개 재현성, 노드 내 데이터 캐시 공유.

## 출처
- https://github.com/mosaicml/streaming/blob/1381ca1213fc95b6573efb44e5ec9f85c765ce1c/streaming/base/shuffle/py1e.py
- https://github.com/mosaicml/streaming/blob/1381ca1213fc95b6573efb44e5ec9f85c765ce1c/streaming/base/partition/orig.py
- https://github.com/mosaicml/streaming/blob/1381ca1213fc95b6573efb44e5ec9f85c765ce1c/streaming/base/dataset.py
