# meta-pytorch/torchft 분석

커밋 a863f8b6b3d8347e71b9265e4ab07489136cda88 · relevance partial

## 기법
- **LocalSGD (local-sgd-infrequent-sync)**: sync_every 스텝마다 파라미터 평균.
- **Streaming DiLoCo 조각 겹치기 (streaming-fragment-sync-overlap)**: 조각별 시차 동기화, 별도 스트림, fragment_sync_delay 뒤 대기.
- **FP8 의사 그래디언트 (low-precision-communication)**: Triton 커널, 행별 스케일 인터리브.
- **쿼럼·피어 복구 (fault-tolerant-quorum)**, 검증용 punisher(무작위 강제 종료).

## 출처
- https://github.com/meta-pytorch/torchft/blob/a863f8b6b3d8347e71b9265e4ab07489136cda88/torchft/local_sgd.py
- https://github.com/meta-pytorch/torchft/blob/a863f8b6b3d8347e71b9265e4ab07489136cda88/torchft/quantization.py
- https://github.com/meta-pytorch/torchft/blob/a863f8b6b3d8347e71b9265e4ab07489136cda88/torchft/manager.py
