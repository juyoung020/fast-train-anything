# 새로 합류·복구하는 그룹이 디스크 체크포인트 대신 살아 있는 피어에게서 HTTP/ProcessGroup 으로 상태를 직접 받음(별도 recovery 스트림) (`in-memory-replica-recovery`)

- 분류: `data-pipeline`
- 병목: `gpu-idle`, `network-bandwidth`, `serialization`, `straggler`, `wallclock-eval-cost`
- 사용 저장소: 3개

다른 이름: 디스크 체크포인트 대신 다른 데이터 병렬 복제본의 메모리 상태에서 바로 복구 / 백업 그룹 노드끼리 공유 메모리 체크포인트를 서로 복제, 교체 노드는 이웃 메모리에서 gather / 새로 합류·복구하는 그룹이 디스크 체크포인트 대신 살아 있는 피어에게서 HTTP/ProcessGroup 으로 상태를 직접 받음(별도 recovery 스트림)

## 사례

### [intelligent-machine-learning/dlrover](../../analyses/intelligent-machine-learning__dlrover.md)

- 근거: [dlrover/trainer/torch/flash_checkpoint/replica.py · CkptReplicaManger.backup / gather](https://github.com/intelligent-machine-learning/dlrover/blob/dbb84019b51b9dca0f8242123b49506efc80b84b/dlrover/trainer/torch/flash_checkpoint/replica.py)
- 학습에 쓰는 법: 노드 하나가 통째로 교체돼도 원격 저장소 없이 재개.
- 함정: 백업 그룹은 NODE_RANK 가 아니라 랑데부 순서 위치로 묶어야 함(토폴로지 재정렬 시 둘이 다름 — 코드 주석)

### [meta-pytorch/torchft](../../analyses/meta-pytorch__torchft.md)

- 근거: [torchft/checkpointing/pg_transport.py · PGTransport](https://github.com/meta-pytorch/torchft/blob/a863f8b6b3d8347e71b9265e4ab07489136cda88/torchft/checkpointing/pg_transport.py), [torchft/checkpointing/http_transport.py · HTTPTransport](https://github.com/meta-pytorch/torchft/blob/a863f8b6b3d8347e71b9265e4ab07489136cda88/torchft/checkpointing/http_transport.py), [torchft/manager.py · _recovery_stream / allow_heal](https://github.com/meta-pytorch/torchft/blob/a863f8b6b3d8347e71b9265e4ab07489136cda88/torchft/manager.py)
- 학습에 쓰는 법: 스팟/선점 인스턴스 학습에서 재합류 시간을 체크포인트 로드 시간보다 줄인다.
- 함정: 치유 중인 스텝의 기울기는 평균에 넣지 않도록 participating 수를 다시 계산

### [ref/google](../../analyses/ref__google.md)

- 근거: [https://arxiv.org/abs/2312.11805 · redundant in-memory copies of the model state](https://github.com/ref/google/blob/0000000000000000000000000000000000000000/https://arxiv.org/abs/2312.11805)
- 효과: claim: goodput 85% → 97% (largest job); source: https://arxiv.org/abs/2312.11805; conditions: Gemini Ultra, TPUv4 다수 데이터센터
- 학습에 쓰는 법: 복구 시간 단축

