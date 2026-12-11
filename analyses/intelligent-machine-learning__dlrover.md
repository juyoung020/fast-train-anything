# intelligent-machine-learning/dlrover — Ant Group 탄력 학습 · Flash Checkpoint

## 개요
K8s/Ray 위 탄력·장애 허용 분산 학습. LLM 학습 속도와 직결되는 것은 Flash Checkpoint(체크포인트 정지 시간·장애 손실 축소)와 straggler 사전 탐지.

## 속도 주장 (docs/blogs/flash_checkpoint.md)
| 항목 | 값 |
|---|---|
| 정지 시간 | SSD 대비 10배, NAS 대비 약 100배 감소 |
| 65B·수천 GPU | 체크포인트 낭비 약 5배, 영속화 약 70배 감소, goodput 90%→95% |
| 장애 유형 | 약 75% 가 프로세스 재시작만으로 복구 |

## 기법
- **공유 메모리 바이트 복사 + 비동기 영속화**: 첫 저장 때 상태 크기만큼 연속 공유 메모리 확보, 피클 없이 텐서 바이트 복사, 에이전트 프로세스가 저장소로.
- **중단점 영속화·메모리 재적재**: 학습 프로세스가 죽어도 공유 메모리는 살아 있음 → 에이전트가 긴급 저장, 재시작 프로세스는 메모리에서 로드.
- **노드 간 복제**(`replica.py`): 백업 그룹이 서로의 메모리 체크포인트를 보관.
- **straggler 2라운드 짝 검사**(`docs/design/straggler-detection.md`).

## 학습에 쓰는 법
메모리 저장 주기는 짧게, 디스크 주기는 길게. 학습 시작 전 사전 점검으로 느린 노드 제거.

## 출처
- https://github.com/intelligent-machine-learning/dlrover/blob/dbb84019b51b9dca0f8242123b49506efc80b84b/docs/blogs/flash_checkpoint.md
- https://github.com/intelligent-machine-learning/dlrover/blob/dbb84019b51b9dca0f8242123b49506efc80b84b/dlrover/trainer/torch/flash_checkpoint/replica.py
- https://github.com/intelligent-machine-learning/dlrover/blob/dbb84019b51b9dca0f8242123b49506efc80b84b/docs/design/straggler-detection.md
