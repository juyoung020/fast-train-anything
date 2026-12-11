# 학습 랭크는 자기 샤드만 보내고 생성 랭크는 (다르게 병렬화된) 자기 샤드 바이트만 받는 M-to-N 리샤드 refit (`shard-to-shard-reshard-refit`)

- 분류: `communication-overlap`
- 병목: `communication`, `memory-capacity`
- 사용 저장소: 1개

## 사례

### [NVIDIA-NeMo/RL](../../analyses/NVIDIA-NeMo__RL.md)

- 근거: [docs/design-docs/nccl-reshard-refit.md · nccl_reshard_refit (refit_transport=nccl_reshard, NRL_REFIT_NUM_STREAMS)](https://github.com/NVIDIA-NeMo/RL/blob/8f1d9b8179da91c51474bf3703279e8e7821e5eb/docs/design-docs/nccl-reshard-refit.md)
- 학습에 쓰는 법: 학습·생성 병렬화가 다른 분리형 RL 에서 가중치 동기화 바이트와 피크 메모리를 줄인다
- 함정: 기본 비코로케이트 전송은 모든 전체 텐서를 모든 생성 랭크에 브로드캐스트 — 느리고 메모리 큼
- 함정: 양자화 소스는 논리 BF16 로 전송 후 수신측이 로컬 FP8 로 양자화
- 함정: refit 전 명시적 파라미터 동기화로 다음 겹친 all-gather 를 기다리던 옵티마이저 갱신을 반영
- 함정: 생성측 PP 별 벌크 리샤드를 CUDA 스트림 2개(기본)로 겹침

