# stanford-cs336/assignment2-systems — LM 학습 시스템 과제 (FA2·DDP·FSDP·ZeRO)

## 개요
CS336 2026 과제 2. 저장소에는 빈 `cs336_systems`, 과제 1 참조 LM(`cs336-basics`), 핸드아웃 PDF, 채점 테스트가 있다. 학생이 구현할 것: FlashAttention-2(PyTorch 타일판 + Triton판, 순·역전파), 역전파와 통신을 겹치는 DDP, FSDP(bf16 통신, fp32 마스터), 샤딩 옵티마이저.

## 기법 (테스트·인터페이스가 정의하는 것)
- **online-softmax-flash-tiling** + **recompute-in-backward**: 순전파가 O와 L=logsumexp 반환, 역전파에서 재계산.
- **bucketed-grad-reduce-overlap**: 기울기 준비 즉시 파라미터별 비동기 통신, step 전 대기.
- **zero-redundancy-optimizer**: FSDP all-gather/reduce-scatter + 샤딩 옵티마이저.
- **bf16-autocast-no-scaler**: compute_dtype으로 통신·계산 bf16.
- 문서 연결: **no-host-sync**, **ddp-no-sync-grad-accumulation**, **pinned-host-staging** — PyTorch 튜닝 가이드·HF 문서 근거(URL evidence).

## 검증
- 어텐션: 표준 구현과 O·L·기울기 rtol/atol 1e-2, 인과 마스크.
- DDP: 단일 프로세스 학습과 고정 데이터로 대조.

## 학습에 쓰는 법
직접 만든 분산·어텐션 구현을 이 테스트 방식(참조 대조 + 고정 픽스처)으로 검증. RL 다중 GPU 학습도 "단일 GPU 결과 = 분산 결과" 대조가 기본.

## 출처
- https://github.com/stanford-cs336/assignment2-systems/blob/ca8bc81a59b70516f7ebb2da4808daade877c736/tests/adapters.py
- https://github.com/stanford-cs336/assignment2-systems/blob/ca8bc81a59b70516f7ebb2da4808daade877c736/tests/test_attention.py
- https://github.com/stanford-cs336/assignment2-systems/blob/ca8bc81a59b70516f7ebb2da4808daade877c736/tests/test_ddp.py
- https://github.com/stanford-cs336/assignment2-systems/blob/ca8bc81a59b70516f7ebb2da4808daade877c736/README.md
