# uccl-project/uccl 분석

커밋 0f9e06ff3efaaee95a11bf59cd247ccc6288a783 · relevance partial

## 개요
NCCL API 를 유지한 채 네트워크 전송 계층을 소프트웨어로 다시 짠 통신 라이브러리. collective(NCCL 플러그인), P2P(KV 캐시·RL 가중치 전송), EP(DeepEP 를 EFA·Broadcom NIC·AMD 에서).

## 속도 주장
| 주장 | 조건 |
|---|---|
| AllReduce NCCL 대비 최대 2.5x | 6 HGX(H100x8), 8x400G RoCE |
| AllReduce NCCL 대비 최대 3.7x | 2x g4dn.8xlarge(T4), 50G ENA |

## 기법
- **패킷 흩뿌리기 (multipath-packet-spraying)**: src QP x dst QP 를 경로로 써 최대 256 경로(`kMaxPath`). 기존 전송은 1~소수 경로로 큰 데이터를 보내 혼잡에 취약.
- **혼잡 제어 선택**: Timely, Swift, EQDS(수신자 주도), 선택적 재전송.
- **작은 메시지 우회 (small-message-bypass-path)**: 9000B 미만은 타이밍 휠 우회, 8192B 미만은 캐시 QP 재사용.
- **상수 고정 (compile-time-dims)**: 경로 수·이력 크기 2의 거듭제곱 static_assert.

## 학습에 쓰는 법
클라우드 다중 노드 학습에서 NCCL 플러그인으로 교체. 로컬 RL 에는 원리(크기 임계값으로 경로 분리)만.

## 출처
- https://github.com/uccl-project/uccl/blob/0f9e06ff3efaaee95a11bf59cd247ccc6288a783/README.md
- https://github.com/uccl-project/uccl/blob/0f9e06ff3efaaee95a11bf59cd247ccc6288a783/collective/rdma/transport_config.h
- https://github.com/uccl-project/uccl/blob/0f9e06ff3efaaee95a11bf59cd247ccc6288a783/collective/efa/transport_config.h
