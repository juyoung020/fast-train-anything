# MoonshotAI/checkpoint-engine — RL 가중치 갱신 20초

## 개요
학습 엔진 → 추론 엔진(vLLM) 가중치 갱신 미들웨어. ParameterServer 가 추론 엔진과 같은 노드에 상주. Broadcast(동기 전체 갱신, 기본)와 P2P(새 인스턴스 합류용, Mooncake transfer engine) 두 경로.

## 속도 주장 (README 표, vLLM v0.10.2rc1)
| 모델 | 기기 | 메타 | Broadcast | P2P |
|---|---|---|---|---|
| GLM-4.5-Air BF16 | 8xH800 TP8 | 0.12s | 3.47s | 4.12s |
| Qwen3-235B BF16 | 8xH800 TP8 | 0.33s | 6.22s | 7.10s |
| Kimi-K2 FP8 | 256xH20 TP16 | 1.22s | 16.04s | 16.75s |

## 기법
- **3단계 파이프라인**: H2D(디스크/학습 엔진 → GPU) → broadcast(워커 간) → reload(엔진이 필요한 부분만 복사). 공유 버퍼는 `bucket_size*2` 이중 버퍼, CUDA IPC 로 엔진에 핸들 한 번 전달, 제어는 ZeroMQ.
- **버킷 크기 자동 결정**: 최대 텐서 ≤ 여유 메모리/3 이면 h2d 버퍼 사용(모든 랭크 H2D 병렬), 아니면 직렬 후퇴.
- **실패 조기 종료**: 버킷마다 ret_code all_reduce.
- **P2P 버킷 배정**: 송수신 쌍마다 대역폭을 꽉 채우게 배정.

## 학습에 쓰는 법
공존(colocated) RL 에서 학습 단계 끝 → 롤아웃 시작 사이 거품을 줄인다. 큰 모델일수록 효과.

## 반면교사
- 버킷마다 synchronize+all_reduce — 버킷이 작으면 동기 비용이 지배.

## 출처
- https://github.com/MoonshotAI/checkpoint-engine/blob/0ac607299eb711cdd6b164e9eba04a7ade9cf98b/checkpoint_engine/ps.py
- https://github.com/MoonshotAI/checkpoint-engine/blob/0ac607299eb711cdd6b164e9eba04a7ade9cf98b/README.md
- https://arxiv.org/abs/2507.20534
