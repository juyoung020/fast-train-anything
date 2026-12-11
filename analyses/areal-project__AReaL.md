# areal-project/AReaL — 완전 비동기 LLM RL

## 개요
분리형(학습·추론 다른 GPU) 완전 비동기 RL. 문서가 알고리즘-시스템 결합을 잘 설명(docs/en/algorithms/async.md, prox_approx.md, sequence_packing.md).

## 속도 주장
| 주장 | 조건 |
|---|---|
| 동기 대비 2.77배 | boba², README(논문) |
| 동기 설정은 보통 2배 느림 | async.md |
| 근위 로그확률 근사로 27% 단축(207→163분/300스텝) | GSM8K |

## 기법
- **오프폴리시 상한**: max_head_offpolicyness(2–8), mask_stale_tokens 로 오래된 토큰만 손실에서 제외(분모·보상·어드밴티지 유지).
- **분리형 PPO**: π_behave(생성), π_proximal(한 스텝 전), π_θ. 클리핑은 근위 기준, IS 는 행동 기준.
- **근위 로그확률 근사**: α = (v_prox − v_behave)/(v_θ − v_behave), log π_prox ≈ log π_behave + α(log π_θ − log π_behave) — 순전파 1회 제거.
- **패킹**: FFD / KK 선택, max_tokens_per_mb.
- **비동기 체크포인트**: DCP async_save + 고정 메모리 스테이징, 단일 워커 스레드, 백그라운드 장벽용 별도 프로세스 그룹.

## 검증
동기 기준선(오프폴리시 0)과 비교, 테스트 세트에서 보상 상승부터 확인.

## 출처
- https://github.com/areal-project/AReaL/blob/792554ffe7a50fbcde5c66ab843eeb46737fffd2/README.md
- https://github.com/areal-project/AReaL/blob/792554ffe7a50fbcde5c66ab843eeb46737fffd2/docs/en/algorithms/async.md
- https://github.com/areal-project/AReaL/blob/792554ffe7a50fbcde5c66ab843eeb46737fffd2/docs/en/algorithms/prox_approx.md
- https://github.com/areal-project/AReaL/blob/792554ffe7a50fbcde5c66ab843eeb46737fffd2/docs/en/algorithms/sequence_packing.md
- https://github.com/areal-project/AReaL/blob/792554ffe7a50fbcde5c66ab843eeb46737fffd2/areal/utils/async_checkpoint.py
