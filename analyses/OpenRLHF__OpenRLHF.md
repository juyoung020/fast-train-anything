# OpenRLHF/OpenRLHF — Ray+vLLM+DeepSpeed RLHF

## 개요
"RLHF 시간의 80%는 생성" 이라는 전제로 vLLM 생성과 DeepSpeed ZeRO-3 학습을 Ray 액터로 묶음. 코드가 작고(파이썬 60여 파일) 비동기·코로케이트 구조를 읽기 좋다.

## 속도 주장
| 주장 | 출처 |
|---|---|
| RLHF 시간의 80%가 샘플 생성 | README.md (조건 미명시) |

## 기법
- **하이브리드 엔진**(colocated-hybrid-engine-offload): `--train.colocate_all --vllm.enable_sleep --ds.enable_sleep`. 학습 중엔 vLLM 슬립, 생성 중엔 `offload_deepspeed_states`. 교대마다 empty_cache.
- **비동기 파이프라인**: GenerateSamplesActor → Ray Queue → TrainingActor. `rollout_slots` 토큰 큐로 앞서 나갈 수 있는 스텝 수 제한(`async_queue_size`). 필터링으로 빈 배치면 토큰 반환(교착 방지).
- **VLLMLock**: 생성과 가중치 브로드캐스트가 겹치지 않게 하는 유일한 동기화 지점(배치 정책 일관성).
- **부분 롤아웃**: `pause_generation(mode="keep")` → 가중치 갱신 → `resume_generation`. 긴 꼬리 응답이 갱신을 막지 않음, 대신 한 응답에 여러 정책 버전.
- **접두사 캐시 리셋**: broadcast_to_vllm 에서 reset_prefix_cache 를 비동기로 걸고 전송 후 대기.
- **링 어텐션**: ring_flash_attn 어댑터로 HF FA2 교체.

## 반면교사
동기식 생성 대기. 접두사 캐시를 비우지 않은 가중치 갱신.

## 출처
- https://github.com/OpenRLHF/OpenRLHF/blob/83b31eca3a5cf17afb46263cb33d518f519cffb9/README.md
- https://github.com/OpenRLHF/OpenRLHF/blob/83b31eca3a5cf17afb46263cb33d518f519cffb9/openrlhf/trainer/ppo_trainer_async.py
- https://github.com/OpenRLHF/OpenRLHF/blob/83b31eca3a5cf17afb46263cb33d518f519cffb9/openrlhf/trainer/ray/ppo_actor.py
- https://github.com/OpenRLHF/OpenRLHF/blob/83b31eca3a5cf17afb46263cb33d518f519cffb9/openrlhf/trainer/ray/vllm_engine.py
- https://github.com/OpenRLHF/OpenRLHF/blob/83b31eca3a5cf17afb46263cb33d518f519cffb9/openrlhf/models/ring_attn_utils.py
