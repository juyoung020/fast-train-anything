# alibaba/ROLL — 비동기·꼬리 대응 LLM RL

## 개요
Ray 다중 역할(actor_train, actor_infer, reference, reward, critic) + Megatron-Core/FSDP2 + vLLM/SGLang. RLVR·agentic·distill·DPO 파이프라인. 속도 관련 논문: ROLL Flash(arXiv 2510.11345), RollPacker(2509.21009), RollArt(2512.22560, OSDI26).

## 속도 주장
| 항목 | 값 |
|---|---|
| ROLL Flash | RLVR 최대 2.24배, agentic 2.72배 (동기 대비) |
| RollPacker | veRL 대비 2.03~2.56배, 최대 128 H800 |

## 기법
- **트랜잭션 ReplayBuffer** (`roll/distributed/scheduler/generate_scheduler.py`): poll(속도 제한) → begin(스텝 결합) → commit/abort → gc(에폭식 회수). `async_generation_ratio` 로 허용 지연(소수 가능). 0 이면 동기.
- **추가 프롬프트 선투입**: 동적 샘플링으로 걸러질 몫을 미리 띄우고 배치가 차면 abort.
- **tail batching**(논문): 긴 응답은 별도 긴 라운드로.
- **sleep/offload + 모델 갱신 그룹**.

## 학습에 쓰는 법
GRPO/DAPO 류 학습에서 롤아웃 꼬리 때문에 학습 GPU 가 노는 시간을 지연 1스텝 비동기 또는 tail batching 으로 줄인다.

## 출처
- https://github.com/alibaba/ROLL/blob/344f0838734a18def8f60a27e4b965b63cca9afe/roll/distributed/scheduler/generate_scheduler.py
- https://arxiv.org/abs/2510.11345 , https://arxiv.org/abs/2509.21009 , https://arxiv.org/abs/2506.06122
