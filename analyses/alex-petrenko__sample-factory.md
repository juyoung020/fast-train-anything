# alex-petrenko/sample-factory — 비동기 APPO 고처리량 RL

## 개요
러너·롤아웃 워커·추론 워커·러너(learner)를 별도 프로세스로 띄우고, 모든 궤적·정책 출력 텐서를 공유 메모리에 사전 할당한다. 큐로는 (워커, split, 버퍼 인덱스)만 오간다. 단일 머신 최대 처리량을 목표로 설계됐고 PBT·다중 정책도 지원.

## 속도 주장
| 출처 | 값 | 비고 |
|---|---|---|
| README 인용 논문 | 100,000 FPS | 픽셀 관측 3D 환경 |
| envpool README(타 저장소) | DGX-A100 Atari 707,494 FPS | 같은 장비 비교표 |

## 기법
1. **double-buffered-sampling** — 워커 env를 `worker_num_splits`개로 나눠 split 단위로 추론 요청([rollout_worker.py](https://github.com/alex-petrenko/sample-factory/blob/cb3e914ce1134e98195e1daa247100b14c19ac74/sample_factory/algo/sampling/rollout_worker.py)). 한 split이 GPU 응답을 기다리는 동안 다른 split이 시뮬.
2. **shared-memory-index-passing** — `init_tensor`가 `share_memory_()`, BufferMgr가 `slice(i, i+n)`을 큐에 넣음([shared_buffers.py](https://github.com/alex-petrenko/sample-factory/blob/cb3e914ce1134e98195e1daa247100b14c19ac74/sample_factory/algo/utils/shared_buffers.py)). 초기값을 MAGIC 값으로 채워 초기화 누락을 찾기 쉽게 한다.
3. **dynamic-inference-batching** — 추론 워커가 최대 25 ms 요청을 모아 forward([inference_worker.py](https://github.com/alex-petrenko/sample-factory/blob/cb3e914ce1134e98195e1daa247100b14c19ac74/sample_factory/algo/sampling/inference_worker.py)). 구간 타이머로 stack/forward/send를 분리 측정.
4. **policy-lag-mask** — `valids & (curr_version - buff.policy_version < max_policy_lag)` + V-trace(ρ̄, c̄ 클립)([learner.py](https://github.com/alex-petrenko/sample-factory/blob/cb3e914ce1134e98195e1daa247100b14c19ac74/sample_factory/algo/learning/learner.py)).
5. **shared-weights-version-poll** — 정책 버전 정수만 공유 메모리에서 읽고 바뀌면 load_state_dict([model_sharing.py](https://github.com/alex-petrenko/sample-factory/blob/cb3e914ce1134e98195e1daa247100b14c19ac74/sample_factory/algo/utils/model_sharing.py)).
6. **symmetric-ppo-clip** — 하한 1/(1+ε).

## 학습에 쓰는 법
CPU 시뮬레이터 + 단일 GPU 환경에서 "환경 프로세스 N개 → 공유 버퍼 → 중앙 GPU 추론" 구조가 가장 표준적. GPU 시뮬레이터라면 이 구조 대신 전부 GPU 상주(brax/IsaacLab 방식)가 낫다.

## 반면교사
- 장치 혼합 샘플은 cat 실패(TODO 주석) — 수집·추론 장치를 맞출 것.

## 출처
- https://github.com/alex-petrenko/sample-factory/blob/cb3e914ce1134e98195e1daa247100b14c19ac74/sample_factory/algo/utils/shared_buffers.py
- https://github.com/alex-petrenko/sample-factory/blob/cb3e914ce1134e98195e1daa247100b14c19ac74/sample_factory/algo/sampling/inference_worker.py
- https://github.com/alex-petrenko/sample-factory/blob/cb3e914ce1134e98195e1daa247100b14c19ac74/sample_factory/algo/sampling/rollout_worker.py
- https://github.com/alex-petrenko/sample-factory/blob/cb3e914ce1134e98195e1daa247100b14c19ac74/sample_factory/algo/learning/learner.py
- https://github.com/alex-petrenko/sample-factory/blob/cb3e914ce1134e98195e1daa247100b14c19ac74/sample_factory/algo/utils/model_sharing.py
