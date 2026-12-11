# DLR-RM/stable-baselines3

## 개요
가장 널리 쓰이는 PyTorch RL 알고리즘 구현. 정확성·재현성 우선이라 성능 공학은 최소. 학습 고속화 관점에서는 "장치 선택 원칙"과 "버퍼 메모리 절약", 그리고 반면교사(NumPy GAE 루프). relevance: partial.

## 속도 주장
| 주장 | 출처 | 비고 |
|---|---|---|
| SBX "up to 20x times" | docs/guide/sbx.md | 외부 트윗, 조건 미상 |

## 기법
1. **작은 MLP 는 CPU** (cpu-for-small-mlp-policy, 신규) — `on_policy_algorithm.py` 경고문(이슈 #1245).
2. **타임아웃 부트스트랩** (timeout-bootstrap, 신규) — `collect_rollouts`: `TimeLimit.truncated` 이면 γV(terminal_obs) 를 보상에 더함.
3. **next_obs 중복 제거** (next-obs-dedup-replay, 신규) — `buffers.py` `optimize_memory_usage`.
4. **no_grad 롤아웃** (no-host-sync 부분 적용).

## 반면교사
- `RolloutBuffer.compute_returns_and_advantage`: `for step in reversed(range(self.buffer_size))` NumPy 루프. TorchRL 의 conv1d GAE 와 대비.

## 출처
- https://github.com/DLR-RM/stable-baselines3/blob/928637704bac7a3334a82c5f01b5f022d514384c/stable_baselines3/common/on_policy_algorithm.py
- https://github.com/DLR-RM/stable-baselines3/blob/928637704bac7a3334a82c5f01b5f022d514384c/stable_baselines3/common/buffers.py
- https://github.com/DLR-RM/stable-baselines3/blob/928637704bac7a3334a82c5f01b5f022d514384c/docs/guide/sbx.md
