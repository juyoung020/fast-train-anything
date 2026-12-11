# google/brax — JAX 물리 + 완전 jit 학습 루프

## 개요
학습 쪽(brax/training) 중심 분석. PPO 학습 에폭이 "롤아웃 scan → GAE → 에폭×미니배치 SGD scan"의 중첩 scan 하나로 pmap된다.

## 속도 주장
README: TPU에서 초당 수백만 물리 스텝, 수 초~수 분 학습(정성).

## 기법
1. **jit-whole-step** — [train.py](https://github.com/google/brax/blob/e92ec419b7c03679733dd6d4f0a62ce9caa41125/brax/training/agents/ppo/train.py) `training_epoch` = scan, 다시 pmap. [acting.py](https://github.com/google/brax/blob/e92ec419b7c03679733dd6d4f0a62ce9caa41125/brax/training/acting.py) `generate_unroll` = scan.
2. **buffer-donation** — reset_fn과 training_epoch가 상태를 donate.
3. **static-args-recompile-guard** — `_strip_weak_type`로 weak_type 차이 재컴파일 방지.
4. **cached-first-state-autoreset** — [training.py](https://github.com/google/brax/blob/e92ec419b7c03679733dd6d4f0a62ce9caa41125/brax/envs/wrappers/training.py) AutoResetWrapper가 첫 상태를 info에 저장해 done이면 where로 교체. 진짜 리셋은 num_resets_per_eval.
5. **substeps-in-kernel** — action_repeat를 scan.
6. **vmap-domain-randomization** — System 필드를 env 축으로 vmap(in_axes).
7. **pmap-pmean-data-parallel** — [gradients.py](https://github.com/google/brax/blob/e92ec419b7c03679733dd6d4f0a62ce9caa41125/brax/training/gradients.py) 기울기 pmean.

## 측정
metrics block_until_ready 후 sps 계산.

## 반면교사
새 pmap에서 x[0] 꺼내기는 느림 → addressable_shards[0].

## 출처
- https://github.com/google/brax/blob/e92ec419b7c03679733dd6d4f0a62ce9caa41125/brax/training/agents/ppo/train.py
- https://github.com/google/brax/blob/e92ec419b7c03679733dd6d4f0a62ce9caa41125/brax/training/acting.py
- https://github.com/google/brax/blob/e92ec419b7c03679733dd6d4f0a62ce9caa41125/brax/envs/wrappers/training.py
- https://github.com/google/brax/blob/e92ec419b7c03679733dd6d4f0a62ce9caa41125/brax/training/gradients.py
