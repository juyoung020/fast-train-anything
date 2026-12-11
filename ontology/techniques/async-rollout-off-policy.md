# 롤아웃 생성을 별도 프로세스·큐로 학습과 동시에 돌리고 정책 버전을 기록 (`async-rollout-off-policy`)

- 분류: `async-pipelining`
- 병목: `straggler`, `tail-latency`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [huggingface/trl](../../analyses/huggingface__trl.md)

- 근거: [trl/trainer/async_grpo_trainer.py · RolloutGroup.model_version / _child_main(samples_queue)](https://github.com/huggingface/trl/blob/ac4d8de895a5435b3ca39c9a4850bf518d1d3eae/trl/trainer/async_grpo_trainer.py)
- 학습에 쓰는 법: 긴 롤아웃 꼬리 때문에 GPU 가 노는 시간을 생성·학습 겹치기로 숨긴다
- 함정: 롤아웃이 몇 버전 뒤처질 수 있어 중요도 보정 필요

