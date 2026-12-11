# 궤적이 미니배치만큼 모이면 즉시 forward_backward — 전체 배치 대기 없이 샘플링과 학습을 한 반복 안에서 겹침 (`streaming-minibatch-rl-train`)

- 분류: `training-loop`
- 병목: `gpu-idle`, `tail-latency`
- 사용 저장소: 1개

## 사례

### [thinking-machines-lab/tinker-cookbook](../../analyses/thinking-machines-lab__tinker-cookbook.md)

- 근거: [tinker_cookbook/rl/train.py · StreamMinibatchConfig](https://github.com/thinking-machines-lab/tinker-cookbook/blob/17b46ad987955559cee37195b0ee09f90897e4a0/tinker_cookbook/rl/train.py)
- 학습에 쓰는 법: 롤아웃 길이 꼬리가 긴 LLM RL 에서 학습기가 노는 시간 제거.

