# 남은 꼬리가 최소 청크의 절반보다 작아질 선택은 미뤄 작은 마지막 청크(모델 전환 비용) 방지 (`tail-aware-chunk-gating`)

- 분류: `scheduling-batching`
- 병목: `gpu-idle`, `launch-overhead`
- 사용 저장소: 1개

## 사례

### [NVIDIA-NeMo/RL](../../analyses/NVIDIA-NeMo__RL.md)

- 근거: [docs/design-docs/ppo-colocated-streaming.md · Tail-aware selection](https://github.com/NVIDIA-NeMo/RL/blob/8f1d9b8179da91c51474bf3703279e8e7821e5eb/docs/design-docs/ppo-colocated-streaming.md)
- 학습에 쓰는 법: 스트리밍 처리에서 청크 수를 줄여 정책·가치 모델 교대 오버헤드를 아낀다
- 함정: 최소값이 배치의 약 2/3 를 넘으면 사실상 항상 한 청크

