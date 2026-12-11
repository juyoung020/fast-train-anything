# 완료된 롤아웃 그룹 청크부터 가치 순전파·정책 순전파·GAE·정책 역전파를 진행하고 마지막에 한 번만 옵티마이저 스텝 (`streaming-ppo-chunks`)

- 분류: `async-pipelining`
- 병목: `gpu-idle`, `tail-latency`
- 사용 저장소: 1개

## 사례

### [NVIDIA-NeMo/RL](../../analyses/NVIDIA-NeMo__RL.md)

- 근거: [docs/design-docs/ppo-colocated-streaming.md · Update lifecycle / Tail-aware selection (min_groups_for_streaming_train)](https://github.com/NVIDIA-NeMo/RL/blob/8f1d9b8179da91c51474bf3703279e8e7821e5eb/docs/design-docs/ppo-colocated-streaming.md)
- 학습에 쓰는 법: 롤아웃 꼬리를 기다리는 동안 이미 끝난 샘플로 순·역전파를 미리 해 학습 GPU 공백을 줄인다
- 함정: 청크별 어드밴티지 정규화는 청크 경계에 따라 값이 바뀌므로 normalize_advantages=false 필요
- 함정: 정책 기울기는 GPU 에 남기고 파라미터·옵티마이저 상태만 오프로드 → 가치 추론 배치 메모리 감소
- 함정: 기울기 정규화 분모는 전체 스텝의 유효 토큰 수
- 함정: 실제 청크 수는 로그(train_pump ... chunk)로 확인 — 정상 종료만으로 스트리밍 여부를 알 수 없음

```
async_rl:
  min_groups_for_streaming_train: 32
For batch 128 and minimum 32, selecting 88 then 32 would leave 8. The gate waits for the remaining 40,
producing 88 + 40 instead of 88 + 32 + 8.
```

