# 진행 중 생성을 KV 유지한 채 일시정지하고 가중치 갱신 후 재개(부분 롤아웃) (`partial-rollout-resume`)

- 분류: `scheduling-batching`
- 병목: `gpu-idle`, `straggler`, `tail-latency`
- 사용 저장소: 2개

다른 이름: 롤아웃 토큰 예산을 고정, 못 끝난 긴 궤적은 버퍼에 두고 다음 반복에서 이어 생성 / 진행 중 생성을 KV 유지한 채 일시정지하고 가중치 갱신 후 재개(부분 롤아웃)

## 사례

### [OpenRLHF/OpenRLHF](../../analyses/OpenRLHF__OpenRLHF.md)

- 근거: [openrlhf/trainer/ray/vllm_engine.py · pause_generation / resume_generation](https://github.com/OpenRLHF/OpenRLHF/blob/83b31eca3a5cf17afb46263cb33d518f519cffb9/openrlhf/trainer/ray/vllm_engine.py)
- 학습에 쓰는 법: 아주 긴 응답(꼬리)을 기다리느라 가중치 갱신이 막히지 않게 한다
- 함정: 한 응답 안에 여러 정책 버전 토큰이 섞임 → 중요도 보정 필요

```
async def pause_generation(self):
    await self.llm.pause_generation(mode="keep")
async def resume_generation(self):
    await self.llm.resume_generation()
```

### [ref/moonshot](../../analyses/ref__moonshot.md)

- 근거: [https://arxiv.org/abs/2501.12599 · Partial Rollouts](https://github.com/ref/moonshot/blob/0000000000000000000000000000000000000000/https://arxiv.org/abs/2501.12599)
- 학습에 쓰는 법: 긴 CoT RL 에서 가장 긴 응답이 반복 시간을 결정하지 않게.
- 함정: 이전 정책으로 만든 앞부분은 loss 에서 뺄 수 있음

