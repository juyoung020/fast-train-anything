# 병렬 환경 관측을 모아 에이전트 act/observe 를 한 번에 호출(타임스텝 동기) (`batched-agent-calls`)

- 분류: `env-vectorization`
- 병목: `launch-overhead`, `python-overhead`
- 사용 저장소: 1개

## 사례

### [tensorforce/tensorforce](../../analyses/tensorforce__tensorforce.md)

- 근거: [tensorforce/execution/runner.py · Runner.run(batch_agent_calls, sync_timesteps), handle_observe_joint, handle_act_joint](https://github.com/tensorforce/tensorforce/blob/b05defa283d8054d3165740c74c6604aa38c81d4/tensorforce/execution/runner.py)
- 학습에 쓰는 법: N 개 환경의 정책 추론을 배치 한 번으로 묶어 GPU 호출 수를 1/N 로 줄인다.
- 함정: 배치 호출은 타임스텝 동기를 강제 — 가장 느린 환경을 기다림

```
self.batch_agent_calls = batch_agent_calls or (self.num_vectorized is not None)
self.sync_timesteps = sync_timesteps or self.batch_agent_calls
```

