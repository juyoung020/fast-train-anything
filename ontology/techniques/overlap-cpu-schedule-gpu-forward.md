# GPU 가 배치 N 을 도는 동안 CPU 가 배치 N+1 을 스케줄, 다음 입력 토큰은 GPU 버퍼(FutureMap)에서 직접 가져옴 (`overlap-cpu-schedule-gpu-forward`)

- 분류: `async-pipelining`
- 병목: `gpu-idle`, `host-sync`, `python-overhead`
- 사용 저장소: 2개

다른 이름: GPU 가 forward(N)·sample(N) 하는 동안 CPU 가 post-process(N-1)→launch_sample(N)→schedule(N+1)→launch_forward(N+1); 진행 중 프리필 청크를 캐시 길이로 미리 계산 / GPU 가 배치 N 을 도는 동안 CPU 가 배치 N+1 을 스케줄, 다음 입력 토큰은 GPU 버퍼(FutureMap)에서 직접 가져옴

## 사례

### [deepseek-ai/DeepInfer](../../analyses/deepseek-ai__DeepInfer.md)

- 근거: [doc/inference_deployment_qa.md · Asynchronous scheduling (zero-overhead batch scheduler)](https://github.com/deepseek-ai/DeepInfer/blob/f894829c56c72ac9cfc5ecae95fbe3583c9b0e60/doc/inference_deployment_qa.md), [csrc/engine/scheduler.hpp · scheduler](https://github.com/deepseek-ai/DeepInfer/blob/f894829c56c72ac9cfc5ecae95fbe3583c9b0e60/csrc/engine/scheduler.hpp)
- 학습에 쓰는 법: RL 롤아웃·학습 루프에서 로그·후처리·다음 배치 준비를 GPU 실행과 한 스텝 어긋나게 겹친다.
- 함정: 다음 스텝 스케줄 시점에 이전 스텝 결과(신뢰도)가 없다 — 총 예산만 CPU 가 정하고 요청별 길이는 GPU 커널이 재계산.

### [sgl-project/sglang](../../analyses/sgl-project__sglang.md)

- 근거: [python/sglang/srt/managers/scheduler.py · Scheduler.event_loop_overlap, Scheduler.init_overlap](https://github.com/sgl-project/sglang/blob/01efe0f4da6e3bfeb8fc8506fb03e974dc8e1271/python/sglang/srt/managers/scheduler.py), [python/sglang/srt/managers/overlap_utils.py · resolve_forward_inputs](https://github.com/sgl-project/sglang/blob/01efe0f4da6e3bfeb8fc8506fb03e974dc8e1271/python/sglang/srt/managers/overlap_utils.py)
- 학습에 쓰는 법: RL 롤아웃·환경 스텝 루프에서 다음 스텝 준비(파이썬)를 현재 GPU 계산 뒤로 숨기고, 행동은 GPU 버퍼에서 바로 다음 입력으로 쓴다
- 함정: 이전 배치 결과를 CPU 가 아직 모르는 상태에서 다음 배치를 만들므로 종료 판정이 한 스텝 늦다(enable_skip_finishing_decode)
- 함정: 표본 토큰을 CPU 로 가져와 다시 올리는 왕복을 없애려면 다음 입력을 GPU 인덱스 gather 로 만들어야 한다

```
def event_loop_overlap(self):
    """A scheduler loop that overlaps the CPU processing and GPU computation."""
...
batch.input_ids = future_map.output_tokens_buf[batch.req_pool_indices]
```

