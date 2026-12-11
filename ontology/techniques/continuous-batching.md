# 스텝 단위 연속 배칭 (`continuous-batching`)

- 분류: `scheduling-batching`
- 병목: `kv-cache-memory`, `low-occupancy`, `tail-latency`
- 사용 저장소: 3개 · 씨앗 목록에 없는 새 기법

다른 이름: in-flight 배칭 — 용량 스케줄러(MaxUtilization / GuaranteedNoEvict / Static) / 반복(스텝) 단위 스케줄링 — 끝난 요청은 바로 빼고 새 요청을 다음 스텝에 끼움 / 스텝 단위 연속 배칭

## 사례

### [NVIDIA/TensorRT-LLM](../../analyses/NVIDIA__TensorRT-LLM.md)

- 근거: [cpp/tensorrt_llm/batch_manager/capacityScheduler.cpp · MaxUtilizationScheduler::operator(), StaticBatchScheduler](https://github.com/NVIDIA/TensorRT-LLM/blob/3429d018f7e6bd4f2c0935984b2e85dc238a7133/cpp/tensorrt_llm/batch_manager/capacityScheduler.cpp)
- 학습에 쓰는 법: 롤아웃 생성기에서 KV 여유를 보고 요청을 받는 정책을 고른다
- 함정: MaxUtilization 은 KV 가 모자라면 마지막에 시작한 요청을 pause(선점)한다

### [sgl-project/sglang](../../analyses/sgl-project__sglang.md)

- 근거: [python/sglang/srt/managers/scheduler.py · Scheduler.get_next_batch_to_run](https://github.com/sgl-project/sglang/blob/01efe0f4da6e3bfeb8fc8506fb03e974dc8e1271/python/sglang/srt/managers/scheduler.py)
- 학습에 쓰는 법: 길이 다른 롤아웃을 꼬리 없이 생성

### [vllm-project/vllm](../../analyses/vllm-project__vllm.md)

- 근거: [vllm/v1/core/sched/scheduler.py · Scheduler.schedule](https://github.com/vllm-project/vllm/blob/fde35c4632bbf8695f9cd8f784ad97155ff75bae/vllm/v1/core/sched/scheduler.py)
- 학습에 쓰는 법: 길이가 제각각인 RL 롤아웃 생성에서 가장 긴 샘플을 기다리며 GPU 를 놀리지 않는다
- 함정: KV 블록이 모자라면 실행 중 요청을 선점(preempt)해야 하고, 선점된 요청의 진행 중 출력 처리가 복잡해진다

```
# There's no "decoding phase" nor "prefill phase" in the scheduler.
# Each request just has the num_computed_tokens and
# num_tokens_with_spec. ...
# At each step, the scheduler tries to assign tokens to the requests
# so that each request's num_computed_tokens can catch up its
# num_tokens_with_spec.
```

