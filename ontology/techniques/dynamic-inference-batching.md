# 추론 워커가 최대 25 ms 동안 요청을 모아 한 번에 forward (`dynamic-inference-batching`)

- 분류: `scheduling-batching`
- 병목: `launch-overhead`, `low-occupancy`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [alex-petrenko/sample-factory](../../analyses/alex-petrenko__sample-factory.md)

- 근거: [sample_factory/algo/sampling/inference_worker.py · InferenceWorker._get_inference_requests_async (wait_for_min_requests = 0.025)](https://github.com/alex-petrenko/sample-factory/blob/cb3e914ce1134e98195e1daa247100b14c19ac74/sample_factory/algo/sampling/inference_worker.py)
- 학습에 쓰는 법: 여러 수집 프로세스의 관측을 GPU 추론 한 번으로 묶어 작은 커널 다수를 피한다(SEED RL 식 중앙 추론)
- 함정: 대기 시간 상한이 지연과 배치 크기의 절충

```
wait_for_min_requests = 0.025
while len(self.requests) < self.min_num_requests and time.time() - waiting_started < wait_for_min_requests:
    policy_requests = self.inference_queue.get_many(timeout=0.005)
```

