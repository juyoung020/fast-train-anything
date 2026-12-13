# Inference worker collects requests for up to 25 ms and runs one forward (`dynamic-inference-batching`)

- Category: `scheduling-batching`
- Bottleneck: `launch-overhead`, `low-occupancy`
- Repositories: 1

Also known as: Inference worker gathers requests for up to 25 ms and runs one forward

## Cases

### [alex-petrenko/sample-factory](../../analyses/alex-petrenko__sample-factory.md)

- Evidence: [sample_factory/algo/sampling/inference_worker.py · InferenceWorker._get_inference_requests_async (wait_for_min_requests = 0.025)](https://github.com/alex-petrenko/sample-factory/blob/cb3e914ce1134e98195e1daa247100b14c19ac74/sample_factory/algo/sampling/inference_worker.py)
- Use in training: Batch observations from many collector processes into one GPU inference to avoid many small kernels (SEED RL-style central inference)
- Pitfalls: Wait-time cap trades latency against batch size

```
wait_for_min_requests = 0.025
while len(self.requests) < self.min_num_requests and time.time() - waiting_started < wait_for_min_requests:
    policy_requests = self.inference_queue.get_many(timeout=0.005)
```

