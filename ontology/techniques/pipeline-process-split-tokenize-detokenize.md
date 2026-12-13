# Split tokenization (HTTP server), scheduling (router), inference and detokenization into separate processes to overlap pre/post-processing with inference without GIL contention (`pipeline-process-split-tokenize-detokenize`)

- Category: `postprocessing-reduction`
- Bottleneck: `gpu-idle`, `postprocessing-cost`, `preprocessing-cost`, `python-overhead`
- Repositories: 1

Also known as: Separate tokenization (HTTP server), scheduling (router), inference and detokenization into different processes to overlap pre/post-processing with inference without GIL contention

## Cases

### [ModelTC/LightLLM](../../analyses/ModelTC__LightLLM.md)

- Evidence: [lightllm/server/router/manager.py · RouterManager.__init__ (zmq PULL/PUSH to detokenization)](https://github.com/ModelTC/LightLLM/blob/9689562ef3489972ccc941f5aae38c241b546d07/lightllm/server/router/manager.py), [lightllm/server/detokenization/decode.py · decode_token](https://github.com/ModelTC/LightLLM/blob/9689562ef3489972ccc941f5aae38c241b546d07/lightllm/server/detokenization/decode.py)
- Use in training: Move tokenization, detokenization and reward scoring of rollout text out of the GPU inference process so the GPU never waits on Python post-processing
- Pitfalls: Inter-process latency exists, so heavy data goes through shared memory and sockets only notify

```
self.zmq_recv_socket = context.socket(zmq.PULL)
self.send_to_detokenization = context.socket(zmq.PUSH)
```

