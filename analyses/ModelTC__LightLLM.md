# ModelTC/LightLLM — multi-process Python serving

## Overview
Triton kernels + a Python server. The distinguishing feature is the server structure: HTTP (tokenization) / router / inference / detokenization are separate processes, request state is an array of shared-memory ctypes structs, and output tokens go through a shared-memory circular queue. It has a controller for RL training integration (pause/resume generation, weight update).

## Techniques
1. **Shared-memory struct IPC**: `core/objs/shm_req_manager.py`: all processes read the same request array directly via `(Req * N).from_buffer(shm.buf)`. `out_token_circlequeue.py`: a circular queue of fixed-size (1280B) entries, only head/tail.
2. **Separating pre- and post-processing processes**: the router notifies the detokenization process through zmq PUSH, and detokenization uses `detokenization/decode.py` decode_token.
3. **Radix cache and chunked-prefill queue**: `router/dynamic_prompt/radix_cache.py`, `req_queue/chunked_prefill/impl.py`.
4. **RL controller**: `httpserver/rl_controller.py`: pause_generation / continue_generation, stopping after a snapshot of waiting requests.

## Use in training
- Large arrays between environment, trainer and logging processes go in shared-memory structs, with only indices in queues. Tokenization and scoring stay outside the GPU process.

## Sources
- https://github.com/ModelTC/LightLLM/blob/9689562ef3489972ccc941f5aae38c241b546d07/lightllm/server/core/objs/shm_req_manager.py
- https://github.com/ModelTC/LightLLM/blob/9689562ef3489972ccc941f5aae38c241b546d07/lightllm/server/core/objs/out_token_circlequeue.py
- https://github.com/ModelTC/LightLLM/blob/9689562ef3489972ccc941f5aae38c241b546d07/lightllm/server/router/manager.py
- https://github.com/ModelTC/LightLLM/blob/9689562ef3489972ccc941f5aae38c241b546d07/lightllm/server/detokenization/decode.py
- https://github.com/ModelTC/LightLLM/blob/9689562ef3489972ccc941f5aae38c241b546d07/lightllm/server/httpserver/rl_controller.py
