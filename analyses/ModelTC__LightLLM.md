# ModelTC/LightLLM — 다중 프로세스 파이썬 서빙

## 개요
Triton 커널 + 파이썬 서버. 특징은 서버 구조: HTTP(토큰화) / 라우터 / 추론 / 디토큰화를 프로세스로 분리하고, 요청 상태는 공유메모리 ctypes 구조체 배열, 출력 토큰은 공유메모리 원형 큐. RL 학습 연동(생성 일시정지·재개·가중치 갱신) 제어기가 있다.

## 기법
1. **공유메모리 구조체 IPC** — `core/objs/shm_req_manager.py`: `(Req * N).from_buffer(shm.buf)` 로 모든 프로세스가 같은 요청 배열을 직접 읽음. `out_token_circlequeue.py`: 고정 크기(1280B) 항목의 원형 큐, head/tail 만.
2. **전·후처리 프로세스 분리** — 라우터가 zmq PUSH 로 디토큰화 프로세스에 알림, 디토큰화는 `detokenization/decode.py` decode_token.
3. **radix 캐시·청크 프리필 큐** — `router/dynamic_prompt/radix_cache.py`, `req_queue/chunked_prefill/impl.py`.
4. **RL 제어기** — `httpserver/rl_controller.py`: pause_generation / continue_generation, 대기 요청 스냅샷 후 중단.

## 학습에 쓰는 법
- 환경·학습기·로깅 프로세스 간 큰 배열은 공유메모리 구조체, 큐엔 인덱스만. 토큰화·채점은 GPU 프로세스 밖으로.

## 출처
- https://github.com/ModelTC/LightLLM/blob/9689562ef3489972ccc941f5aae38c241b546d07/lightllm/server/core/objs/shm_req_manager.py
- https://github.com/ModelTC/LightLLM/blob/9689562ef3489972ccc941f5aae38c241b546d07/lightllm/server/core/objs/out_token_circlequeue.py
- https://github.com/ModelTC/LightLLM/blob/9689562ef3489972ccc941f5aae38c241b546d07/lightllm/server/router/manager.py
- https://github.com/ModelTC/LightLLM/blob/9689562ef3489972ccc941f5aae38c241b546d07/lightllm/server/detokenization/decode.py
- https://github.com/ModelTC/LightLLM/blob/9689562ef3489972ccc941f5aae38c241b546d07/lightllm/server/httpserver/rl_controller.py
