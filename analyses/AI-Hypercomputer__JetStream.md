# AI-Hypercomputer/JetStream
## 개요
XLA(TPU) LLM 추론 엔진. 서버 구조가 "큐로만 이어진 스레드"라 단순하면서 장치를 놀리지 않는다.
## 기법
- **prefill/generate 분리**: prefill 스레드가 KV 를 만들어 transfer 큐(용량 4, interleaved 면 1)로, generate 스레드는 빈 슬롯 큐와 짝지어 삽입 후 무조건 step. (https://github.com/AI-Hypercomputer/JetStream/blob/acd4f5ad50ed2fb38e0e5bd7defd81e34a62706c/jetstream/core/orchestrator.py)
- **GIL 경합 줄이기**: 일 없을 때 블로킹 get — 폴링하면 GIL 이 잘게 쪼개져 처리량 손실(원문 주석).
- **비동기 토큰 회수**: `sampled_tokens.copy_to_host_async()` 후 디토큰화 스레드가 한 스텝 뒤에서 처리; 끝난 슬롯에서 한 스텝 더 생성될 수 있지만 허용.
- **양방향 collective matmul**: ppermute 링으로 AG 와 matmul 겹침, 비연속 청크를 위해 rhs 재배열. (https://github.com/AI-Hypercomputer/JetStream/blob/acd4f5ad50ed2fb38e0e5bd7defd81e34a62706c/experimental/jax/inference/kernel/linear/tpu/collective_matmul.py)
## 학습에 쓰는 법
RL/RLHF 롤아웃 서버, 비동기 로깅 스레드 설계의 모범.
## 반면교사
collective-permute 기반 CM 은 GPU 에서 비효율(파일 주석).
