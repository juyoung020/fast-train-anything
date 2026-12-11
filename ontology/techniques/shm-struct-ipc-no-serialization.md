# 요청 상태를 ctypes 구조체 배열로 공유메모리에 두고 프로세스들이 from_buffer 로 직접 읽고 씀 — pickle·소켓 직렬화 제거, 소켓은 신호만 (`shm-struct-ipc-no-serialization`)

- 분류: `thread-sync-reduction`
- 병목: `preprocessing-cost`, `python-overhead`, `serialization`
- 사용 저장소: 1개

## 사례

### [ModelTC/LightLLM](../../analyses/ModelTC__LightLLM.md)

- 근거: [lightllm/server/core/objs/shm_req_manager.py · ShmReqManager.init_to_req_objs](https://github.com/ModelTC/LightLLM/blob/9689562ef3489972ccc941f5aae38c241b546d07/lightllm/server/core/objs/shm_req_manager.py), [lightllm/server/core/objs/out_token_circlequeue.py · CircularQueue, QueueItem](https://github.com/ModelTC/LightLLM/blob/9689562ef3489972ccc941f5aae38c241b546d07/lightllm/server/core/objs/out_token_circlequeue.py)
- 학습에 쓰는 법: 환경 워커·학습기·로거를 프로세스로 나눌 때 관측·보상 배열을 공유메모리 구조체로 두고 큐에는 인덱스만 보낸다
- 함정: 고정 크기 필드라 토큰 문자열이 LIGHTLLM_TOKEN_MAX_BYTES(1280) 를 넘으면 잘림(경고)
- 함정: 요청마다 원자 락(AtomicLockItem)이 필요 — 단일 생산자·단일 소비자 원형 큐는 head/tail 만으로 락 없이

```
self.reqs: List[Req] = (self.req_class * self.max_req_num).from_buffer(self.reqs_shm.buf)
...
class CircularQueue(ctypes.Structure):
    _fields_ = [("items", QueueItem * LIGHTLLM_OUT_TOKEN_QUEUE_SIZE), ("head", ctypes.c_int), ("tail", ctypes.c_int)]
```

