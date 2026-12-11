# 컨테이너-파이썬 간 ZMQ REQ/REP 를 IPC 소켓으로, 지연 응답 상관 처리 (`zmq-ipc-req-rep-bridge`)

- 분류: `data-pipeline`
- 병목: `communication`, `serialization`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [JacopoPan/aerial-autonomy-stack](../../analyses/JacopoPan__aerial-autonomy-stack.md)

- 근거: [aas-gym/src/aas_gym/aas_env.py · AASEnv.reset](https://github.com/JacopoPan/aerial-autonomy-stack/blob/94a3edd012328f9181da41c08d5c2a3c097ca7e7/aas-gym/src/aas_gym/aas_env.py)
- 학습에 쓰는 법: 외부 시뮬레이터 프로세스와 스텝 동기 통신은 TCP 대신 IPC 소켓과 요청-응답 상관으로 오버헤드·유령 응답을 줄인다.
- 함정: 타임아웃 3회 재시도, 리셋 때만 300초로 늘림

```
self.socket.setsockopt(zmq.REQ_RELAXED, 1)
self.socket.setsockopt(zmq.REQ_CORRELATE, 1)
self.socket.connect(f"ipc://{ipc_file}")
```

