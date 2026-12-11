# 전용 디스패처 스레드가 세마포어(depth) 배압으로 최대 N개 샘플만 미리 적재, FIFO 로 전달, 예외는 큐로 전파 (`bounded-prefetch-pump`)

- 분류: `data-pipeline`
- 병목: `dataloader-stall`, `gpu-idle`, `memory-capacity`
- 사용 저장소: 1개

## 사례

### [NVIDIA/physicsnemo](../../analyses/NVIDIA__physicsnemo.md)

- 근거: [physicsnemo/datapipes/io_pump.py · IOPump](https://github.com/NVIDIA/physicsnemo/blob/9e5d1e171a883940ba3cd512cabbf3abf559bac1/physicsnemo/datapipes/io_pump.py)
- 학습에 쓰는 법: 메인 스레드가 커널을 띄우는 동안 I/O 를 백그라운드로 채워 GPU 가 데이터를 기다리지 않게
- 함정: 단일 소비자 전용, dispatch_fn 에서 커널 launch 하면 안 됨(메인 스레드가 launch 담당)

```
self._slots = threading.Semaphore(self._depth)
self._ready_queue: queue.Queue = queue.Queue()
# dispatch_fn 은 비블로킹·스레드 안전, 장치 커널 launch 금지
```

