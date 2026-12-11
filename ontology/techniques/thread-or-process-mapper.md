# 변환 함수 병렬을 thread/process 중 선택 — GIL 을 푸는 연산(디코딩·torch)·자유 스레드 파이썬이면 스레드로 직렬화 비용 제거 (`thread-or-process-mapper`)

- 분류: `thread-sync-reduction`
- 병목: `preprocessing-cost`, `python-overhead`, `serialization`
- 사용 저장소: 1개

## 사례

### [meta-pytorch/data](../../analyses/meta-pytorch__data.md)

- 근거: [torchdata/nodes/map.py · _ParallelMapperIter (method Literal thread/process)](https://github.com/meta-pytorch/data/blob/a0266d0646083cad2a2e7ed101f3a0ec4d4c53a9/torchdata/nodes/map.py)
- 학습에 쓰는 법: 관측 디코딩·증강이 numpy/torch 처럼 GIL 을 푸는 연산이면 프로세스 대신 스레드 워커로 pickle 비용 제거
- 함정: 순수 파이썬 연산은 GIL 때문에 스레드로 빨라지지 않음(프로세스 선택)

```
self._in_q = queue.Queue() if method == "thread" else mp_context.Queue()
self._max_tasks = 2 * self.num_workers if max_concurrent is None else max_concurrent
self._sem = threading.BoundedSemaphore(value=self._max_tasks)
```

