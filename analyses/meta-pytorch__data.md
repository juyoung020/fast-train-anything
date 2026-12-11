# meta-pytorch/data (torchdata nodes) 분석

커밋 a0266d0646083cad2a2e7ed101f3a0ec4d4c53a9 · relevance partial

## 개요
DataLoader 를 조합형 노드(Mapper·Batcher·PinMemory·Prefetcher·Loader)로 대체.

## 기법 (스레드·동기화 줄이기 관점)
- **thread/process 선택 (thread-or-process-mapper)**: GIL 푸는 연산·free-threaded 파이썬이면 스레드 → pickle 0.
- **세마포어 상한 (bounded-inflight-semaphore)**: 기본 2 x 워커.
- **순서 무관 출력 (unordered-output-option)**: in_order=False 로 꼬리 지연 제거. True 면 `_sort_worker` 가 dict 버퍼로 순서 복원.
- **pin 스레드 1 코어 (pin-memory-single-thread)**: `torch.set_num_threads(1)`.
- **재개 상태 (checkpointable-loader-state)**: 노드 스냅샷.

## 출처
- https://github.com/meta-pytorch/data/blob/a0266d0646083cad2a2e7ed101f3a0ec4d4c53a9/torchdata/nodes/map.py
- https://github.com/meta-pytorch/data/blob/a0266d0646083cad2a2e7ed101f3a0ec4d4c53a9/torchdata/nodes/pin_memory.py
