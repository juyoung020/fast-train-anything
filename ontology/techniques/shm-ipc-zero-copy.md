# 다중 프로세스 워커 결과 배열을 공유 메모리에 써서 이름만 큐로 넘김(pickle 복사 제거) (`shm-ipc-zero-copy`)

- 분류: `preprocessing-reduction`
- 병목: `memory-roundtrip`, `serialization`
- 사용 저장소: 1개

## 사례

### [google/grain](../../analyses/google__grain.md)

- 근거: [grain/_src/python/dataset/transformations/process_prefetch.py · shared_memory_array.copy_to_shm / enable_shared_memory_output](https://github.com/google/grain/blob/755f33b89d3138132e11642a4a192fbf587c8f08/grain/_src/python/dataset/transformations/process_prefetch.py)
- 학습에 쓰는 법: 다중 프로세스 env 의 관측 배열은 공유 메모리 링 버퍼로 넘기고 큐에는 인덱스만
- 함정: 작은 배열은 min_shm_size 아래면 일반 전달(공유메모리 생성 비용이 더 큼)
- 함정: 큐를 비울 때 unlink 를 잊으면 /dev/shm 누수

```
if isinstance(ds, base.SupportsSharedMemoryOutput):
  ds.enable_shared_memory_output()
...
element = shared_memory_array.copy_to_shm(element, min_size=min_shm_size)
```

