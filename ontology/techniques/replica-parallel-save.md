# 여러 장치에 복제된 샤드를 나눌 수 있는 축으로 복제본 수만큼 잘라 각 복제본이 조각 하나만 호스트로 옮겨 저장 (`replica-parallel-save`)

- 분류: `postprocessing-reduction`
- 병목: `load-imbalance`, `pcie-transfer`, `postprocessing-cost`
- 사용 저장소: 1개

## 사례

### [google/orbax](../../analyses/google__orbax.md)

- 근거: [checkpoint/orbax/checkpoint/v0/_src/serialization/replica_slices.py · calculate_replica_parallel_axis_and_local_shape / get_replica_slices](https://github.com/google/orbax/blob/08d5f342b44e6d1f874a81ad51d34ee349633da4/checkpoint/orbax/checkpoint/v0/_src/serialization/replica_slices.py)
- 학습에 쓰는 법: 데이터 병렬로 복제된 가중치 저장을 모든 GPU 가 1/N 씩 나눠 D2H·쓰기 시간을 1/N 로
- 함정: min_slice_bytes 보다 작은 조각이면 단일 복제본 저장으로 폴백(작은 I/O 다수 방지)
- 함정: pinned_host 메모리의 작은 배열은 슬라이스 시 멈춤 가능 — 1024 원소 배수·마지막 축 128 배수일 때만(임시 우회)

```
axis = next(axis_index for axis_index, axis_size in enumerate(shard_shape)
            if axis_size % replica_count == 0)
local_shape = tuple(axis_size // (replica_count if axis_index == axis else 1)
                    for axis_index, axis_size in enumerate(shard_shape))
```

