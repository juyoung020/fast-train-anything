# ZeRO-3 첫 스텝에 서브모듈 실행 순서를 기록하고 이후 스텝은 그 추적으로 파라미터 all-gather를 미리(prefetch_bucket_sz) 발행 (`trace-based-param-prefetch`)

- 분류: `async-pipelining`
- 병목: `communication`, `memory-capacity`
- 사용 저장소: 1개

다른 이름: ZeRO-3 첫 스텝에 서브모듈 실행 순서를 기록하고 이후 스텝은 그 추적으로 파라미터 all-gather를 미리(prefetch_bucket_sz) 발행, 재사용 거리 안이면 해제 보류

## 사례

### [deepspeedai/DeepSpeed](../../analyses/deepspeedai__DeepSpeed.md)

- 근거: [deepspeed/runtime/zero/partitioned_param_coordinator.py · PartitionedParameterCoordinator (ZeRoTraceMode RECORD/COMPLETE/INVALID, max_reuse_distance_in_numel, max_available_parameters_in_numel)](https://github.com/deepspeedai/DeepSpeed/blob/6f3c014ccf6c627cd5df7e959a13aeaccbc5e833/deepspeed/runtime/zero/partitioned_param_coordinator.py)
- 학습에 쓰는 법: 실행 순서가 고정된 학습 스텝은 첫 스텝 추적으로 통신을 미리 발행.
- 함정: 동적 제어 흐름으로 순서가 바뀌면 추적 무효화(INVALID) → 프리페치 없이 느려진다.

```
# Record trace of the network during a single forward+backward ...
# Use recorded network trace to optimize current forward+backward ...
# Recorded trace does not match current forward+backward or forward pass.
```

