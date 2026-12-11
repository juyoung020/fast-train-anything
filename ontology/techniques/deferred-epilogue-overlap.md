# 통신을 먼저 발행하고 결과가 필요한 지점에서 wait 할 때 에필로그(복사·감산)를 실행 (`deferred-epilogue-overlap`)

- 분류: `communication-overlap`
- 병목: `communication`, `host-sync`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [deepseek-ai/DeepEP](../../analyses/deepseek-ai__DeepEP.md)

- 근거: [README.md · defer_epilogue=True / async_with_compute_stream / EventOverlap](https://github.com/deepseek-ai/DeepEP/blob/091d508330867de3e77c00c2c1afda14bb6e1219/README.md), [deep_ep/include/deep_ep/impls/ep/dispatch_copy_epilogue.cuh · dispatch copy epilogue](https://github.com/deepseek-ai/DeepEP/blob/091d508330867de3e77c00c2c1afda14bb6e1219/deep_ep/include/deep_ep/impls/ep/dispatch_copy_epilogue.cuh)
- 학습에 쓰는 법: 분산 학습에서 통신 호출과 그 결과 사용 사이에 독립 계산을 끼워 넣는 형태로 코드를 배치한다
- 함정: 첫 wait 의 반환값을 보관해야 함(이후 wait 는 다시 계산하지 않음)
- 함정: do_cpu_sync=False 면 출력 용량 전체가 할당되고 일부는 유효하지 않음

