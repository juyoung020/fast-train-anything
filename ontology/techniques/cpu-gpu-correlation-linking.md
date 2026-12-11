# CPU 런치와 GPU 실행을 correlation id·외부 correlation으로 이어 연산자별 GPU 시간 귀속 (`cpu-gpu-correlation-linking`)

- 분류: `diagnose`
- 병목: `launch-overhead`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [pytorch/kineto](../../analyses/pytorch__kineto.md)

- 근거: [libkineto/src/GenericActivityProfiler.cpp · clientActivityTraceMap_, streamSpanMap_, correlatedCudaActivities_](https://github.com/pytorch/kineto/blob/ae1f4eb2db483b0e31952566d6b834f339501dcf/libkineto/src/GenericActivityProfiler.cpp), [libkineto/src/CuptiActivityApi.cpp · pushCorrelationID (CUPTI_ACTIVITY_KIND_EXTERNAL_CORRELATION)](https://github.com/pytorch/kineto/blob/ae1f4eb2db483b0e31952566d6b834f339501dcf/libkineto/src/CuptiActivityApi.cpp)
- 학습에 쓰는 법: 모듈 이름(record_function)으로 감싸면 '보상 계산이 GPU에서 몇 ms'를 바로 읽음
- 함정: GPU 이벤트 시각이 깨져 들어오는 경우가 있어 CPU 런치보다 이른 GPU 시작은 걸러냄
- 함정: 캡처 창 밖 이벤트(out_of_range)는 버림

