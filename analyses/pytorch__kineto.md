# pytorch/kineto (libkineto)

## 개요
`torch.profiler`의 GPU 타임라인 수집기. CUPTI(NVIDIA)·rocprof(AMD)·XPUPTI(Intel) 활동 레코드를 받아 CPU 연산자와 이어 Chrome 트레이스 JSON으로 출력. 2026-09-24 동결, PyTorch 본체로 이전 중.

## 속도 주장
없음.

## 기법
### 비동기 활동 버퍼 (`async-activity-buffer-tracing`)
`CuptiActivityApi.cpp`: `kBufSize = 4MB`(CUPTI 권장 1–10MB), 최대 버퍼 수 = 1 + 128MB/4MB. CUPTI가 `bufferRequested`로 버퍼를 달라 하면 unique_ptr로 주고, `bufferCompleted`에서 ready 맵으로 옮김. 스텝 경로에서 동기 기록이 없다. `CONCURRENT_KERNEL` 종류를 써서 커널 직렬화를 피함. 장치 쪽 버퍼 3.2MB×풀 20개(`kDefaultCuptiDeviceBufferSize`).
### 워밍업 + 짧은 활성 창 (`profiler-warmup-active-window`)
기본 워밍업 5 s, 활성 500 ms, 이터 기준(`ACTIVITIES_WARMUP_ITERATIONS`, `PROFILE_START_ITERATION_ROUNDUP`)도 지원 — 랭크들이 같은 이터 경계에서 시작.
### 원격 촉발 (`on-demand-trace-trigger`)
ConfigLoader가 5 s마다 설정을 읽어 실행 중 작업에 추적 시작(dynolog 연동).
### correlation 연결 (`cpu-gpu-correlation-linking`)
런치 API의 correlation id와 외부 correlation(PyTorch 연산자 id)로 GPU 커널을 연산자에 귀속, 스트림별 span 계산. 깨진 GPU 타임스탬프 필터.

## 검증
libkineto/test 단위 테스트.

## 반면교사
긴 창 → 128MB 초과로 뒤가 잘림. 비동시 KERNEL 종류 사용 시 측정 대상이 바뀜.

## 출처
- https://github.com/pytorch/kineto/blob/ae1f4eb2db483b0e31952566d6b834f339501dcf/libkineto/src/CuptiActivityApi.cpp
- https://github.com/pytorch/kineto/blob/ae1f4eb2db483b0e31952566d6b834f339501dcf/libkineto/src/Config.cpp
- https://github.com/pytorch/kineto/blob/ae1f4eb2db483b0e31952566d6b834f339501dcf/libkineto/src/GenericActivityProfiler.cpp
