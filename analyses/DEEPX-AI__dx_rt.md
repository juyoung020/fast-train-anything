# DEEPX-AI/dx_rt 분석

## 개요
DEEPX NPU 런타임(DX-RT) C++ 소스 + 예제. 서비스 데몬(dxrt_service)이 여러 프로세스의 요청을 스케줄. 커밋 `9b815ef`.

## 기법
1. **비동기 제출 + 콜백 + bufferCount** (`inference_engine.h`, `inference_option.h`, `examples/cpp/run_async_model_bufcount`).
2. **NPU 코어 바인딩** — BOUND_OPTION 7가지, 장치 목록.
3. **지연 분해** — latency / NPU 시간 / 큐 대기, 평균·표준편차.
4. **useORT** — NPU 미지원 연산을 ORT CPU 작업으로.

## 반면교사
- CircularBuffer 연산마다 mutex(추정 경합).

## 학습에 쓰는 법
보드 추론은 RunAsync + 콜백 + 충분한 bufferCount, 콜백에선 큐에 넣기만. 모델별 코어 고정. 시간은 세 갈래로 기록.

## 출처
- https://github.com/DEEPX-AI/dx_rt/blob/9b815efa31c1f81440e7ee3c79ba85a5bd28ca1a/lib/include/dxrt/inference_engine.h
- https://github.com/DEEPX-AI/dx_rt/blob/9b815efa31c1f81440e7ee3c79ba85a5bd28ca1a/lib/include/dxrt/inference_option.h
- https://github.com/DEEPX-AI/dx_rt/blob/9b815efa31c1f81440e7ee3c79ba85a5bd28ca1a/examples/cpp/run_async_model_bufcount/run_async_model_bufcount.cpp
- https://github.com/DEEPX-AI/dx_rt/blob/9b815efa31c1f81440e7ee3c79ba85a5bd28ca1a/lib/circular_buffer.cpp
