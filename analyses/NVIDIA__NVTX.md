# NVIDIA/NVTX

## 개요
Nsight Systems·Compute 등이 읽는 범위/마크 계측 API(헤더 전용 C, C++ RAII 래퍼, 파이썬 바인딩). 도구가 `NVTX_INJECTION64_PATH`로 주입 라이브러리를 꽂아야만 실제 기록.

## 기법
- `null-injection-zero-cost-annotation`: `nvtxGlobals`의 함수 포인터는 처음 init 함수 → `nvtxInitOnce`가 CAS로 1회 초기화, 주입 없으면 NULL. 이후 호출은 포인터 NULL 검사만. 포인터 읽기는 장벽 없음(의도된 무해한 경쟁).
- `registered-string-handles`: `registered_string::get<tag>()`, `domain::get<tag>()`, `scoped_range`.

## 학습에 쓰는 법
`torch.cuda.nvtx.range_push("env_step")` 등을 상시로 넣어 두고 `nsys profile`로만 수집. 범위 이름은 고정 문자열.

## 출처
- https://github.com/NVIDIA/NVTX/blob/aeda87dd3a913acce29407b6555ddebff98a9e53/c/include/nvtx3/nvtxDetail/nvtxImplCore.h
- https://github.com/NVIDIA/NVTX/blob/aeda87dd3a913acce29407b6555ddebff98a9e53/c/include/nvtx3/nvtxDetail/nvtxInit.h
- https://github.com/NVIDIA/NVTX/blob/aeda87dd3a913acce29407b6555ddebff98a9e53/c/include/nvtx3/nvtx3.hpp
