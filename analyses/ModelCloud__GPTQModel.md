# ModelCloud/GPTQModel

## 개요
AutoGPTQ(2025-04 보관)의 후속. 수십 가지 PTQ(GPTQ·AWQ·QQQ·VPTQ·NVFP4…)를 루퍼+프로세서 구조로 층 단위 실행, Marlin·Machete·ExLlama·AllSpark 커널 포함. 이 분석은 "보정 파이프라인 자체를 빠르게 만드는" 저수준 코드에 집중.

## 속도 주장
README 수준 수치는 기록하지 않음. 코드 주석: addmm(out=) 이 MPS 에서 1.5배.

## 기법
### 1. 융합 GPTQ 블록 커널 (`gptqmodel_ext/gptq_block/gptq_block.cu`)
CTA 1개 = 행 1개, 레인 = 열. 피벗 레인이 양자화·오차 계산 후 공유메모리 `pivot_error` 로 알리고, `__syncthreads` 뒤 나머지 열이 `value -= err*h`. eager 와 비트 동일하도록 `_rn` 내장 + `--fmad=false`, NaN 보존.

### 2. 메모리·동기화
- `_propagate_block_error`: `torch.addmm(W, E, H, alpha=-1, beta=1, out=W)` — 임시 곱 버퍼 제거.
- `_static_group_of_column`: 열마다 `.item()`(스트림 드레인) → 모듈당 `tolist()` 1회.
- `_lease_workspace`: 장치·dtype 별 버퍼 풀, 반납 시 이벤트 기록·재사용 시 `wait_event`. `record_stream` 은 수명용, 순서는 이벤트로.
- Hessian 누적은 바이트 예산 청크, FP32 스테이징 재사용, Cholesky 실패 시 감쇠 후보로 복구.

### 3. 다중 GPU 보정 (`looper/forward_executor.py`, `utils/threadx.py`)
가속기마다 직렬 작업자 1개(`submit_serial`). 층을 여러 GPU 에 복제하고 보정 배치를 나눠 순전파. 한 작업자가 실패하면 모든 future 를 드레인한 뒤 예외 전파(복제본 오염 방지).

### 4. 디스크 기반 층 출력 캐시 (`looper/input_cache.py`)
`DiskBackedLayerOutputSequence` 로 보정 중간값을 디스크로.

## 학습에 쓰는 법
- 순차 갱신 루프(열·시간 스텝)를 행/개체 병렬 + 직렬 축 커널 하나로 — 발사 수백 회 → 1회.
- 루프 안 `.item()` 제거, `out=` 누적, 이벤트 기반 버퍼 풀.
- GPU 당 스레드 1개로 다중 GPU 평가.

## 검증·측정
블록 커널 비트 동일 설계, `tests/test_threadx.py`, `scripts/benchmark_gptq_block.py`.

## 반면교사
이슈 #5720: 열마다 `.item()` 으로 스트림 드레인.

## 출처
- https://github.com/ModelCloud/GPTQModel/blob/1165802e35751d3914929233385057207e74079a/gptqmodel_ext/gptq_block/gptq_block.cu
- https://github.com/ModelCloud/GPTQModel/blob/1165802e35751d3914929233385057207e74079a/gptqmodel/quantization/gptq.py
- https://github.com/ModelCloud/GPTQModel/blob/1165802e35751d3914929233385057207e74079a/gptqmodel/looper/forward_executor.py
- https://github.com/ModelCloud/GPTQModel/blob/1165802e35751d3914929233385057207e74079a/gptqmodel/utils/threadx.py
