# Vahe1994/AQLM

## 개요
가산 양자화(AQ)로 LLM 을 1~2비트로 압축하는 AQLM 과 PV-tuning(NeurIPS 2024 oral). 가중치 8개 묶음을 코드북 M개의 항목 합으로 표현(예: 1x16 = 코드북 1개·16비트 코드 → 가중치당 2비트). 추론 라이브러리 `aqlm` 은 코드북 모양별 CUDA/Triton/Numba 커널 자동 선택.

## 속도 주장
| 주장 | 출처 |
|---|---|
| CUDA Graph 로 3배 | README.md (노트북) |
| ld.cg 로 L1 우회 > 2배 | cuda_kernel.cu 주석 |

## 기법
### 1. 가산 코드북 + 빔서치 (`src/aq.py`, `beam_search_xtx.py`)
k-means 초기화 후 코드를 빔서치로 갱신, 목적은 가중치 MSE 또는 ‖(W−Ŵ)X‖² (XᵀX 가중).

### 2. CUDA 커널 (`cuda_kernel.cu`)
- `Code1x16MatVec`: 코드북 65536항목은 공유메모리에 안 들어가 전역에서 `ld.cg.global.v4.u32`(L1 우회)로 128비트씩 읽음. 입력 B 는 공유메모리에 +1 패딩, `__hfma2` 누적 후 워프 셔플 축소.
- `Code2x8MatVec`: 코드북 256x2 를 공유메모리에 **레인별 회전 복제 8벌** — `sh_code[8*i + (j+lane)%8] = dec` — 무작위 인덱스 조회가 서로 다른 뱅크로.
- `*_Dequant` 판: 배치가 크면 역양자화 후 cuBLAS.

### 3. 커널 선택 (`kernel_selector.py`)
(코드북 수, 크기, 그룹, 학습 여부) 튜플로 커널 결정. 배치 크기에 따라 matvec ↔ dequant+matmul 런타임 전환.

### 4. CPU LUT (`numba_kernel.py`)
입력 묶음과 모든 코드북 항목의 내적 표를 먼저 계산, 출력은 표 조회 합. `numba.njit(parallel=True)` + `prange`.

### 5. PV-tuning (`src/pv_optimizer.py`)
파라미터를 양자화 가중치·코드북/스케일·비양자화로 역할 구분. 연속은 Adam, 이산 코드는 갱신된 역양자화 가중치에 가깝게 빔서치 재할당. delta_decay 로 STE 와 혼합.

## 학습에 쓰는 법
- 작은 테이블 무작위 조회(보간표, 이산 행동 임베딩)를 GPU 에서 할 때 복제·회전 배치로 뱅크 충돌 제거.
- 롤아웃(작은 배치)/업데이트(큰 배치) 경로 분리.
- 이산 변수 최적화의 연속·이산 교대 틀.

## 반면교사
1x16 은 정확도는 좋지만 코드북이 캐시에 안 들어가 QuIP# 대비 2배 이상 느림(QuIP# README 표).

## 출처
- https://github.com/Vahe1994/AQLM/blob/e79a896ed6656fe4ed06193d42d004e7d0bbdbb2/inference_lib/src/aqlm/inference_kernels/cuda_kernel.cu
- https://github.com/Vahe1994/AQLM/blob/e79a896ed6656fe4ed06193d42d004e7d0bbdbb2/inference_lib/src/aqlm/inference_kernels/kernel_selector.py
- https://github.com/Vahe1994/AQLM/blob/e79a896ed6656fe4ed06193d42d004e7d0bbdbb2/inference_lib/src/aqlm/inference_kernels/numba_kernel.py
- https://github.com/Vahe1994/AQLM/blob/e79a896ed6656fe4ed06193d42d004e7d0bbdbb2/src/pv_optimizer.py
