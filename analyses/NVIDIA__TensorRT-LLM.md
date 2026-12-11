# NVIDIA/TensorRT-LLM — NVIDIA 공식 LLM 추론

## 개요
PyTorch 백엔드(`tensorrt_llm/_torch`)와 C++ 런타임·커널(`cpp/`)로 구성. 레지스터 수준 요령이 가장 짙은 곳은 디코드 어텐션 XQA(`cpp/kernels/xqa`), 통신 융합 커널(`communicationKernels`), CUTLASS 설정 휴리스틱이다.

## 속도 주장
이 커밋에서 확인한 고정 수치 주장 없음.

## 기법
### 1. XQA 디코드 어텐션
- **GQA 헤드 묶음 = MMA M 축**: `defines.h` HEAD_GRP_SIZE(기본 8), `mha_sm90.cu` 의 ctaNbQHeads = roundUp(headGrpSize*beamWidth, 64) → K/V 를 한 번 읽어 8개 Q 헤드에 쓰고, 행렬-벡터를 GMMA 행렬곱으로 바꾼다. Q 길이가 작은 투기 디코딩은 SWAP AB(토큰을 M 축으로, 8 단위 반올림).
- **워프그룹 전문화**: `__launch_bounds__(128*3, ...)`, warpIdx.z==0 은 QK GMMA+softmax, 1 은 PV GMMA, 2 는 Q/K/V 적재 워프(TMA). 레지스터 예산·occupancy 를 `headElems*ctaNbQHeads <= 128*16 ? 3 : 2` 로 조정.
- **멀티블록**: nbSubSeq 개 CTA 가 KV 를 나눠 처리 후 병합. 최소 타일 수 문턱(코드에 "need tuning").
- **PDL**: ENABLE_PDL 기본 2(aggressive), preExit()/acqBulk().
- KV 캐시 형식: 연속/페이지(TOKENS_PER_PAGE 16~128), vLLM/SGLang 호환 레이아웃(PAGED_KV_CACHE_LAYOUT=1), 캐시 원소 fp16/int8/fp8.
- 옛 MMHA: K 캐시 [B,H,Dh/x,L,x] (x = 16B 원소 수) → 스레드당 16B 벡터 적재.

### 2. Lamport all-reduce 융합
```cpp
int data_offset = flag_value % 3;  int clear_offset = (flag_value + 2) % 3;
float4 clear_vec = get_neg_zero();   // 받는 버퍼를 -0.0 으로 청소
cudaGridDependencySynchronize();     // PDL
... done &= !is_neg_zero(vals[r]);   // 데이터가 도착했는지 값 자체로 판정
```
- 플래그·배리어 왕복 없이 one-shot. 토큰 ≤ kOneShotMaxToken 이면 one-shot, 아니면 two-shot. 잔차·RMSNorm·FP8/FP4 양자화를 같은 커널 에필로그에.

### 3. 웨이브 양자화 점수
`cutlass_heuristic.cpp` estimate_best_config_from_occupancies: score = ceil(waves) - waves(소수) → 마지막 웨이브 유휴 비율. slack 0.1 내에서 웨이브 수가 적은 쪽, 동률이면 깊은 stage·작은 split-k. n ≥ SM*256 이면 split-k 금지.

### 4. In-flight 배칭
`capacityScheduler.cpp`: MaxUtilization(KV 부족 시 마지막 시작 요청 pause), GuaranteedNoEvict, Static.

## 검증·측정
- XQA gtest + Eigen 참조(RefChecker.cuh). XQA_ZERO_FILL=1 은 측정에 영향 있음(README).

## 반면교사
- 0 입력으로 성능 측정 → 실제와 다를 수 있음.

## 출처
- https://github.com/NVIDIA/TensorRT-LLM/blob/3429d018f7e6bd4f2c0935984b2e85dc238a7133/cpp/kernels/xqa/defines.h
- https://github.com/NVIDIA/TensorRT-LLM/blob/3429d018f7e6bd4f2c0935984b2e85dc238a7133/cpp/kernels/xqa/mha_sm90.cu
- https://github.com/NVIDIA/TensorRT-LLM/blob/3429d018f7e6bd4f2c0935984b2e85dc238a7133/cpp/kernels/xqa/README.md
- https://github.com/NVIDIA/TensorRT-LLM/blob/3429d018f7e6bd4f2c0935984b2e85dc238a7133/cpp/tensorrt_llm/kernels/decoderMaskedMultiheadAttention/mmha_notes.md
- https://github.com/NVIDIA/TensorRT-LLM/blob/3429d018f7e6bd4f2c0935984b2e85dc238a7133/cpp/tensorrt_llm/kernels/communicationKernels/allReduceFusionKernels.cu
- https://github.com/NVIDIA/TensorRT-LLM/blob/3429d018f7e6bd4f2c0935984b2e85dc238a7133/cpp/tensorrt_llm/kernels/cutlass_kernels/cutlass_heuristic.cpp
- https://github.com/NVIDIA/TensorRT-LLM/blob/3429d018f7e6bd4f2c0935984b2e85dc238a7133/cpp/tensorrt_llm/batch_manager/capacityScheduler.cpp
