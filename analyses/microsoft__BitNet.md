# microsoft/BitNet

## 개요
1.58비트(삼진) LLM 공식 추론 bitnet.cpp. llama.cpp 위에 삼진 전용 CPU 커널(I2_S, TL1, TL2)과 GPU 커널을 얹었다. 삼진 가중치 모델은 학습 단계부터 BitNet b1.58 로 학습된 것 전제.

## 속도 주장
| 주장 | 출처 | 조건 |
|---|---|---|
| ARM 1.37~5.07배, 에너지 55.4~70.0% 절감 | README.md | 전정밀 대비 |
| x86 2.37~6.17배, 에너지 71.9~82.2% 절감 | README.md | |
| 100B 모델 단일 CPU 5~7 tok/s | README.md | |
| 병렬 커널 추가로 1.15~2.1배 | README.md | 이전 구현 대비 |
| 2048³ GEMM 173.2 → 93.3 ms | src/README.md | EPYC 7V13, 1스레드 |

## 기법
### 1. I2_S W2A8 (`src/ggml-bitnet-mad.cpp`)
가중치 4개/바이트. 한 번 로드한 256비트를 `srli 2/4/6` + `and 0x03` 로 4개 레지스터로 펴고, INT8 활성과 `_mm256_maddubs_epi16`. INT16 으로 32회 누적 후 `_mm256_madd_epi16(…, 1)` 로 INT32. ARM 은 `vdotq_s32`.
```cpp
xq8_2 = _mm256_srli_epi16(xq8_3, 2); xq8_3 = _mm256_and_si256(xq8_3, mask);
xq8_0 = _mm256_maddubs_epi16(xq8_0, yq8_0);
accu  = _mm256_add_epi32(_mm256_madd_epi16(accu32, one16), accu);
```

### 2. TL1/TL2 LUT (`preset_kernels/*/bitnet-lut-kernels-tl1.h`)
`lut_ctor`: 활성 묶음별 가능한 부분합(삼진 조합)을 INT8 표로(per-tensor 스케일 127/max). `tbl_impl_M_K`: 가중치 바이트의 위·아래 니블을 `vqtbl1q_s8` 인덱스로 표 조회 → `vzipq_s8` → 누적. 곱셈 없음. 모델 모양마다 `BM/BBK` 상수 박은 함수를 `utils/codegen_tl1.py` 가 생성.

### 3. 활성 병렬 vs 가중치 병렬 (`src/README.md`)
풀기(unpack) 비용을 여러 활성 행에 상각하는 활성 병렬이 배치 32+ 에서 우세, 배치 1 은 가중치 병렬이 우세. `ROW_BLOCK_SIZE/COL_BLOCK_SIZE/PARALLEL_SIZE` 를 `tune_gemm_config.py` 가 재빌드·실측으로 스윕.

### 4. GPU (`gpu/bitnet_kernels`)
`decode_i2s_to_i8s`: lop3 + `0x03030303` 마스크 + `__vsubss4(…, 0x02020202)`, `__dp4a` INT8 내적. 가중치는 `pack_weight.py` 로 미리 섞어 둠. 모양별 템플릿 인스턴스.

## 학습에 쓰는 법
- CPU 롤아웃 워커의 정책 추론을 삼진/2비트로 학습(QAT)해 두면 maddubs/sdot 로 곱하고 메모리 대역을 크게 줄일 수 있다.
- 압축 가중치 풀기 비용은 배치 축으로 상각, 타일 상수는 CPU 별 실측 스윕.

## 반면교사
기본값(활성 병렬)이 배치 1 에서는 느림 — 배치 크기별로 따로 재야 한다.

## 출처
- https://github.com/microsoft/BitNet/blob/0b341e582afbf9e1011f24744b554c96a3477eb5/src/ggml-bitnet-mad.cpp
- https://github.com/microsoft/BitNet/blob/0b341e582afbf9e1011f24744b554c96a3477eb5/preset_kernels/bitnet_b1_58-3B/bitnet-lut-kernels-tl1.h
- https://github.com/microsoft/BitNet/blob/0b341e582afbf9e1011f24744b554c96a3477eb5/src/README.md
- https://github.com/microsoft/BitNet/blob/0b341e582afbf9e1011f24744b554c96a3477eb5/gpu/bitnet_kernels/bitnet_kernels.h
- https://github.com/microsoft/BitNet/blob/0b341e582afbf9e1011f24744b554c96a3477eb5/utils/tune_gemm_config.py
