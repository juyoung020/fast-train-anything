# Tencent/ncnn 분석

## 개요
모바일·임베디드용 C++ 추론 프레임워크(의존성 없음). CPU는 ARM NEON(armv7/aarch64, asimdhp fp16, asimddp, i8mm, bf16)·x86·RISC-V·LoongArch, GPU는 Vulkan 컴퓨트 셰이더. 레이어마다 `<layer>_arm.cpp` + 데이터형별 헤더(pack4, fp16s, bf16s, int8)로 나눈 구조. 읽은 커밋 `e5cf8b5`.

## 속도 주장
| 주장 | 출처 | 비고 |
|---|---|---|
| 저장소 안 고정 수치 주장 없음(벤치 표는 장비별 사용자 제출) | benchmark/README.md | benchncnn 결과 모음 |

## 기법
1. **elempack 배치** (`docs/developer-guide/element-packing.md`, `Option::use_packing_layout`). 3차원 Mat은 채널 축을 4(fp32)·8(fp16/int8)개 묶어 한 원소로 본다. 한 번의 `vld1q_f32`가 4채널 같은 픽셀을 가져와 채널 방향 FMA가 바로 SIMD가 된다. 나머지 채널은 0 패딩.
2. **8x12 GEMM 마이크로커널** (`src/layer/arm/gemm_arm.cpp::gemm_transB_packed_tile`). aarch64에서 누산기 24개(`_sum00..._sumb1`) + A 2 + B 3 레지스터 = 29/32. B 한 벡터의 lane을 `vfmaq_laneq_f32`로 브로드캐스트해 외적형 갱신, k는 4회 손 언롤. 첫 K 타일(k==0)은 바이어스 C 브로드캐스트 형태(스칼라·행·열·전체)별로 초기화, 이후 타일은 출력 버퍼에서 이어 누산.
   ```c
   _sum00 = vfmaq_laneq_f32(_sum00, _pA0, _pB0, 0);
   _sum01 = vfmaq_laneq_f32(_sum01, _pA1, _pB0, 0);
   _sum10 = vfmaq_laneq_f32(_sum10, _pA0, _pB0, 1);
   ```
3. **L2 크기 기반 타일** (`get_optimal_tile_mnk`). tile = sqrt(L2/3/4B) → M은 8, N은 4, K는 8의 배수로 내림. K는 타일 수로 균등하게 다시 나눠 마지막 타일이 작게 남지 않게. K가 한 타일이면 L2/2/TILE_K로 M·N을 다시 키운다. B는 `#pragma omp parallel for`로 (N,K) 타일마다 미리 패킹.
4. **가중치 사전 변환** (`Convolution_arm::create_pipeline`). Winograd 변환·im2col-GEMM 순서 패킹을 로드 시 1회.
5. **합성곱 알고리즘 선택** (`Convolution_arm::forward`). 3x3 s1 d1 + 채널 8 이상이면 Winograd, 그중 채널 ≤128이면 F(6,3), 아니면 F(4,3), 그 외 F(2,3). 1x1이나 `prefer_sgemm`이면 im2col-GEMM.
6. **A53/A55 이중 발행 스케줄** (`docs/developer-guide/arm-a53-a55-dual-issue.md`). A53: 128비트 로드를 `ldr d` + `ldr x` + `ins`로 쪼개 fmla 3개마다 하나씩, fmla 4번째 사이클엔 로드 금지, 로드 없으면 nop. A55: 레지스터 포트 제약으로 대부분 이중 발행 불가, nop 불필요, 언롤로 버블 감소.
7. **인라인 어셈블리와 intrinsic 혼합 규약** (`aarch64-mix-assembly-and-intrinsic.md`). `"=w"` 제약 + `%0.4s`/`%3.s[0]` 수식자로 intrinsic 변수와 asm을 섞는다 — 레지스터 할당은 컴파일러, 스케줄은 손.
8. **Vulkan 파이프라인 캐시** (`vulkan-pipeline-cache.md`). SPIR-V와 `VkPipelineCache` blob을 한 파일로 저장, 셰이더·GPU·드라이버가 바뀌면 거부.

## 검증·측정
`tests/test_*.cpp`가 레이어별로 기준(naive) 출력과 최적화 경로를 대조. `benchncnn`으로 반복 추론 min/max/avg.

## 반면교사
- NEON 커널 작성 가이드 문서가 목차만 남아 있음 — 실제 요령은 코드와 dual-issue 문서에서 읽어야 함.
- 데이터형 × pack × 커널 크기 조합으로 헤더가 폭증(convolution_3x3_pack1to8_fp16s.h 등) — 코드 생성 대신 손 복제.

## 학습에 쓰는 법
CPU 배치 시뮬·정책 추론에서 개체 축을 float32x4로 묶고(elempack), 작은 행렬곱은 8x12 같은 고정 블록 마이크로커널로, 타일은 실행 시 L2에서 계산한다. 저가 보드는 코어 종류별 스케줄을 따로 둔다.

## 출처
- https://github.com/Tencent/ncnn/blob/e5cf8b5fc6eef88c1bd91959ca2d17f5fcc3bc8c/src/layer/arm/gemm_arm.cpp
- https://github.com/Tencent/ncnn/blob/e5cf8b5fc6eef88c1bd91959ca2d17f5fcc3bc8c/src/layer/arm/convolution_arm.cpp
- https://github.com/Tencent/ncnn/blob/e5cf8b5fc6eef88c1bd91959ca2d17f5fcc3bc8c/docs/developer-guide/element-packing.md
- https://github.com/Tencent/ncnn/blob/e5cf8b5fc6eef88c1bd91959ca2d17f5fcc3bc8c/docs/developer-guide/arm-a53-a55-dual-issue.md
- https://github.com/Tencent/ncnn/blob/e5cf8b5fc6eef88c1bd91959ca2d17f5fcc3bc8c/docs/developer-guide/aarch64-mix-assembly-and-intrinsic.md
- https://github.com/Tencent/ncnn/blob/e5cf8b5fc6eef88c1bd91959ca2d17f5fcc3bc8c/docs/developer-guide/vulkan-pipeline-cache.md
- https://github.com/Tencent/ncnn/blob/e5cf8b5fc6eef88c1bd91959ca2d17f5fcc3bc8c/src/option.h
