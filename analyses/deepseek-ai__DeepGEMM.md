# deepseek-ai/DeepGEMM 분석

## 개요
DeepSeek-V3 학습·추론용 FP8/FP4/BF16 GEMM 및 MoE 그룹 GEMM. CUTLASS/CuTe 개념을 빌리되 템플릿 의존을 줄인 가벼운 코드베이스로, 모든 커널을 런타임 JIT(DeepJIT) 로 컴파일한다. 읽은 커밋 `09e7d8e`.

## 속도 주장
| 주장 | 출처 | 조건 |
|---|---|---|
| 최대 1550 TFLOPS | README.md (2025.04.18) | H800, FP8, 형상 미기재 |
| 전문가 튜닝 라이브러리와 같거나 능가 | README.md | 정성 |

## 기법
1. **세밀 블록 스케일 FP8** (`impls/sm90_fp8_gemm_1d2d.cuh`) — A 1x128, B 128x128 스케일. 스케일도 TMA 로 같은 full 배리어에 적재(`arrive_and_expect_tx` 바이트에 포함).
2. **FP32 승격 누산** — wgmma FP8 누산을 K 블록마다 끝내고(`warpgroup_wait<0>`) CUDA 코어에서 `scale_a*scale_b` 를 곱해 `final_accum` 레지스터에 더한다.
   ```cpp
   WGMMA::wgmma(a_desc, b_desc, accum, k);
   ptx::warpgroup_wait<0>();
   shifted_accum[i*4+0] += (predicate ? scale_0_0 : scale_0_1) * accum[i*4+0];
   ```
3. **레지스터 재할당** — TMA 40, 수학 248(128스레드)/232.
4. **mbarrier 링** — full(도착 1)/empty(멀티캐스트 CTA×수학 워프) 배리어, 단 수 = (232448 - 고정분)/단당 크기, 최대 16, 최소 3(작은 타일 4).
5. **해석적 비용 모델** (`heuristics/sm90.hpp::get_layout_info`) — 후보마다 L1/L2 이동 바이트 / 대역폭(B/cycle) → max(L1,L2) / 웨이브 효율. 1웨이브면 멀티캐스트 금지. 측정 없이 즉시 선택.
   ```cpp
   float wave_efficiency = float(num_blocks) / (num_waves * desc.num_sms);
   int64_t num_cycles = std::max(num_l1_cycles, num_l2_cycles) / wave_efficiency;
   ```
6. **런타임 JIT** — 형상·블록을 상수로 박아 컴파일, 설치 시 CUDA 컴파일 불필요. NVCC 12.9 부터 FFMA 인터리빙을 컴파일러가 하므로 과거 SASS 후처리 제거.
7. **M 축 그룹 MoE GEMM** — N·K 고정, 토큰 구간을 블록 정렬로 이어 붙인 contiguous 레이아웃 / 디코딩용 masked 레이아웃.

## 검증·측정
`tests/` 에서 torch 참조와 비교 + TFLOPS·GB/s 출력.

## 반면교사
- FP8 캐스팅·전치를 별도 연산으로 두면 느림(README 가 앞 커널에 융합하라고 권고).
- 아키텍처마다 스케일 형식이 달라(FP32 vs UE8M0 패킹) 코드 공유 시 주의.

## 학습에 쓰는 법
FP8 학습 시 블록 스케일 + 주기적 FP32 승격, 형상 변동이 큰 GEMM 은 해석 모델로 구성 선택, 고정 차원은 JIT 상수화.

## 출처
- https://github.com/deepseek-ai/DeepGEMM/blob/09e7d8e7edfb12b84042526bff814844b2c1dbbf/README.md
- https://github.com/deepseek-ai/DeepGEMM/blob/09e7d8e7edfb12b84042526bff814844b2c1dbbf/deep_gemm/include/deep_gemm/impls/sm90_fp8_gemm_1d2d.cuh
- https://github.com/deepseek-ai/DeepGEMM/blob/09e7d8e7edfb12b84042526bff814844b2c1dbbf/csrc/jit_kernels/heuristics/sm90.hpp
- https://github.com/deepseek-ai/DeepGEMM/blob/09e7d8e7edfb12b84042526bff814844b2c1dbbf/csrc/jit_kernels/heuristics/common.hpp
- https://github.com/deepseek-ai/DeepGEMM/blob/09e7d8e7edfb12b84042526bff814844b2c1dbbf/csrc/runtime/jit.hpp
