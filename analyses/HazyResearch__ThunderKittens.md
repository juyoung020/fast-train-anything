# HazyResearch/ThunderKittens 분석

## 개요
CUDA 안에 박힌 타일 프리미티브 라이브러리. 레지스터 타일 `rt`, 공유 타일 `st`(스위즐 자동), 전역 레이아웃 `gl`, TMA·wgmma·tcgen05·세마포어를 짧은 함수로. "GPU 는 작은 타일을 원한다" 는 철학. 읽은 커밋 `67845f5`.

## 속도 주장 (educational_b200/README.md, 4096³ BF16)
| 단계 | 내용 | TFLOPs |
|---|---|---|
| 01/02 | 단순 루프 FP32/BF16 | 6 |
| 03 | 공유메모리 | 11 |
| 04 | WMMA | 26 |
| 05 | TMA + WMMA | 55 |
| 06 | tcgen05 + TMA | 293 |
| 07 | 워프 특화(TMA 로더 + MMA 발행) | 731 |
| 08 | 에필로그 파이프라인 | 1050 |
| 09 | 2-CTA 클러스터 | 1285 |
| 완성판 bf16_b200 | | 1540 |

## 기법
1. **워프 특화 + 세마포어 링** (`kernels/attention/mha_h100/mha_h100.cu`) — 생산자 1 + 소비자 3 워프그룹. `k_smem_arrived`/`compute_done` 세마포어와 위상 비트 `(idx/stages)%2`.
2. **레지스터 재할당** — 생산자 32, 소비자 160.
3. **타일 연산 어텐션** — `row_max → mul(log2e*scale) → sub_row → exp2 → mul_row → mma_AB`.
4. **st 스위즐** — 열 바이트에 따라 32/64/128B.
5. **에필로그 파이프라인** (level_08) — 731→1050.
6. **2-CTA 클러스터** (level_09) — 1050→1285.

## 검증·측정
런처가 호스트 참조와 비교, 폴더별 make run 이 TFLOPs 출력, cuBLAS(Lt) 기준선 커널 동봉.

## 반면교사
- BF16 을 CUDA 코어로 직접 계산하면 FP32 보다 느림.

## 학습에 쓰는 법
단계별 수치가 "무엇이 큰 이득인가" 우선순위를 보여 줌: 텐서코어 명령(×5) > 워프 특화(×2.5) > 에필로그 겹치기(×1.4) > 클러스터(×1.2).

## 출처
- https://github.com/HazyResearch/ThunderKittens/blob/67845f5fa48d05343dbbc1ba1403f11061f08d2d/kernels/attention/mha_h100/mha_h100.cu
- https://github.com/HazyResearch/ThunderKittens/blob/67845f5fa48d05343dbbc1ba1403f11061f08d2d/kernels/gemm/educational_b200/README.md
- https://github.com/HazyResearch/ThunderKittens/blob/67845f5fa48d05343dbbc1ba1403f11061f08d2d/kernels/gemm/educational_h100/README.md
- https://github.com/HazyResearch/ThunderKittens/blob/67845f5fa48d05343dbbc1ba1403f11061f08d2d/include/types/shared/st.cuh
