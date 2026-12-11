# tile-ai/tilelang 분석

## 개요
TVM 기반 타일 DSL. 파이프라인·스위즐·MMA 선택·레이아웃 추론을 컴파일러가 맡아 커널을 짧게 쓴다. 읽은 커밋 `b24128c`.

## 속도 주장
| 주장 | 출처 |
|---|---|
| DeepSeek V3.2 top-k 선택기 메모리 접근 개선으로 약 1.9배 | README.md |
| GEMM FP16 이 4개 GPU 에서 벤더 라이브러리 수준(그림) | README.md |

## 기법
1. **T.Pipelined** 다단 비동기 복사 (examples/gemm/example_gemm.py)
2. **T.use_swizzle(panel_size=10)** L2 래스터화
3. **exp2 + log2e 미리 곱한 스케일** 온라인 softmax
4. **TMA 축소 원자 덧셈**으로 dQ/dK/dV 타일 누적 (example_gqa_bwd_tma_reduce.py) — 원소별 atomicAdd 경합 제거
5. 병렬 자동 튜닝, JIT 형상 특수화

## 검증
예제마다 test_example_* 로 기준 구현과 비교.

## 출처
- https://github.com/tile-ai/tilelang/blob/b24128c1e862baee0cfc6556d46c814cd16cd9f6/examples/gemm/example_gemm.py
- https://github.com/tile-ai/tilelang/blob/b24128c1e862baee0cfc6556d46c814cd16cd9f6/examples/gemm/example_gemm_advanced_autotune.py
- https://github.com/tile-ai/tilelang/blob/b24128c1e862baee0cfc6556d46c814cd16cd9f6/examples/flash_attention/example_mha_fwd_bshd.py
- https://github.com/tile-ai/tilelang/blob/b24128c1e862baee0cfc6556d46c814cd16cd9f6/examples/flash_attention/example_gqa_bwd_tma_reduce.py
- https://github.com/tile-ai/tilelang/blob/b24128c1e862baee0cfc6556d46c814cd16cd9f6/README.md
