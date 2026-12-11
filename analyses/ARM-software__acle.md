# ARM-software/acle — Arm C 언어 확장 명세 (Neon·SVE·SME 인트린식 정답표)

## 개요
코드가 아니라 명세. main/acle.md(약 750KB)에 기능 매크로, Neon·SVE·SME 인트린식 규칙, 프리페치, 함수 다중 버전이 있고 neon_intrinsics/advsimd.md와 tools/intrinsic_db/advsimd.csv가 Neon 인트린식 전체 표. relevance partial.

## 기법
- **software-prefetch-hints**: `__pldx(kind, level, policy, addr)`, `__pldx_range`. no-op일 수 있음.
- **sve-predicated-vla-loop**: svwhilelt/svptrue 프레디케이트로 꼬리 없는 루프, 고정 길이 SVE 타입은 선택.
- **isa-feature-tiered-kernels**: target_version/target_clones.
- **int8-dot-matmul-intrinsics**: vdot(DOTPROD), vmmla(MATMUL_INT8).
- **fma-latency-multi-accumulator**: LLVM의 Neoverse V2 스케줄 모델에서 FMLA 지연 4, V 파이프 4개, 누산기 포워딩 2 → 독립 누산기 8개 이상 필요(추정 계산).

## 학습에 쓰는 법
Grace·Graviton·라즈베리파이 같은 ARM CPU 시뮬이나 엣지 정책 추론: 기능 매크로로 dotprod/i8mm/SVE 분기, 누산기 8개 언롤, 스트리밍 데이터는 STRM 프리페치.

## 출처
- https://github.com/ARM-software/acle/blob/6060ef0ad493b55d028ef1ccb8054dbdb6c9e6b6/main/acle.md
- https://github.com/ARM-software/acle/blob/6060ef0ad493b55d028ef1ccb8054dbdb6c9e6b6/neon_intrinsics/advsimd.md
- https://github.com/ARM-software/acle/blob/6060ef0ad493b55d028ef1ccb8054dbdb6c9e6b6/main/design_documents/function-multi-versioning.md
- https://github.com/llvm/llvm-project/blob/main/llvm/lib/Target/AArch64/AArch64SchedNeoverseV2.td
