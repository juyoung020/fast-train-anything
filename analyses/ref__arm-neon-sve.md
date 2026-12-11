# 참고 문서: Arm — ACLE, Neon/SVE, Neoverse V2 최적화 가이드

출처:
- ACLE 명세: https://github.com/ARM-software/acle (기록 ARM-software__acle.yaml)
- Neoverse V2 Software Optimization Guide: https://developer.arm.com/documentation/109898/latest (JS 전용 페이지라 본문은 직접 확인 못 함)
- LLVM 스케줄 모델: llvm/lib/Target/AArch64/AArch64SchedNeoverseV2.td

## 요점
- SVE: 술어 레지스터 `whilelt` 로 벡터 길이에 무관한 루프를 만들어 꼬리 루프를 없앤다.
- 프리페치: `__pld` / `__pldx(access, level, retention, addr)` 로 L1/L2/L3와 유지 정책을 지정한다.
- int8 내적: `vdotq_s32`(SDOT), `vmmlaq_s32`(SMMLA, 2×8×2 블록). i8mm 기능이 필요하다.
- 함수 다중 버전: `__attribute__((target_version("sve2")))` 로 기능별 커널을 고른다.
- Neoverse V2(LLVM 모델 기준): 발행 폭 6, ROB 320, FMLA 지연 4, 누산기 포워딩 ReadAdvance 2, V 파이프 4개.
  - 추정: 의존 체인을 숨기려면 독립 누산기가 약 8개 이상 필요하다.

## 연결된 기법
- software-prefetch-hints, sve-predicated-vla-loop, int8-dot-matmul-intrinsics, fma-latency-multi-accumulator, isa-feature-tiered-kernels → ARM-software__acle.yaml
