# simd-everywhere/simde

## 개요
x86/Arm 인트린식을 다른 ISA 에서 그대로 컴파일되게 하는 헤더 전용 계층. 함수마다 네이티브 → 대상 ISA 동등 명령 → GCC 벡터 확장 → `SIMDE_VECTORIZE`(OpenMP SIMD) 스칼라 루프 순으로 고른다.

## 속도 주장
없음("네이티브면 성능 손해 없음" 이라는 정성 서술만).

## 기법
- `portable-simd-wrapper`: `simde/x86/sse.h` `simde_mm_add_ps` — `_mm_add_ps` / `vaddq_f32` / `wasm_f32x4_add` / `a_.f32 + b_.f32`.
- `isa-feature-tiered-kernels`(컴파일 시점): `SIMDE_*_NATIVE` 매크로.

## 함정
- 1:1 대응 없는 명령(movemask·셔플) 은 Arm 에서 여러 명령. 핫스팟은 네이티브로 교체해야 함(README 가 점진 이식 권장).
- native alias 사용 시 네이티브 헤더와 충돌.

## 학습에 쓰는 법
x86 전용 SIMD 코드를 Arm 노드로 옮기는 첫 단계로 빌드만 통과시키고, 프로파일 상위 함수만 NEON 으로 다시 작성.

## 검증
`test/x86/*.c`: 네이티브에서 뽑은 테스트 벡터 대조.

## 출처
- https://github.com/simd-everywhere/simde/blob/761ea13f05fb401b0ebb2c5a216b56e12de2cac1/simde/x86/sse.h
- https://github.com/simd-everywhere/simde/blob/761ea13f05fb401b0ebb2c5a216b56e12de2cac1/README.md
