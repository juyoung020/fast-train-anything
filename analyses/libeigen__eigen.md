# libeigen/eigen (gitlab)

## 개요
헤더 전용 선형대수. 큰 곱은 GotoBLAS 방식 GEBP: 패킹 → 블록-패널 마이크로커널. 작은 원소별 식은 식 템플릿으로 융합.

## 속도 주장
없음(저장소 내 공식 수치 없음).

## 기법
### 캐시 크기 기반 블록 (`cache-size-tile-selection`)
`GeneralBlockPanelKernel.h` `evaluateProductBlockingSizesHeuristic`:
- kc: L1 에 lhs mr×kc + rhs kc×nr + 결과 mr×nr 이 들어가게, k_peeling(8) 배수.
- 마지막 블록이 작게 남지 않게 sweep 수 유지하며 균등화.
- AVX-512 에서 `l1*=4` 부풀림이 넘쳐 실제 L1 의 85 % 로 재계산.
- nc: L2×1.5 또는 코어당 L3 몫 중 큰 값 — 서버 L3 전체에 맞추면 다른 코어를 밀어냄.

### 마이크로 스텝 + 이중 누산기 (`register-blocked-microkernel`)
```cpp
auto* odd_acc = use_double_accum ? D : C;
EIGEN_GEBP_DO_STEP(0, C); EIGEN_GEBP_DO_STEP(1, odd_acc); ...
```

### 빈 asm 으로 레지스터 고정 (`inline-asm-register-pin`)
```cpp
__asm__("" : "+x"(ACC[0]), ..., "+x"(ACC[7]));   // GCC SSE
__asm__("" : "+w,m"(A[0]), "+w,m"(A[1]), "+w,m"(A[2]));   // NEON
```
코드는 아무것도 안 하지만 컴파일러가 값을 레지스터에 두게 강제해 spill 을 없앤다. 컴파일러·버전 조건부.

### prefetch 고정 거리 (`software-prefetch-distance`)
`prefetch(blA + (MrPackets*KVAL + 16)*LhsProgress)`, Arm/MIPS 에서만 rhs 도.

### 식 템플릿 (`expression-template-lazy-eval`)
`CoreEvaluators.h`, `AssignEvaluator.h`. 곱은 `noalias()` 로 임시 제거.

## 검증
`test/product_large.cpp` 등.

## 반면교사
L1 부풀림 과다 → 재보정. `auto` 로 식 보관 → 댕글링.

## 출처
- https://gitlab.com/libeigen/eigen/-/blob/4ac692e5408be98af64a5944f2ef45ad60d421f3/Eigen/src/Core/products/GeneralBlockPanelKernel.h
