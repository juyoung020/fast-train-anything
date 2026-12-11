# techwinder/flow5

- 커밋 `66031cf7`, C++/Qt, GPL-3.0, 별 258. xflr5 v7 — 3D 패널법·VLM·LLT.
- relevance: partial — 선형 공력의 단위해 중첩, 정밀도 전환, 블록 스레드.

## 속도 주장
없음.

## 기법
### 1. 단위 우변 중첩 (`unit-rhs-superposition`, `factor-apply-split`)
```cpp
RHS[i]  = VInf.x  * m_uRHS[i] + VInf.y *m_vRHS[i] + VInf.z *m_wRHS[i];
RHS[i] += Omega.x * m_pRHS[i] + Omega.y*m_qRHS[i] + Omega.z*m_rRHS[i];
```
- `PlaneTask::loop`가 `LUfactorize` 한 번 후 받음각 루프에서 back-substitution/결합만.

### 2. 행렬 정밀도 전환 (`switchable-matrix-precision`)
- `s_bDoublePrecision` → `m_aijd`(dgetrf) 또는 `m_aijf`(sgetrf). FP32는 우변을 float로 복사·복원(반복 개선 없음).

### 3. 블록 스레드 (`block-thread-split`)
- `makeUnitRHSVectors`, `makeRHS`, `makeWakeContribution`: 블록당 `std::thread`, join, 부분합. BLAS 스레드 수 별도 설정.

### 4. 거울 평가 (`symmetry-in-kernel`)
- 지면 효과: 대칭 패널 대신 거울 평가점.

## 검증
- GUI 테스트 대화상자(`flow5-app/test/tests/*`). 자동 CI 수치 테스트 없음.

## 반면교사
- 호출마다 스레드 생성·join.

## 출처
- https://github.com/techwinder/flow5/blob/66031cf70c57454f56dd2be7add6d682f87eedd1/flow5-lib/analysis3d/panelanalysis.cpp
- https://github.com/techwinder/flow5/blob/66031cf70c57454f56dd2be7add6d682f87eedd1/flow5-lib/analysis3d/p3analysis.cpp
- https://github.com/techwinder/flow5/blob/66031cf70c57454f56dd2be7add6d682f87eedd1/flow5-lib/analysis3d/planetask.cpp
- https://github.com/techwinder/flow5/blob/66031cf70c57454f56dd2be7add6d682f87eedd1/flow5-lib/api/panelprecision.h
