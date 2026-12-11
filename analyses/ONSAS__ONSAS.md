# ONSAS/ONSAS

## 개요
Octave/MATLAB 로 쓴 비선형 구조해석기. 트러스·공회전(co-rotational) 프레임·쉘·사면체 요소, 뉴턴-랩슨/호장법 정적해석, 뉴마크·α-HHT 동역학, 유체력(공탄성) 요소를 지원. GPU·병렬은 없고, 수치 기법(희소 조립, 연속법, complex-step)이 재료. relevance: partial.

## 속도 주장
없음.

## 기법
### 1. COO 삼중항 사전할당 조립 (triplet-then-sparse)
`src/core/assembler.m`: `nElems*24*24` 크기 인덱스·값 배열을 미리 만들고 요소마다 meshgrid 로 (I,J) 채운 뒤, 끝에서 `sparse(I,J,V)` 한 번. K·M·C 가 같은 인덱스를 공유.
- 함정: 요소 루프는 순차 인터프리터 루프 + strcmp 분기.

### 2. 다중 우변 한 번 풀이 (multi-rhs-single-factorization, 신규)
`computeDeltaU.m`: `[Δu*, Δū] = K \ [r, f]` 로 분해 공유.

### 3. 호장 연속법 (arc-length-continuation, 신규)
원통형 제약의 2차식 판별식이 음수면 호장 길이 반감(최대 10회), 예측자 부호는 이전 증분 내적 또는 det(K) 부호.

### 4. complex-step 재료 접선 (complex-step-derivative)
`src/math/complexStepConsMat.m`: h=1e-10 허수 섭동으로 dS/dE 6열.

### 5. 3중 수렴 판정 (objective-based-convergence)
`convergenceTest.m`: 상대 힘 잔차 / 상대 변위 / 반복 상한. 상한 도달도 수렴으로 처리(반면교사).

## 검증
- MOxUnit 예제 문제 변위 비교, Octave docker·MATLAB CI.

## 반면교사
- 인터프리터 요소 루프의 문자열 분기, 반복 상한=수렴 처리.

## 출처
- https://github.com/ONSAS/ONSAS/blob/20ff7941dba283810d8b9dd035e18c07a2a81d23/src/core/assembler.m
- https://github.com/ONSAS/ONSAS/blob/20ff7941dba283810d8b9dd035e18c07a2a81d23/src/core/computeDeltaU.m
- https://github.com/ONSAS/ONSAS/blob/20ff7941dba283810d8b9dd035e18c07a2a81d23/src/math/complexStepConsMat.m
- https://github.com/ONSAS/ONSAS/blob/20ff7941dba283810d8b9dd035e18c07a2a81d23/src/core/convergenceTest.m
