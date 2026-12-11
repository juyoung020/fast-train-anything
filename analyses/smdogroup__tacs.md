# smdogroup/tacs 분석 (relevance: partial)

## 개요
복합재 구조 병렬 FEM + adjoint 기울기(C++/MPI, Python 래퍼). 커밋 `3bd1f4d`. 속도 주장 없음.

## 기법
1. **블록 크기별 언롤 커널** `src/bpmat/BCSRMatFact{1..8}.cpp`, `BCSRMatMult*.cpp` — 3x3 블록 곱을 스칼라 9개로 풀어 레지스터 상주.
2. **동적 작업 큐 스레드** `src/TACSAssembler_thread.cpp::schedPthreadJob` — 뮤텍스 카운터로 요소 하나씩, 스레드별 버퍼 사전 할당. 단 전역 더하기가 뮤텍스(반면교사).
3. **복소 스텝 검증** `src/TacsComplexStep.h` — `TacsScalar=complex` 빌드, atan 등 재정의.
4. **행렬 없는 연산자** `src/TACSMatrixFreeMat.h`.
5. **재번호(AMD/ND/RCM)** `src/TACSAssembler.cpp`, **Schur 보수 병렬 풀이·다중격자** `TACSSchurMat`, `TACSMg`.

## 학습에 쓰는 법
작은 고정 크기 행렬 커널 특화, 복소 스텝으로 미분 가능 시뮬 검증, CPU 환경 수집 큐 분배.

## 출처
- https://github.com/smdogroup/tacs/blob/3bd1f4dfc415aec3e58a2dec3d48219cb393635c/src/bpmat/BCSRMatFact3.cpp
- https://github.com/smdogroup/tacs/blob/3bd1f4dfc415aec3e58a2dec3d48219cb393635c/src/TACSAssembler_thread.cpp
- https://github.com/smdogroup/tacs/blob/3bd1f4dfc415aec3e58a2dec3d48219cb393635c/src/TacsComplexStep.h
- https://github.com/smdogroup/tacs/blob/3bd1f4dfc415aec3e58a2dec3d48219cb393635c/src/TACSMatrixFreeMat.h
