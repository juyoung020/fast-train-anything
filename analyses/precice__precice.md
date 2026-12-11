# precice/precice 분석

## 개요
분할형 다중물리 결합 라이브러리. 해석기마다 메쉬·시간 스텝이 다른 것을 매핑·결합 방식·가속으로 묶음. commit 11b447d.

## 속도 주장
없음.

## 기법
1. **배치 소형 선형계(팀당 1개)** — `src/mapping/BatchedRBFSolver.hpp`, `device/KokkosPUMKernels_Impl.hpp` `do_batched_qr`: PU-RBF 클러스터마다 Kokkos 팀 하나, 피벗 QR 작업공간 `team_scratch(0)`(2·최대 클러스터 크기). 메쉬 색인만 CPU(boost geometry).
2. **팀 크기 결정** — `impl::findTeamSize`: OpenMP 는 AUTO, GPU 는 평균 클러스터 크기의 2^k(최소 1워프, `team_size_recommended` 상한).
3. **분할단위(PU) 지역화** — `PartitionOfUnityMapping.hpp`: 전역 RBF → 겹치는 클러스터 + 정규화 가중.
4. **분해·평가행렬 사전 계산** — 생성자에서 분해, `computeEvaluationOffline`.
5. **엄격 랭크 판정** — |피벗| > 1e-6·|최대 피벗|.
6. **IQN-ILS 준뉴턴 + 시간창 재사용 + QR 필터** — `acceleration/BaseQNAcceleration.cpp`, `IQNILSAcceleration.cpp`: V 행렬에 잔차 차분 열을 앞에 추가, 과거 `timeWindowsReused` 창 열 유지, 필터로 종속 열 제거, `R c = -Qᵀ r`.

## 학습에 쓰는 법
- 환경별 작은 최적화/선형 문제를 블록당 1개로 배치(공유메모리 작업공간).
- 고정 구조 보간·매핑은 분해를 미리 해 두고 적용만.

## 출처
- https://github.com/precice/precice/blob/11b447d0bb3d6b29a6b037923dbee42be069bd20/src/mapping/BatchedRBFSolver.hpp
- https://github.com/precice/precice/blob/11b447d0bb3d6b29a6b037923dbee42be069bd20/src/mapping/device/KokkosPUMKernels_Impl.hpp
- https://github.com/precice/precice/blob/11b447d0bb3d6b29a6b037923dbee42be069bd20/src/acceleration/BaseQNAcceleration.cpp
- https://github.com/precice/precice/blob/11b447d0bb3d6b29a6b037923dbee42be069bd20/src/acceleration/IQNILSAcceleration.cpp
