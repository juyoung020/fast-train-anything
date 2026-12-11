# nasa/puma

## 개요
복셀 미세구조에서 재료 물성(전도도·확산·탄성)을 계산하는 NASA 도구다. 코어는 C++(OpenMP)이고 파이썬판 pumapy 가 따로 있다. 볼거리는 선형계 풀이 경로다.

## 속도 주장
없다.

## 기법
- **matrix-free-operator-reused-scratch** (`isotropic_conductivity.py::setup_cond_matrices`)
  - Cython 으로 짠 matvec 을 `LinearOperator` 로 감싸서, 행렬을 저장하지 않고 풀이한다.
  - 면 계산용 스크래치 버퍼 `hy`, `hz` 는 매 곱셈마다 재사용한다.
  - 출력 버퍼는 매번 새로 할당한다. 주석에 따르면 bicgstab 이 두 번째 곱을 계산한 뒤에도 첫 번째 곱의 결과를 다시 읽기 때문이다.
- **openmp-matrix-free-stencil**: C++ `FV_AMatrix::A_times_X` 가 OpenMP parallel for 로 돌아간다.
- **jacobi-preconditioner**: 대각 원소의 역수를 전처리기로 쓴다. 대각이 0 이면 1 로 바꾼다.
- **physics-informed-initial-guess**: 초기 추정값을 선형 분포 `i/(len_x-1)` 로 둔다.
- **harmonic-mean-nan-guard**: 조화평균에서 0/0 이 나오면 `nan_to_num` 으로 0 처리한다.
- **throttled-solver-callback-strict-fail** (`physics_models/utils/linear_solvers.py`)
  - 반복 콜백은 반복 횟수만 센다.
  - 결과가 비유한값이거나, 수렴하지 않았거나, breakdown 이 나면 예외를 던진다.

## 검증·측정
단위 테스트가 있다. 벤치마크는 없다.

## 반면교사
C++ BiCGSTAB 은 NaN 이나 미수렴이 나와도 경고만 출력하고 계속 진행한다.

## 학습에 쓰는 법
격자 기반 압력·확산 서브스텝을 행렬 없이 풀 때의 기본형이다. 버퍼 재사용 함정에 주의한다.

## 출처
- https://github.com/nasa/puma/blob/396ce1ad58db8dce65f693d42c576c43450fa7a0/python/pumapy/physics_models/finite_volume/isotropic_conductivity.py
- https://github.com/nasa/puma/blob/396ce1ad58db8dce65f693d42c576c43450fa7a0/cpp/src/utilities/solvers/fv_diffusion/fv_AMatrix.cpp
- https://github.com/nasa/puma/blob/396ce1ad58db8dce65f693d42c576c43450fa7a0/python/pumapy/physics_models/utils/linear_solvers.py
