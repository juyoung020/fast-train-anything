# DLR-AE/LoadsKernel

## 개요
DLR 의 항공기 하중 계산 도구다(트림, 기동, 돌풍, 착륙, 공력-구조 결합). 학습에 관련된 것은 적분기, 잡음이 있는 트림, 하중 케이스 분배 세 가지다.

## 속도 주장
없다.

## 기법
- **adams-bashforth-order-rampup** (`integrate.py::AdamsBashforth.time_step`)
  - 쌓인 이력 수에 따라 차수를 1차(Euler), 2차, 3차, 4차, 5차로 올린다.
  - 스텝마다 우변 함수를 한 번만 평가한다.
- **noisy-solver-fd-trim-settings** (`solution_sequences.py::iterative_trim`)
  - CFD 와 결합한 트림 계산에서 fsolve 옵션을 세 가지 바꾼다.
  - `epsfcn=1e-3`: 신호 대 잡음비를 확보하려고 유한차분 스텝을 크게 잡는다.
  - `xtol=1e-3`: 내부 반복의 잔차가 누적되므로 허용오차를 느슨하게 둔다.
  - `factor=0.1`: 견고성을 위해 첫 스텝을 작게 잡는다.
- **mpi-dynamic-task-farm** (`program_flow.py::run_main_multiprocessing`)
  - 태그는 ready, start, done, exit 네 가지다.
  - 마스터가 ready 를 보낸 워커에게 다음 서브케이스를 보낸다.
- **fd-linearization-state-space**: `approx_jacobian` 이 epsilon 0.01 로 A, B, C, D 행렬을 만든다.

## 검증·측정
테스트 폴더가 있다. 자세한 내용은 확인하지 않았다.

## 학습에 쓰는 법
- 비싼 비행 모델의 우변에는 AB 적분기를 쓸 수 있다.
- 잡음이 있는 시뮬 위의 트림이나 경사 계산에는 FD 스텝 규칙을 적용한다.
- 길이가 제각각인 평가는 동적으로 분배한다.

## 출처
- https://github.com/DLR-AE/LoadsKernel/blob/f7d90f147bce2492683b00fdadc3c007f15f09bd/loadskernel/integrate.py
- https://github.com/DLR-AE/LoadsKernel/blob/f7d90f147bce2492683b00fdadc3c007f15f09bd/loadskernel/solution_sequences.py
- https://github.com/DLR-AE/LoadsKernel/blob/f7d90f147bce2492683b00fdadc3c007f15f09bd/loadskernel/program_flow.py
