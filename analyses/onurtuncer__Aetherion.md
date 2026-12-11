# onurtuncer/Aetherion 분석

## 개요
Featherstone 6D 공간벡터 대수(SVA), SE(3)×R^n 리 군 RKMK 적분기(명시 RK4, 3-스테이지 5차 암시 Radau IIA), 불변 EKF(SE₂(3)), CppAD 자동미분을 결합한 C++23 6DOF 항공·로켓 비행동역학 라이브러리. 수치 정밀도와 NASA 검증(TM-2015-218675 Scenario 17)에 초점을 맞추면서도 암시적 스테이지 뉴턴 풀이와 AD 테이프 캐싱에서 실전적인 성능 기법을 다수 구현했다. relevance: core.

## 속도 주장
정량 처리량 벤치마크 수치는 README에 없음(NASA TM-2015-218675 궤적 정확도 대조만 수록).

## 기법
- **동적 파라미터 AD 테이프 재사용 (`parametric-ad-tape-reuse`)**: `TapeParameters.h`의 `TapeParameter<S>`와 `Newton.h`의 `forward_or_retape`가 시작 상태·시간·스텝 크기·제어 입력을 CppAD 동적 파라미터(`new_dynamic`)로 등록해 스텝마다 테이프를 재녹화하지 않는다. 분기 방향이 바뀌어 구(stale) 테이프가 NaN을 낼 수 있는 함정을 피하기 위해 `check_for_nan(false)`로 0차 평가를 먼저 수행하고 `compare_change_number() > 0`일 때만 재녹화한다.
- **단일 스윕 벡터 포워드 야코비안 (`single-sweep-vector-forward-jacobian`)**: `Newton.h`의 `tape_jacobian`이 `opt.jacobian_single_sweep=true`일 때 `tape.Forward(1, n, I)`로 n개 방향을 테이프 1회 순회에 동시 전파해 밀집 야코비안을 구한다.
- **잔차/야코비안 분리 뉴턴 루프 (`split-residual-jacobian-newton`)**: `SplitResidualJacobian` 컨셉으로 선탐색 시도점에서는 잔차만 평가하고, `report_step_norm=false` 시 잔차 수렴 즉시 야코비안·선형풀이를 생략한다.
- **고정 크기 Eigen 뉴턴 (`compile-time-fixed-eigen-newton`)**: `NewtonSolve<N>`이 컴파일 타임 차원으로 스택 상주 `Eigen::Matrix<double, N, N>`을 사용해 뉴턴 루프 내부 힙 할당을 제거한다.
- **2단계 분해 트림 풀이기 (`decoupled-two-stage-trim`)**: `TrimSolver.h`가 종축 `(alpha, de)` 2×2 CppAD 뉴턴과 추력 1D 이분 탐색으로 문제를 분해해 결합 차원을 줄인다.
- **분기 없는 AD 친화 환경 모델 (`branch-free-ad-environment`)**: 스칼라 템플릿과 분기 제거 수식으로 대기·중력 모델의 AD 테이프 무효화를 줄인다.

## 검증·측정 방법
NASA TM-2015-218675 Atmospheric Scenario 17 2단 로켓 궤적 대조(1단 연소·관성 구간 0.2% 이내), `test_NewtonEvaluations.cpp`의 단일 스윕 vs 기본 드라이버 비트 동일성 테스트, ASan/UBSan·Clang-Tidy·Mutation 테스트 CI.

## 반면교사
- `RadauIIA_RKMK_ProductSE3::step`이 컴파일 타임 상수 `NewtonDim`을 갖고도 `Eigen::VectorXd` 동적 경로를 사용하고, 매 뉴턴 반복마다 `colPivHouseholderQr().solve(-r)`를 새로 계산한다(수정 뉴턴 야코비안 재사용이나 고정 크기 LU 대비 비용이 큼, 추정).
- `NewtonOptions` 기본값이 `report_step_norm=true`, `jacobian_single_sweep=false`라 안전·진단 우선이며 최고 성능을 내려면 옵션을 명시적으로 전환해야 한다.

## 출처
- https://github.com/onurtuncer/Aetherion/blob/50611b6fa2c8e54343a89fd62c512cf1867628ee/README.md
- https://github.com/onurtuncer/Aetherion/blob/50611b6fa2c8e54343a89fd62c512cf1867628ee/Aetherion/ODE/RKMK/Core/Newton.h
- https://github.com/onurtuncer/Aetherion/blob/50611b6fa2c8e54343a89fd62c512cf1867628ee/Aetherion/ODE/RKMK/Core/NewtonOptions.h
- https://github.com/onurtuncer/Aetherion/blob/50611b6fa2c8e54343a89fd62c512cf1867628ee/Aetherion/ODE/RKMK/Core/TapeParameters.h
- https://github.com/onurtuncer/Aetherion/blob/50611b6fa2c8e54343a89fd62c512cf1867628ee/Aetherion/ODE/RKMK/Integrators/RadauIIA_RKMK_ProductSE3.h
- https://github.com/onurtuncer/Aetherion/blob/50611b6fa2c8e54343a89fd62c512cf1867628ee/Aetherion/FlightDynamics/Trim/TrimSolver.h
