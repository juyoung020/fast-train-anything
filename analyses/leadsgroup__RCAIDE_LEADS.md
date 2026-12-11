# leadsgroup/RCAIDE_LEADS 분석

- 저장소: https://github.com/leadsgroup/RCAIDE_LEADS (AGPL-3.0, 40★), 읽은 커밋 `5d80bd50`
- 관련도: partial. 파일이 3,200개가 넘어서 임무 풀이기, VLM, 대리모델, 최적화 Nexus만 골라 읽었다.

## 개요
SUAVE의 후속 항공기 설계 코드다. 임무를 구간 단위로 나누고, 각 구간의 상태를 체비쇼프 제어점(기본 16개)에서 미지수로 둔 뒤 잔차(힘 평형 등)를 SLSQP 또는 fsolve로 한 번에 푼다. 공력은 VLM을 직접 돌리지 않고 받음각×마하 격자에서 미리 계산한 선형 보간 대리모델로 조회한다.

## 속도 주장
README·문서에서 수치로 된 속도 주장은 찾지 못했다.

## 기법
1. **체비쇼프 의사스펙트럼 이산화** (`pseudospectral-mission-discretization`): `chebyshev_data` 가 코사인 간격 점 x, 미분행렬 D, 적분행렬 I = inv(D[1:,1:])를 만든다. 시간 적분 루프 없이 행렬곱으로 도함수와 적분을 구한다.
2. **문제 구조에 따라 풀이기 선택** (`algo-selection-optimize-vs-rootfind`): 정방계는 fsolve, 아니면 SLSQP(+energy 목적)를 쓴다.
3. **초기값 자릿수로 스케일** (`decision-variable-scaling`): `10**ceil(log10|x0|)`.
4. **같은 입력이면 재평가 생략** (`same-input-eval-cache`): `Nexus.evaluate`.
5. **오프라인 격자 대리모델** (`offline-grid-surrogate`): 받음각 7개×마하 11개를 한 번 계산해 `RegularGridInterpolator(linear)` 로 만든다. 아음속·초음속을 따로 학습하고 천음속은 블렌딩으로 잇는다. 대리모델은 구간끼리 공유한다(`Pre_Process/aerodynamics.py`).
6. **격자 조건을 한 번에 평가** (`batched-sweep-single-call`): 조건을 tile/repeat로 쌓아 VLM을 한 번만 호출한다. 유도속도 배열은 (n_mach, 패널, 패널) 모양이다.
7. **FP32 VLM** (`fp32-default`): 패널 좌표와 영향계수를 float32로 둔다. 문서에 "float64는 메모리를 많이 쓴다"고 적혀 있다.
8. **pickle 디스크 캐시** (`offline-artifact-disk-cache`): 학습 데이터를 `<vehicle>_<aero>_aero_training_data.pkl` 로 저장한다.

학습에 쓰는 법: 비싼 하위 모델은 학습 전에 격자 표로 만들어 환경 스텝에서는 조회만 한다. 캐시 키는 입력 해시로 잡는다.

## 검증·측정
- `VnV/test_automatic_regression.py` 가 Verification 스크립트 수십 개를 실행한다.
- `VnV/Validation` 에서 CRM 공력, Navion 안정성, B787 탑재량-항속을 공개 데이터와 비교한다.
- 성능 벤치마크는 없다.

## 반면교사
- 캐시 파일 이름이 기체 tag뿐이라 형상을 바꿔도 낡은 데이터를 쓴다("파일을 지우고 다시 돌리라"는 안내만 출력한다).
- 풀이 중에 stdout을 devnull로 바꿨다가 예외가 나면 되돌리지 않는다.
- 대리모델 격자가 성기고(7×11) 격자 밖은 선형 외삽한다.

## 출처
- https://github.com/leadsgroup/RCAIDE_LEADS/blob/5d80bd5006828c967cc8d3425e29a9b3a3385608/RCAIDE/Library/Mission/Solver/converge.py
- https://github.com/leadsgroup/RCAIDE_LEADS/blob/5d80bd5006828c967cc8d3425e29a9b3a3385608/RCAIDE/Library/Methods/Utilities/Chebyshev/chebyshev_data.py
- https://github.com/leadsgroup/RCAIDE_LEADS/blob/5d80bd5006828c967cc8d3425e29a9b3a3385608/RCAIDE/Library/Methods/Aerodynamics/Vortex_Lattice_Method/train_VLM_surrogates.py
- https://github.com/leadsgroup/RCAIDE_LEADS/blob/5d80bd5006828c967cc8d3425e29a9b3a3385608/RCAIDE/Library/Methods/Aerodynamics/Vortex_Lattice_Method/compute_wing_induced_velocity.py
- https://github.com/leadsgroup/RCAIDE_LEADS/blob/5d80bd5006828c967cc8d3425e29a9b3a3385608/RCAIDE/Framework/Optimization/Common/Nexus.py
- https://github.com/leadsgroup/RCAIDE_LEADS/blob/5d80bd5006828c967cc8d3425e29a9b3a3385608/RCAIDE/Framework/Analyses/Aerodynamics/Vortex_Lattice_Method.py
