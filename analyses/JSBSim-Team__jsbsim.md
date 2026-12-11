# JSBSim-Team/jsbsim 분석

## 개요
XML 데이터 구동 6-DOF 비행 동역학 C++ 라이브러리 + 파이썬 바인딩. 기체 1대·CPU 스칼라 실행. 우리 GPU 이식판(jsbsim-f16-cuda)의 정답 기준이라 "이식 시 지켜야 할 동작"이 핵심. commit 7a99f43.

## 속도 주장
저장소엔 없음. 참고(seed 메모, 우리 저장소 측정): JSBSim 1.3.0 1프로세스 122k aircraft-frames/s, 32프로세스 2.38M.

## 기법
1. **모델별 실행 주기** — `src/models/FGModel.cpp` `Run`: `rate` 프레임마다 1회. FCS 채널 `execrate`(`FGFCS.cpp`).
2. **함수 상수 접기·캐시** — `src/math/FGFunction.cpp`: 상수 인자 연산을 로드 시 `FGRealValue` 로 치환, `cacheValue`.
3. **표 보간** — `src/math/FGTable.cpp` `GetValue`: 끝점 클램프 후 선형 탐색(주석에 O(n) 명시). 이식 시 탐색은 이분/균등격자로 바꾸되 클램프·보간식 동일 유지.
4. **고정 dt 다단계 적분** — `src/models/FGPropagate.cpp`: 기본 회전률 Euler, 병진속도 AB2, 위치 AB3, 쿼터니언은 Buss/국소 선형화 선택. 미분 이력 5칸.

## 검증
`check_cases/NASA_EOM_2015`(NESC 사례), `tests/` 파이썬 unittest(TestChannelRate 등), CI 빌드·커버리지·CodeQL.

## 반면교사
선형 탐색 표 — GPU 로 그대로 옮기면 분기 발산.

## 출처
- https://github.com/JSBSim-Team/jsbsim/blob/7a99f438711842fc86231ab6e3be37e184359b73/src/models/FGModel.cpp
- https://github.com/JSBSim-Team/jsbsim/blob/7a99f438711842fc86231ab6e3be37e184359b73/src/models/FGFCS.cpp
- https://github.com/JSBSim-Team/jsbsim/blob/7a99f438711842fc86231ab6e3be37e184359b73/src/math/FGFunction.cpp
- https://github.com/JSBSim-Team/jsbsim/blob/7a99f438711842fc86231ab6e3be37e184359b73/src/math/FGTable.cpp
- https://github.com/JSBSim-Team/jsbsim/blob/7a99f438711842fc86231ab6e3be37e184359b73/src/models/FGPropagate.cpp
