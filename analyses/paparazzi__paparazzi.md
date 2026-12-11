# paparazzi/paparazzi

commit `ce78ac50bb9aeddd46d1895672ca706d53cc5207` · GPL-2.0 · C/OCaml · relevance: partial

## 개요
무인기 오토파일럿(airborne C), 지상국(OCaml), NPS SITL 시뮬(`sw/simulator/nps/nps_fdm_jsbsim.cpp` 등), 코드 생성기(`sw/tools/generators/*.ml`). 학습 고속화 코드는 없다.

## 속도 주장
없음.

## 기법
1. **XML → C 상수 헤더 생성 (codegen-from-model)**: `gen_airframe.ml` `define_integer` 가 실수를 NUM/DEN 분수 상수로도 출력, 단위 변환 실패 시 빌드 중단. `gen_modules.ml`, `gen_periodic.ml` 이 모듈 주기 호출 코드를 생성.
2. **자세 표현 지연 변환 (lazy-representation-cache, 새 기법)**: `math/pprz_orientation_conversion.h` `OrientationReps.status` 비트. getter는 비트가 없을 때만 변환, setter는 비트 초기화.
3. **고정소수점 BFP (fixed-point-bfp-math, 새 기법)**: `math/pprz_algebra_int.h` `INT32_POS_FRAC 8`, `INT32_QUAT_FRAC 15`, `INT32_ANGLE_FRAC 12` 등 물리량별 소수 비트.
4. **WLS 능동집합 제어 할당 웜스타트 (solver-warm-start)**: `math/wls/wls_alloc.c` `wls_alloc(WLS_p, B, u_guess, W_init, imax)` — 이전 해·작업집합 재사용, `imax`(기본 100)로 최악 시간 제한, QR 풀이.

## 학습에 쓰는 법
제어 할당·필터를 환경에 넣을 때 웜스타트 + 반복 상한, 관측 자세 표현 지연 변환(CPU), 배포 MCU용 고정소수점 경로 검증.

## 출처
- https://github.com/paparazzi/paparazzi/blob/ce78ac50bb9aeddd46d1895672ca706d53cc5207/sw/airborne/math/pprz_orientation_conversion.h
- https://github.com/paparazzi/paparazzi/blob/ce78ac50bb9aeddd46d1895672ca706d53cc5207/sw/airborne/math/wls/wls_alloc.c
- https://github.com/paparazzi/paparazzi/blob/ce78ac50bb9aeddd46d1895672ca706d53cc5207/sw/airborne/math/pprz_algebra_int.h
- https://github.com/paparazzi/paparazzi/blob/ce78ac50bb9aeddd46d1895672ca706d53cc5207/sw/tools/generators/gen_airframe.ml
