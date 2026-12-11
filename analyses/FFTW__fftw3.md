# FFTW/fftw3

## 개요
코들렛 생성기(genfft, OCaml) + 측정 기반 플래너 + wisdom. "코드 생성 + 실측 자동 선택" 의 고전.

## 기법
1. **DAG 스케줄 코들렛 생성** (`dag-scheduled-codelet-generator`): `genfft/algsimp.ml`(대수 단순화·해시 CSE), `genfft/schedule.ml`(의존 DAG 재귀 분할로 명령 순서 → 레지스터 압력 감소), `gen_notw.ml`.
2. **실측 플랜 탐색** (`measured-plan-search`): `kernel/planner.c` `evaluate_plan` — MEASURE 는 실제 시간, ESTIMATE 는 연산 수, 사이클 카운터 없으면 추정으로 폴백, timelimit. wisdom(`api/import-wisdom.c`) 로 재사용.
3. **ISA 매크로 계층** (`isa-feature-tiered-kernels`): `simd-support/simd-avx.h`, `simd-neon.h`.

## 학습에 쓰는 법
학습 시작 시 후보 커널을 실측해 고르고 장비별 파일로 캐시 — 다음 실행은 즉시.

## 함정
GitHub 소스에는 생성 코들렛이 없음(배포 tarball 사용).

## 출처
- https://github.com/FFTW/fftw3/blob/a7b679c528330cf6258253d6dcf5ec90552e6c93/kernel/planner.c
- https://github.com/FFTW/fftw3/blob/a7b679c528330cf6258253d6dcf5ec90552e6c93/genfft/schedule.ml
- https://github.com/FFTW/fftw3/blob/a7b679c528330cf6258253d6dcf5ec90552e6c93/genfft/algsimp.ml
