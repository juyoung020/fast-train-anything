# viccuad/avian_fdm

## 개요
Bevy/Avian 위의 6DoF 비행역학(FDM) 플러그인. 영역별 공력 계수(스칼라·1D·2D 테이블), Viterna 실속 외삽, 추진·대기 모델. 성능 한도 테스트와 JSBSim 픽스처 대조가 학습 환경 개발 습관으로 가치 있음. relevance: partial.

## 속도 주장
없음(테스트 상한만: 스칼라 질의 <100 ns, 1D <300 ns 등 - 기대치의 약 40배).

## 기법
1. **테이블 이분 탐색 보간** (table-interp-search) — `aero_coeff/interpolation.rs` `bilerp`, 클램프 플래그.
2. **핫패스 성능 한도 테스트** (hotpath-perf-limit-test, 신규) — `tests/perf_limits.rs`: 중앙값 ns, black_box, 커버리지 빌드 제외.
3. **JSBSim 궤적 픽스처 대조** (reference-parity-test).
4. **Viterna 외삽** (viterna-post-stall-extrapolation, 신규).

## 출처
- https://github.com/viccuad/avian_fdm/blob/be5cd30eacc7de1976fc33e9c679df259b845c45/tests/perf_limits.rs
- https://github.com/viccuad/avian_fdm/blob/be5cd30eacc7de1976fc33e9c679df259b845c45/src/components/aero_coeff/interpolation.rs
- https://github.com/viccuad/avian_fdm/blob/be5cd30eacc7de1976fc33e9c679df259b845c45/avian_fdm_j3cub_jsbsim/tests/jsbsim_comparison.rs
- https://github.com/viccuad/avian_fdm/blob/be5cd30eacc7de1976fc33e9c679df259b845c45/src/components/aero_coeff/viterna.rs
