# emircansurucu/missile-guidance-sim 분석

## 개요
3차원 상대운동, 센서·필터(alpha-beta / 3-상태 칼만), 1차 지연 동역학, 몬테카를로 평가를 MATLAB 함수 12개로 구현한 교육용 시뮬레이션 저장소. 본격적인 수치·병렬 고속화 기법은 없으나 기본적인 다중주기·2단 스텝 설계와 직렬 몬테카를로 핫루프의 전형적 병목 사례를 보여준다. relevance: partial.

## 속도 주장
없음(README에 몬테카를로 실행이 30~60초 소요된다는 참고 설명만 존재).

## 기법
- **2단 시간스텝 전환 (`two-tier-event-dt`)**: `sim_engine.m`에서 상대거리가 임계치 미만일 때만 `dt=0.01s`에서 `dt_fine=0.0002s`로 50배 세밀화해 전체 적분 스텝 수를 줄인다. 다만 GPU 배치 학습에서는 개체별 스텝 분기가 워프 분기를 만든다.
- **다중주기 필터 갱신 (`multirate-sensor-update`)**: `sim_engine.m`에서 `sample_counter`로 물리 스텝(`dt`)과 필터 갱신 주기(`filter_Ts=0.01s`)를 분리해 세밀 적분 구간에서도 필터 연산 빈도를 일정하게 유지한다.
- **사전 할당 간격 로깅 (`preallocated-decimated-logging`)**: `sim_engine.m`에서 `zeros(1, n_log)`로 로그 배열을 사전 할당하고 `log_interval` 간격으로만 기록한 뒤 루프 종료 후 미사용 꼬리를 잘라낸다.

## 검증·측정 방법
자동화된 테스트나 벤치마크 스크립트 없음. `kalman_guidance_filter.m`에서 공분산 대칭화(`0.5*(P+P')`)로 기본 수치 안정성만 보강한다.

## 반면교사
- **직렬 몬테카를로 + 불필요한 로깅 (`monte_carlo_run.m`)**: `for i = 1:N_runs`로 직렬 실행하며 `[miss, ~] = sim_engine(cfg)`로 시계열을 버리면서도 매 회차 로그 버퍼 할당·기록·트림을 수행한다. 학습/평가 롤아웃에서는 `record=false` 경로와 배치 벡터화가 필수다.
- **핫루프 중복 계산과 문자열 분기 (`sim_engine.m`)**: 매 스텝 `engagement_geometry`를 dt 전환 판정과 본 계산에 두 번 호출하고 `strcmpi(cfg.filter_type, 'kalman')`를 루프 안에서 반복 비교한다. 루프 밖에서 정수 열거형/함수 핸들로 고정해야 한다.

## 출처
- https://github.com/emircansurucu/missile-guidance-sim/blob/ed26e8b8c29d588211186762e0877dbffdb5ee61/sim_engine.m
- https://github.com/emircansurucu/missile-guidance-sim/blob/ed26e8b8c29d588211186762e0877dbffdb5ee61/monte_carlo_run.m
- https://github.com/emircansurucu/missile-guidance-sim/blob/ed26e8b8c29d588211186762e0877dbffdb5ee61/kalman_guidance_filter.m
- https://github.com/emircansurucu/missile-guidance-sim/blob/ed26e8b8c29d588211186762e0877dbffdb5ee61/missile_update.m
