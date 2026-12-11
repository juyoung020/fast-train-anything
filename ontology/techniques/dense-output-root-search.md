# 재적분 없이 조밀 출력 보간 위에서 1차원 최소화(Brent) (`dense-output-root-search`)

- 분류: `algo-selection`
- 병목: `wallclock-eval-cost`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [YudoTLE/openballistics](../../analyses/YudoTLE__openballistics.md)

- 근거: [core/include/openballistics/ballistics.hpp · optimize_time_of_flight_impl (integrate_dense 콜백 안 brent_find_minima(interpolate(z,t)))](https://github.com/YudoTLE/openballistics/blob/c317f62a964316e65a9bb1302e6a823d564c3cd5/core/include/openballistics/ballistics.hpp), [core/include/openballistics/math/minimizer.hpp · brent_find_minima](https://github.com/YudoTLE/openballistics/blob/c317f62a964316e65a9bb1302e6a823d564c3cd5/core/include/openballistics/math/minimizer.hpp)
- 학습에 쓰는 법: 보상·종료 판정의 최근접 시각(CPA)을 스텝 경계가 아니라 스텝 내부 보간으로 정확히 구한다.
- 함정: 스텝 구간마다 미스 거리 증감으로 극소 구간을 고르므로 한 스텝 안 다중 극소는 놓칠 수 있음(추정)

