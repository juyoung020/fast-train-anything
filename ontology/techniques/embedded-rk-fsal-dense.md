# Dormand–Prince 임베디드 오차 + FSAL + 조밀 출력 (`embedded-rk-fsal-dense`)

- 분류: `convergence-control`
- 병목: `iteration-count`, `wallclock-eval-cost`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [YudoTLE/openballistics](../../analyses/YudoTLE__openballistics.md)

- 근거: [core/include/openballistics/integrators/rk45.hpp · rk45::do_step / next_dt / integrate_basic / integrate_dense](https://github.com/YudoTLE/openballistics/blob/c317f62a964316e65a9bb1302e6a823d564c3cd5/core/include/openballistics/integrators/rk45.hpp)
- 학습에 쓰는 법: 사건 시각·최근접점을 찾을 때 고정 작은 dt 대신 임베디드 오차 제어 + 조밀 출력으로 우변 평가 수를 줄인다.
- 함정: 개체별 dt 가변이라 GPU 배치에는 맞지 않음 — 단일 궤적·CPU 용

```
if (err <= 1.0) { t += dt; std::swap(x, xnew); std::swap(k1, k7); k1_valid = true; }  // FSAL
dt = next_dt(dt, err, dtmax);   // clamp(0.9*err^-0.2, 0.1, 5.0)
```

