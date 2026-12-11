# YudoTLE/openballistics

- 커밋 `c317f62a`, 헤더 전용 C++17 + pybind11, MIT, 별 20. 탄도 궤적·사격 해(STANAG 4355, McCoy).
- relevance: partial — 단일 궤적 CPU 풀이. 보상·전문가 정책용 사격 해 계산에 쓸 패턴.

## 속도 주장
없음("high-performance" 문구만, 벤치 없음).

## 기법
### 1. RK45 FSAL + 조밀 출력 (`embedded-rk-fsal-dense`)
```cpp
if (err <= 1.0) { t += dt; std::swap(x, xnew); std::swap(k1, k7); k1_valid = true; }
dt = next_dt(dt, err, dtmax); // clamp(0.9*err^-0.2, 0.1, 5)
```
- `integrators/rk45.hpp`. 스텝 버퍼 k1~k7을 루프 밖에서 한 번 할당.

### 2. 조밀 출력 위 Brent (`dense-output-root-search`)
- `ballistics.hpp`의 비행시간 최적화: `integrate_dense` 콜백에서 스텝 구간별 미스 거리, 극소 구간에서 `brent_find_minima(interpolate(z,t))` — 재적분 없음.

### 3. 진공 해석 초기값 + LM (`analytic-initial-guess`)
- `optimize_launch_direction_impl`: 중력만 고려한 변위로 방위·고각 초기값, `Eigen::LevenbergMarquardt<NumericalDiff>`(eps 1e-7, factor π·0.1).

### 4. 청크 지연 삼선형 장 (`lazy-chunked-field-cache`)
- `interpolators/lazy_trilinear.hpp`: 16³ 청크, 비트셋으로 평가 여부, 경계 걸친 경우 1/2/4/8 청크 분기.

### 5. YAML 사양 코드 생성 (`codegen-from-model`)
- `codegen/` → `api/ballistics.hpp`, `python/src/bindings.cpp`.

## 검증
- CI 빌드만. 해석해·참조 대조 테스트 없음.

## 반면교사
- 성능 주장에 측정 없음. 지연 캐시가 const 메서드 안 가변 상태(스레드 안전 아님, 추정).

## 출처
- https://github.com/YudoTLE/openballistics/blob/c317f62a964316e65a9bb1302e6a823d564c3cd5/core/include/openballistics/integrators/rk45.hpp
- https://github.com/YudoTLE/openballistics/blob/c317f62a964316e65a9bb1302e6a823d564c3cd5/core/include/openballistics/ballistics.hpp
- https://github.com/YudoTLE/openballistics/blob/c317f62a964316e65a9bb1302e6a823d564c3cd5/core/include/openballistics/interpolators/lazy_trilinear.hpp
- https://github.com/YudoTLE/openballistics/blob/c317f62a964316e65a9bb1302e6a823d564c3cd5/core/include/openballistics/math/minimizer.hpp
- https://github.com/YudoTLE/openballistics/blob/c317f62a964316e65a9bb1302e6a823d564c3cd5/codegen/__main__.py
