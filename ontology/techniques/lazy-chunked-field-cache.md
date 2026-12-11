# 3D 장을 청크 단위로 처음 조회될 때만 계산·캐시(비트셋) (`lazy-chunked-field-cache`)

- 분류: `memory-layout`
- 병목: `memory-capacity`, `wallclock-eval-cost`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [YudoTLE/openballistics](../../analyses/YudoTLE__openballistics.md)

- 근거: [core/include/openballistics/interpolators/lazy_trilinear.hpp · lazy_trilinear<Value, ChunkBits=4>::evaluate / get_or_create_chunk (std::bitset evaluated)](https://github.com/YudoTLE/openballistics/blob/c317f62a964316e65a9bb1302e6a823d564c3cd5/core/include/openballistics/interpolators/lazy_trilinear.hpp)
- 학습에 쓰는 법: 비싼 바람장·지형 함수를 궤적이 지나는 곳만 격자화해 캐시하면 전역 테이블 사전계산 없이 보간 속도를 얻는다.
- 함정: unordered_map 청크 조회·생성이 evaluate 안에 있어 const 메서드에서 mutable 상태 — 스레드 안전 아님(추정)

