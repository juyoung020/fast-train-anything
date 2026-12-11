# 실시간 페이싱 루프가 매 스텝 목표 대비 지연을 기록하고 지켰는지(honoured) 보고·사이드카에 기록 (`pacing-lag-report`)

- 분류: `measurement`
- 병목: `measurement-error`, `tail-latency`
- 사용 저장소: 1개

## 사례

### [onurtuncer/Hemerion](../../analyses/onurtuncer__Hemerion.md)

- 근거: [examples/common/pacing.hpp · PacingMonitor::pace / PacingReport::honoured / append_pacing_to_sidecar](https://github.com/onurtuncer/Hemerion/blob/685657d1e344ad1faaec7d096f73c2005fb40961/examples/common/pacing.hpp), [tests/unit/test_pacing.cpp · test_pacing](https://github.com/onurtuncer/Hemerion/blob/685657d1e344ad1faaec7d096f73c2005fb40961/tests/unit/test_pacing.cpp)
- 학습에 쓰는 법: 실시간 제약(예: 16.67 ms 제어 주기) 평가에서 늦은 스텝 수·최대 지연을 결과 파일에 같이 남겨 결과 신뢰도 판단.
- 함정: 절대 목표로 sleep 하므로 스텝 비용이 크면 영영 뒤처짐 — 따라잡지 못하고 보고만 한다.
- 함정: 부품 기동 대기 시간은 restart 로 기준을 다시 잡아 지연에 섞이지 않게.

