# 실시간 배수 0 이면 스텝 간 대기 없이 최대 속도 (`rtf-zero-unthrottled`)

- 분류: `training-loop`
- 병목: `wallclock-eval-cost`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [gazebosim/gz-sim](../../analyses/gazebosim__gz-sim.md)

- 근거: [src/SimulationRunner.cc · if (this->desiredRtf < 1e-9) this->updatePeriod = 0ms; period = step_size / RTF](https://github.com/gazebosim/gz-sim/blob/b24cfeade5084df4712d5e232678784c17a39706/src/SimulationRunner.cc)
- 학습에 쓰는 법: 학습 시 실시간 동기화(sleep) 끄기 확인
- 함정: 기본은 RTF 1(실시간) — 학습용으로 쓰면 반드시 0 으로

