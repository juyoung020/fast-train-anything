# PostUpdate 시스템별 상주 스레드 + 시작/종료 배리어 (`barrier-parallel-postupdate`)

- 분류: `cpu-parallel`
- 병목: `launch-overhead`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [gazebosim/gz-sim](../../analyses/gazebosim__gz-sim.md)

- 근거: [src/SimulationRunner.cc · postUpdateStartBarrier / postUpdateStopBarrier, parallel_postupdates 정책](https://github.com/gazebosim/gz-sim/blob/b24cfeade5084df4712d5e232678784c17a39706/src/SimulationRunner.cc)
- 학습에 쓰는 법: 로깅·센서 후처리 같은 읽기 전용 단계를 상주 스레드로 병렬화, 매 스텝 스레드 생성 금지
- 함정: 읽기 전용 단계(PostUpdate)에만 병렬 — 쓰기 단계는 직렬(주석 \todo 로 과거 병렬 업데이트 중단 언급)
- 함정: 파이썬 시스템은 GIL 해제 필요

