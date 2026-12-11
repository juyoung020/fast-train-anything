# 초기 ECM 복사본으로 리셋(ResetTo) (`snapshot-reset`)

- 분류: `training-loop`
- 병목: `wallclock-eval-cost`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [gazebosim/gz-sim](../../analyses/gazebosim__gz-sim.md)

- 근거: [src/SimulationRunner.cc · entityCompMgr.ResetTo(this->initialEntityCompMgr)](https://github.com/gazebosim/gz-sim/blob/b24cfeade5084df4712d5e232678784c17a39706/src/SimulationRunner.cc)
- 학습에 쓰는 법: 월드 재로딩 대신 초기 상태 스냅샷 복원

