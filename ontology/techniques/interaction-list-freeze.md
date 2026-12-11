# 상호작용 목록을 매 반복 다시 만들지 않고 지정 반복 이후 고정 (`interaction-list-freeze`)

- 분류: `kernel-structure`
- 병목: `algorithmic-complexity`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [OpenVSP/OpenVSP](../../analyses/OpenVSP__OpenVSP.md)

- 근거: [src/vsp_aero/Solver/VSP_Solver.C · FreezeMultiPoleAtIteration_ (CurrentWakeIteration_ <= FreezeMultiPoleAtIteration_ 일 때만 CreateSurfaceVorticesInteractionList)](https://github.com/OpenVSP/OpenVSP/blob/db456f703b28991c9fe269a393a297ef12c030aa/src/vsp_aero/Solver/VSP_Solver.C)
- 학습에 쓰는 법: 이웃 목록·충돌 후보처럼 천천히 변하는 구조는 몇 스텝마다만 재구성한다.

