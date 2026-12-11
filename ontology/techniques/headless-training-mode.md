# headless=True 면 그림·창·입력 처리와 렌더·저장 헬퍼를 전부 no-op (`headless-training-mode`)

- 분류: `postprocessing-reduction`
- 병목: `postprocessing-cost`, `wallclock-eval-cost`
- 사용 저장소: 2개

다른 이름: NoDisplay 모드로 메인 화면 렌더 정지(API·서브창 영상은 유지) / headless=True 면 그림·창·입력 처리와 렌더·저장 헬퍼를 전부 no-op

## 사례

### [hanruihua/ir-sim](../../analyses/hanruihua__ir-sim.md)

- 근거: [irsim/env/env_base.py · EnvBase.__init__(headless) — 'e.g. for batch training'](https://github.com/hanruihua/ir-sim/blob/788a604c83220773866e08b8b7b65b89a93574b4/irsim/env/env_base.py)
- 학습에 쓰는 법: 학습 루프에서 시각화·로깅 경로를 통째로 끄는 모드를 둔다.

### [microsoft/AirSim](../../analyses/microsoft__AirSim.md)

- 근거: [docs/settings.md · ViewMode NoDisplay](https://github.com/microsoft/AirSim/blob/1ca93f6f77e4e8a39b2b241c1fe2764da4d7dd41/docs/settings.md)
- 학습에 쓰는 법: 시각 관측이 필요 없는 학습은 메인 렌더를 끄고, 필요한 카메라만 렌더한다.

```
NoDisplay: This will freeze rendering for main screen however rendering for subwindows,
recording and APIs remain active ... may also improve FPS for recording images.
```

