# 시뮬 스텝 루프 리뷰 체크리스트 — 충돌 포함 프레임 통째 그래프·캡처 전 워밍업 (`sim-step-graph-review-checklist`)

- 분류: `gpu-residency`
- 병목: `gpu-idle`, `host-sync`, `launch-overhead`, `postprocessing-cost`
- 사용 저장소: 1개

다른 이름: 시뮬 스텝 루프 리뷰 체크리스트 — 충돌 포함 프레임 통째 그래프·캡처 전 워밍업, 홀수 서브스텝 상태 스왑, 캡처 후 배열 교체, 프레임 안 호스트 읽기, 기본값 용량·오버플로 미검사, 서브스텝 루프 안 렌더·로그

## 사례

### [NVIDIA/skills](../../analyses/NVIDIA__skills.md)

- 근거: [skills/newton-performance/SKILL.md · ## 5. Review checks](https://github.com/NVIDIA/skills/blob/77df7e6e2c3d0183984e589eec71739a415a0f66/skills/newton-performance/SKILL.md)
- 학습에 쓰는 법: GPU 시뮬+RL 루프를 CUDA 그래프로 묶기 전 이 6 항목을 점검하면 GPU 유휴·숨은 동기화·잘못된 리플레이를 막는다.
- 함정: 홀수 서브스텝에서 단순 스왑하면 캡처된 그래프가 잘못된 버퍼를 가리킴 — State.assign 사용
- 함정: 캡처 후 배열을 새로 할당하면 그래프는 옛 포인터를 계속 씀

```
- the whole frame, including collision, is captured in one graph and warmed up
  before capture;
- an odd substep count with a plain state swap inside a captured frame;
- arrays replaced instead of written in place after capture, or Python values
  expected to change between replays;
- host reads (`.numpy()`, contact counts, printing) inside the frame;
- capacities sized from defaults rather than measured peaks, and overflow never
  checked;
- rendering or logging inside the substep loop, or included in simulation
  timings.
```

