# persistent batch 에서 관측용 mjSTAGE_VEL 계산을 다음 스텝 전반부로 재사용(mj_step2 로 이어하기) — 결과가 전체 스텝과 같을 때만 (`step-continuation-skip-stage`)

- 분류: `postprocessing-reduction`
- 병목: `postprocessing-cost`
- 사용 저장소: 1개

## 사례

### [google-deepmind/mujoco](../../analyses/google-deepmind__mujoco.md)

- 근거: [doc/programming/simulation.rst · Continuation](https://github.com/google-deepmind/mujoco/blob/c06da65a374a8cc6b849f06b3fca685d23d50ee2/doc/programming/simulation.rst), [src/batch/batch.cc · mj_step1 without the control callback, so that mj_step2 can continue from it](https://github.com/google-deepmind/mujoco/blob/c06da65a374a8cc6b849f06b3fca685d23d50ee2/src/batch/batch.cc)
- 학습에 쓰는 법: RL 관측용 순운동학·센서 계산을 다음 스텝과 공유해 중복 제거.
- 함정: ctrl·qfrc_applied·xfrc_applied 외 입력이 바뀌면 이어하기 불가

```
Observing the new state with mjSTAGE_VEL is therefore the same
work as the first half of the next step. In a persistent batch ... the next step skips them and continues with mj_step2
```

