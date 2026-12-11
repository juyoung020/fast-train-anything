# 재생 간 바뀌는 값은 장치 메모리에(제어는 assign 으로 제자리 갱신, 카운터는 커널로 증가) (`graph-capture-device-state`)

- 분류: `launch-sync`
- 병목: `correctness-risk`, `recompilation`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [newton-physics/newton](../../analyses/newton-physics__newton.md)

- 근거: [docs/guide/performance.rst · Graph capture limitations](https://github.com/newton-physics/newton/blob/97fed3200ac90944a790de47b5daa90cb8c784bc/docs/guide/performance.rst)
- 학습에 쓰는 법: 정책 행동은 고정 주소 버퍼에 copy_ 로 넣고, 스텝 카운터·커리큘럼 값은 장치 텐서로 둔다.
- 함정: 솔버 step() 안의 파이썬 결정(예: update_mass_matrix_interval)은 캡처 시점 결정이 고정 재생됨

```
- Update controls in place, for example with control.joint_target_q.assign(targets), rather than replacing the array.
- Put counters that advance each replay in device arrays and update them with a kernel.
- Recapture after changing a recorded value such as dt, a launch dimension, a buffer address
```

