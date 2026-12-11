# GIL 해제 후 동시 호출마다 스크래치 버퍼를 풀에서 빌려 쓰고 반납(정상 상태 무할당) (`scratch-pool-reuse`)

- 분류: `memory-layout`
- 병목: `memory-capacity`, `python-overhead`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [pybamm-team/PyBaMM](../../analyses/pybamm-team__PyBaMM.md)

- 근거: [packages/pybamm-rust/pybamm-python/src/scratch_pool.rs · scratch pool](https://github.com/pybamm-team/PyBaMM/blob/c2e78cda5522f70582eadf8e854f9594f15bf922/packages/pybamm-rust/pybamm-python/src/scratch_pool.rs)
- 학습에 쓰는 법: 멀티스레드 환경 스텝에서 스레드별 작업 버퍼를 재사용

```
/// A call takes an item from the pool, or makes one when the pool is empty or locked
/// by another call, and returns it afterwards, so a steady-state call does not allocate.
```

