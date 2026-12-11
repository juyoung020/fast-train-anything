# MPMD 동시 실행으로 외부 솔버 M개를 정책 하나에 연결(step_async/step_wait) (`mpmd-multi-sim-vecenv`)

- 분류: `cpu-parallel`
- 병목: `sample-efficiency`, `wallclock-eval-cost`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [dynamicslab/hydrogym](../../analyses/dynamicslab__hydrogym.md)

- 근거: [hydrogym/nekrs/multisim.py · make_envs, MultiSimVecEnv](https://github.com/dynamicslab/hydrogym/blob/11cf5773b7c39cdf866bc8caf385a0612337ec07/hydrogym/nekrs/multisim.py), [hydrogym/maia/mpmd_interface.py · (MPMD 인터페이스)](https://github.com/dynamicslab/hydrogym/blob/11cf5773b7c39cdf866bc8caf385a0612337ec07/hydrogym/maia/mpmd_interface.py)
- 학습에 쓰는 법: 무거운 외부 시뮬 RL은 시뮬 여러 개를 비동기로 굴려 액션당 M배 전이 확보
- 함정: 스냅샷 초기조건 라이브러리는 첫 시뮬만 만들고 나머지는 디스크에서 읽음
- 함정: 예외 시 모든 인스턴스에 TERMN을 보내야 MPI 교착이 안 남

```
mpirun -n 1 python train.py : -n N env NEKRS_MPMD_COLOR=1 nekrs-mpmd --setup case.par : ...
```

