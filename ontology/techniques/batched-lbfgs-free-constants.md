# 후보 식의 자유 상수를 torch L-BFGS 소수 스텝·초저 허용오차로 맞춤 (`batched-lbfgs-free-constants`)

- 분류: `gradient-based`
- 병목: `iteration-count`, `wallclock-eval-cost`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [WassimTenachi/PhySO](../../analyses/WassimTenachi__PhySO.md)

- 근거: [physo/physym/free_const.py · LBFGS_optimizer / DEFAULT_LBFGS_OPTI_ARGS](https://github.com/WassimTenachi/PhySO/blob/bfbfa88d5def09d3d0cd47f3e2252b5a25836721/physo/physym/free_const.py)
- 학습에 쓰는 법: 내부 최적화(상수 맞춤)를 고정 소수 스텝으로 잘라 바깥 탐색 처리량을 지킨다.
- 함정: 스텝 수 상한(30)으로 틀린 식에 시간 낭비를 막음

```
DEFAULT_LBFGS_OPTI_ARGS = {
    'n_steps' : 30,
    'tol'     : 1e-10, # Most of SR search time will be spent on incorrect programs, so we can afford a very low tolerance
```

