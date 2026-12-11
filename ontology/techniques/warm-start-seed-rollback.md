# EqSolution 워크스페이스와 마지막 수렴 시드(온도·몰수·활성 응축상)를 스윕 간 재사용하고 비수렴 시 안전 시드로 자동 롤백 (`warm-start-seed-rollback`)

- 분류: `warm-start-continuation`
- 병목: `iteration-count`, `wallclock-eval-cost`
- 사용 저장소: 1개

## 사례

### [nasa/cea](../../analyses/nasa__cea.md)

- 근거: [source/equilibrium.f90 · EqSolver_solve](https://github.com/nasa/cea/blob/62ecfcc64ce9b87461417c42b0aef437a77864eb/source/equilibrium.f90), [source/equilibrium.f90 · EqSolution_save_seed](https://github.com/nasa/cea/blob/62ecfcc64ce9b87461417c42b0aef437a77864eb/source/equilibrium.f90), [source/rocket.f90 · RocketSolution](https://github.com/nasa/cea/blob/62ecfcc64ce9b87461417c42b0aef437a77864eb/source/rocket.f90)
- 학습에 쓰는 법: 노즐 팽창 스테이션, 연소 압력/당량비 테이블 생성, 시뮬레이션 연속 스텝에서 직전 평형해를 초기값으로 재사용해 뉴턴 반복 횟수와 할당을 줄인다.
- 함정: 이전 풀이의 임시 뉴턴 스텝 상태(pi_prev, j_switch, tsize)를 초기화하지 않으면 재사용 시 수렴 실패를 유발하므로 reset_iteration_state가 필수임

```
was_converged = soln%converged
if (.not. was_converged) then
    call EqSolution_restore_seed(soln)
end if
call EqSolution_reset_iteration_state(soln)
```

