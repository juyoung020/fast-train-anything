# PI 오차 제어 + 거부 이력으로 안정 dt 상한을 학습(탐침·후퇴) (`pi-step-controller-learned-dtmax`)

- 분류: `convergence-control`
- 병목: `iteration-count`, `wallclock-eval-cost`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [PyFR/PyFR](../../analyses/PyFR__PyFR.md)

- 근거: [pyfr/integrators/explicit/controllers.py · ExplicitPIController.advance_to](https://github.com/PyFR/PyFR/blob/6c98fd739dbd1e275484343b9a81891952abaa96/pyfr/integrators/explicit/controllers.py), [pyfr/integrators/controllers.py · _update_dtlim](https://github.com/PyFR/PyFR/blob/6c98fd739dbd1e275484343b9a81891952abaa96/pyfr/integrators/controllers.py)
- 학습에 쓰는 법: 적응 스텝 시뮬에서 반복 거부를 줄이려 안정 한계를 온라인으로 추정한다
- 함정: 오차 추정 시 run_kernels(wait=True)와 MPI Allreduce로 호스트 동기화가 매 스텝 발생

```
fac = err**-expa * self._errprev**expb
fac = min(maxf, max(minf, saff*fac))
...
if accepted: self._nstable += 1; if self._nstable >= confirm: self._dtlim *= probe
else: self._dtlim = self._dtmax_backoff*dt
```

