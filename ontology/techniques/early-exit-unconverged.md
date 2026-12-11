# 최적화 중엔 운용점 하나라도 미수렴이면 나머지 해석 중단 (`early-exit-unconverged`)

- 분류: `divergence`
- 병목: `wallclock-eval-cost`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [jxjo/Xoptfoil2](../../analyses/jxjo__Xoptfoil2.md)

- 근거: [src/fortran/eval.f90 · local_xfoil_options%exit_if_unconverged = .true.](https://github.com/jxjo/Xoptfoil2/blob/5a10807f06662d1519bbfa1f995cc3f7f03a0016/src/fortran/eval.f90)
- 학습에 쓰는 법: 후보 평가가 이미 실패로 확정되면 남은 평가를 건너뛰어 예산을 아낀다.

