# 미수렴 점을 Re 1% 낮춰 재시도, 이상치 검출 (`perturbed-retry-on-nonconvergence`)

- 분류: `convergence-control`
- 병목: `correctness-risk`, `iteration-count`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [jxjo/Xoptfoil2](../../analyses/jxjo__Xoptfoil2.md)

- 근거: [src/fortran/xfoil_driver.f90 · try_fix_unconverged](https://github.com/jxjo/Xoptfoil2/blob/5a10807f06662d1519bbfa1f995cc3f7f03a0016/src/fortran/xfoil_driver.f90)
- 학습에 쓰는 법: 시뮬 발산 시 입력을 아주 조금 섭동해 재시도하고, 결과를 이상치 검사로 확인한 뒤 통계를 남긴다.
- 함정: 고친 값이 이상치(is_outlier)거나 cl 이 변하면 실패로 집계

