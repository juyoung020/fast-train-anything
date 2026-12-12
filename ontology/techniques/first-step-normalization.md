# 곡률 정보 없는 첫 스텝은 1//d/, 이후는 alpha=1 로 시작 (`first-step-normalization`)

- 분류: `warm-start-continuation`
- 병목: `iteration-count`, `wallclock-eval-cost`
- 사용 저장소: 1개

다른 이름: 곡률 정보 없는 첫 스텝은 1/|d|, 이후는 alpha=1 로 시작

## 사례

### [PatWie/CppNumericalSolvers](../../analyses/PatWie__CppNumericalSolvers.md)

- 근거: [include/cppoptlib/solver/lbfgs.h · Initial line-search step](https://github.com/PatWie/CppNumericalSolvers/blob/a675d14e43492a409bdd4df9621915f86afcbccd/include/cppoptlib/solver/lbfgs.h)
- 학습에 쓰는 법: 스케일 모르는 첫 스텝은 정규화, 이후는 모델이 준 스케일을 믿어 평가 1회로 수락.

```
// raw gradient direction has unknown scale so normalize the first trial
// step as `1 / ||d||`.  Once we have at least one correction pair ... `alpha_init = 1`
```

