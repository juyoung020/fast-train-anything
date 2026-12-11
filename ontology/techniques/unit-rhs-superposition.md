# 단위 우변 6개만 풀고 비행 조건마다 선형 결합 (`unit-rhs-superposition`)

- 분류: `problem-structure`
- 병목: `algorithmic-complexity`, `wallclock-eval-cost`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [techwinder/flow5](../../analyses/techwinder__flow5.md)

- 근거: [flow5-lib/analysis3d/panelanalysis.cpp · PanelAnalysis::combineUnitRHS / makeUnitRHSVectors / backSubUnitRHS](https://github.com/techwinder/flow5/blob/66031cf70c57454f56dd2be7add6d682f87eedd1/flow5-lib/analysis3d/panelanalysis.cpp), [flow5-lib/analysis3d/planetask.cpp · PlaneTask::loop (LUfactorize 한 번 후 받음각 루프)](https://github.com/techwinder/flow5/blob/66031cf70c57454f56dd2be7add6d682f87eedd1/flow5-lib/analysis3d/planetask.cpp)
- 학습에 쓰는 법: 선형 공력 모델을 RL 환경 계수표로 쓸 때 단위해 6개를 미리 저장하면 스텝마다 내적 6번으로 하중을 얻는다.
- 함정: 선형 포텐셜 문제에서만 성립 — 점성 루프(비선형)가 켜지면 반복 재풀이

```
RHS[i]  = VInf.x  * m_uRHS[i] + VInf.y *m_vRHS[i] + VInf.z *m_wRHS[i];
RHS[i] += Omega.x * m_pRHS[i] + Omega.y*m_qRHS[i] + Omega.z*m_rRHS[i];
```

