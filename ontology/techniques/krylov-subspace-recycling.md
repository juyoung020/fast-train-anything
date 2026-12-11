# FGCRODR로 재시작 사이 조화 Ritz 벡터 부분공간을 재활용(deflation) (`krylov-subspace-recycling`)

- 분류: `warm-start-continuation`
- 병목: `iteration-count`
- 사용 저장소: 1개

## 사례

### [su2code/SU2](../../analyses/su2code__SU2.md)

- 근거: [Common/src/linear_algebra/CSysSolve.cpp · FGCRODR_LinSolverImpl (GetLinear_Solver_Restart_Deflation)](https://github.com/su2code/SU2/blob/2360b8c70b3f22f1a9180f700acd1a9f03e7ecbf/Common/src/linear_algebra/CSysSolve.cpp)
- 학습에 쓰는 법: 연속 스텝·뉴턴 반복에서 비슷한 선형계를 반복해 풀면 이전 풀이의 부분공간을 재사용해 반복 수를 줄인다
- 함정: FGMRES와 V·Z 작업공간을 공유하므로 FGMRES 호출 시 deflation을 리셋해야 한다(코드 주석)
- 함정: 부분공간 크기 > 200이면 오류

