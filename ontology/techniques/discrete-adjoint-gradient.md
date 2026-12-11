# 설계 변수 수와 무관한 비용의 이산 수반 기울기 (`discrete-adjoint-gradient`)

- 분류: `gradient-based`
- 병목: `algorithmic-complexity`, `wallclock-eval-cost`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [mdolab/dafoam](../../analyses/mdolab__dafoam.md)

- 근거: [src/adjoint/DASolver/DASolver.C · calcdRdWT, adjoint KSP solve](https://github.com/mdolab/dafoam/blob/0f9cd395cf822b5b2f03de26f21fbb488d1aea18/src/adjoint/DASolver/DASolver.C)
- 학습에 쓰는 법: 형상·제어 파라미터가 수천 개인 설계 최적화는 유한차분 대신 수반 1회로 전체 기울기를 얻어 SNOPT/IPOPT 류에 넘긴다.

