# 선형 제약을 사용자 함수에서 빼고 상수 야코비안으로 (`linear-constraint-separation`)

- 분류: `problem-structure`
- 병목: `wallclock-eval-cost`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [mdolab/pyoptsparse](../../analyses/mdolab__pyoptsparse.md)

- 근거: [pyoptsparse/pyOpt_optimization.py · addConGroup(linear=True) / evaluateLinearConstraints](https://github.com/mdolab/pyoptsparse/blob/bf14b60153468391c560cabf777c4097745aa7c0/pyoptsparse/pyOpt_optimization.py), [pyoptsparse/pyOpt_optimizer.py · _masterFunc2 (callCounter==0 에서 사용자 함수가 선형 제약을 반환하지 않는지 검사)](https://github.com/mdolab/pyoptsparse/blob/bf14b60153468391c560cabf777c4097745aa7c0/pyoptsparse/pyOpt_optimizer.py), [pyoptsparse/pySNOPT/pySNOPT.py · __call__ (nnCon — 비선형 행만 콜백)](https://github.com/mdolab/pyoptsparse/blob/bf14b60153468391c560cabf777c4097745aa7c0/pyoptsparse/pySNOPT/pySNOPT.py)
- 학습에 쓰는 법: 설계·제어 최적화에서 선형 제약은 콜백·유한차분에서 제외해 비싼 시뮬 호출 수를 줄인다.

