# pgmpy/pgmpy

## 개요
베이지안 네트워크 라이브러리다. 고속화와 관련된 부분은 정확 추론 경로 하나뿐이다.

## 속도 주장
없다.

## 기법
- **prune-then-einsum-contraction**
  - `ExactInference.py` 의 `VariableElimination.query` 를 `elimination_order="greedy"` 로 부르면 다음 순서로 진행된다.
    1. `_prune_bayesian_model` 로 질의와 무관한 노드를 자르고 증거를 줄인다.
    2. 인자들을 einsum 식으로 만든다.
    3. `opt_einsum.contract(..., optimize="greedy")` 로 계산한다.
  - MinFill 같은 고전 휴리스틱은 별도의 소거 경로로 남아 있다.
- **switchable-array-backend**: `utils/compat_fns.py` 가 numpy 와 torch 백엔드를 바꿔 준다.

## 검증·측정
pytest 를 쓴다. 벤치마크는 없다.

## 학습에 쓰는 법
큰 텐서의 곱·합 연쇄는 축약 경로 최적화에 맡긴다. 그 전에 결과에 영향을 주지 않는 부분을 잘라낸다.

## 출처
- https://github.com/pgmpy/pgmpy/blob/7d66863a2a1ad3d8ba8e8181b6029f67b79bf0ca/pgmpy/inference/ExactInference.py
- https://github.com/pgmpy/pgmpy/blob/7d66863a2a1ad3d8ba8e8181b6029f67b79bf0ca/pgmpy/inference/base.py
- https://github.com/pgmpy/pgmpy/blob/7d66863a2a1ad3d8ba8e8181b6029f67b79bf0ca/pgmpy/utils/compat_fns.py
