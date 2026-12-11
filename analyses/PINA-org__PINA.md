# PINA-org/PINA 분석 (relevance: partial)
PyTorch Lightning 기반 PINN·신경 연산자 프레임워크. 커밋 `cd5143b`. 속도 주장 없음.

## 기법
1. **R3 재표본** `pina/_src/callback/refinement/r3_refinement.py::R3Refinement.sample` — 평균 이상 잔차 점 유지 + 나머지 무작위 신규, 개수 고정. 학습: 실패율 높은 초기조건 유지 커리큘럼.
2. **기울기 노름 손실 가중** `pina/_src/weighting/ntk_weighting.py` — 조건별 ∥∇θL∥ 비율의 EMA(alpha). 자기적응·RBA 가중도 있음(`self_adaptive_weighting.py`, `residual_based_attention_mixin.py`).
3. **fast_* 핫패스** `pina/_src/core/operator.py` — 검사 없는 grad/div/laplacian. 벡터 출력은 성분별 autograd 반복(비용 주의).
4. **단일 배치 로더** `pina/_src/data/single_batch_data_loader.py`.

## 출처
- https://github.com/PINA-org/PINA/blob/cd5143bcc93e36525a7393e7bc64daedcddf8787/pina/_src/callback/refinement/r3_refinement.py
- https://github.com/PINA-org/PINA/blob/cd5143bcc93e36525a7393e7bc64daedcddf8787/pina/_src/weighting/ntk_weighting.py
- https://github.com/PINA-org/PINA/blob/cd5143bcc93e36525a7393e7bc64daedcddf8787/pina/_src/core/operator.py
