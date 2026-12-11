# 상관행렬 촐레스키 한 번 + 삼각 풀이·경제형 QR 로 축약 우도 계산, 조건수 검사 (`cholesky-gls-likelihood`)

- 분류: `problem-structure`
- 병목: `algorithmic-complexity`, `ill-conditioning`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [SMTorg/smt](../../analyses/SMTorg__smt.md)

- 근거: [smt/surrogate_models/krg_based/likelihood_eval.py · LikelihoodEvaluator.evaluate](https://github.com/SMTorg/smt/blob/2352b4b040a3e72bebd9dd0f10a518943e57b21c/smt/surrogate_models/krg_based/likelihood_eval.py)
- 학습에 쓰는 법: GP 대리모델 학습 루프에서 역행렬 대신 촐레스키+삼각 풀이를 써서 O(n^3) 한 번에 안정적으로 우도를 낸다.
- 함정: 촐레스키 실패 시 nugget 을 키우라고 안내 — 중복·근접 표본이 원인
- 함정: R^-1 명시 역행렬(is_ri 경로)은 비용·안정성 손해

```
C = linalg.cholesky(R, lower=True)
Ft = linalg.solve_triangular(C, m.F, lower=True)
Q, G = linalg.qr(Ft, mode="economic")
sv = linalg.svd(G, compute_uv=False); rcondG = sv[-1] / sv[0]
```

