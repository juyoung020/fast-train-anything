# 관측행렬을 QR 한 번 분해, 모든 차수 n 은 R[:n,:n] 앞블록으로 풀기 (`nested-order-qr-reuse`)

- 분류: `linear-algebra`
- 병목: `algorithmic-complexity`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [dagghe/pyOMA2](../../analyses/dagghe__pyOMA2.md)

- 근거: [src/pyoma2/functions/ssi.py · SSI_fast](https://github.com/dagghe/pyOMA2/blob/8aad6c402dd2220daaff5d498498a2f5beded314/src/pyoma2/functions/ssi.py), [src/pyoma2/functions/ssi.py · SSI (비교 대상: 차수마다 pinv)](https://github.com/dagghe/pyOMA2/blob/8aad6c402dd2220daaff5d498498a2f5beded314/src/pyoma2/functions/ssi.py)
- 학습에 쓰는 법: 모델 차수·은닉 크기를 훑는 시스템 식별(대리 동역학 학습 전처리)에서 분해를 한 번만 하고 앞블록을 재사용해 차수 스윕 비용을 O(n^3) 한 번으로 만든다.
- 함정: R[:n,:n] 은 상삼각이라 inv 대신 solve_triangular 를 쓰면 더 싸고 안정적(추정)

```
Q, R = np.linalg.qr(Oup)
S = np.dot(Q.T, Odw)
for n in trange(0, ordmax + 1, step):
    A.append(np.dot(np.linalg.inv(R[:n, :n]), S[:n, :n]))
```

