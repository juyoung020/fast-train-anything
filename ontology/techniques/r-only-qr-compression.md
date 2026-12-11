# 긴 데이터 Hankel 을 R 인자만 계산(mode="r")해 압축 (`r-only-qr-compression`)

- 분류: `linear-algebra`
- 병목: `algorithmic-complexity`, `memory-capacity`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [dagghe/pyOMA2](../../analyses/dagghe__pyOMA2.md)

- 근거: [src/pyoma2/functions/ssi.py · build_hank (method 'dat': np.linalg.qr(Ys.T, mode='r'))](https://github.com/dagghe/pyOMA2/blob/8aad6c402dd2220daaff5d498498a2f5beded314/src/pyoma2/functions/ssi.py)
- 학습에 쓰는 법: 긴 궤적 데이터로 선형 모델을 맞출 때 Q 를 만들지 않고 R 만 남겨 메모리를 데이터 길이와 무관하게 만든다.
- 함정: 블록당 데이터 수가 부족하면 ValueError — nb·br 줄이기

```
R21 = np.linalg.qr(Ys.T, mode="r").T
```

