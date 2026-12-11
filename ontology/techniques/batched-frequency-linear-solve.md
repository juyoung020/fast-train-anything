# 주파수 축 전체를 einsum 교차스펙트럼 + 배치 np.linalg.solve 한 번 (`batched-frequency-linear-solve`)

- 분류: `vectorization`
- 병목: `python-overhead`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [sandialabs/sdynpy](../../analyses/sandialabs__sdynpy.md)

- 근거: [src/sdynpy/signal_processing/sdynpy_frf.py · timedata2frf](https://github.com/sandialabs/sdynpy/blob/6239a0a541380df4074d2b715bf8a33516d6e1ce/src/sdynpy/signal_processing/sdynpy_frf.py), [src/sdynpy/core/sdynpy_shape.py · ShapeArray.compute_frf (einsum 'mo,mi,fm->oif')](https://github.com/sandialabs/sdynpy/blob/6239a0a541380df4074d2b715bf8a33516d6e1ce/src/sdynpy/core/sdynpy_shape.py)
- 학습에 쓰는 법: 시스템 식별용 데이터 처리에서 주파수 루프 대신 배치 solve 로 파이썬 루프를 없앤다.
- 함정: 주파수×채널 텐서가 커지면 메모리 급증

```
Gxf = np.einsum('...iaf,...jaf->...fij', response_ffts, np.conj(reference_ffts))
Gff = np.einsum('...iaf,...jaf->...fij', reference_ffts, np.conj(reference_ffts))
H = np.moveaxis(np.linalg.solve(np.moveaxis(Gff, -2, -1), np.moveaxis(Gxf, -2, -1)), -2, -1)
```

