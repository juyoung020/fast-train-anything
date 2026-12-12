# NeuralFoil 대리모델에 (alpha, Re (`neural-surrogate-batch-eval`)

- 분류: `model-reduction`
- 병목: `preprocessing-cost`, `wallclock-eval-cost`
- 사용 저장소: 1개

다른 이름: NeuralFoil 대리모델에 (alpha, Re, n_crit, xtr) 배열을 브로드캐스트 평탄화해 일괄 호출하고 UIUC .dat 파싱을 lru_cache로 메모이제이션

## 사례

### [byuflowlab/flightlab](../../analyses/byuflowlab__flightlab.md)

- 근거: [flightlab/foil.py · aero](https://github.com/byuflowlab/flightlab/blob/5423d4f472c831121f45c6750f760359cd3d8cb8/flightlab/foil.py), [flightlab/foil.py · _load_file](https://github.com/byuflowlab/flightlab/blob/5423d4f472c831121f45c6750f760359cd3d8cb8/flightlab/foil.py)
- 학습에 쓰는 법: XFOIL 대신 벡터화된 신경망 대리모델로 익형 공력 폴라를 일괄 평가하고, 파일 파싱 I/O를 캐시해 전처리 비용을 없앤다.
- 함정: NeuralFoil 가중치가 패키지 버전마다 바뀔 수 있어 pyproject.toml에서 neuralfoil>=0.3,<0.4로 버전을 고정하고 기준값을 테스트로 핀 고정해야 함

```
alpha_b, Re_b, mach_b, nc_b, xu_b, xl_b = np.broadcast_arrays(...)
raw = nf.get_aero_from_coordinates(coordinates=sec.coordinates, alpha=np.atleast_1d(alpha_b).ravel(), ...)
```

