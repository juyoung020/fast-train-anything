# ML 대리모델 예측을 포텐셜 유동과 섞어 고충실도 솔버 초기값으로(하이브리드 초기화) (`ml-warm-start-solver`)

- 분류: `warm-start-continuation`
- 병목: `iteration-count`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [NVIDIA/physicsnemo-cfd](../../analyses/NVIDIA__physicsnemo-cfd.md)

- 근거: [physicsnemo/cfd/hybrid_initialization_tools/main.py · create_hybrid_initialization, from_field_a_k](https://github.com/NVIDIA/physicsnemo-cfd/blob/06846c9fbc08b8e82551841897b5294f7e5ef82d/physicsnemo/cfd/hybrid_initialization_tools/main.py)
- 효과: claim: 기존 초기화보다 수렴이 크게 빠름(그림); source: workflows/hybrid_initialization_example/README.md; conditions: DoMINO + Potential (k-based hybrid)
- 학습에 쓰는 법: 학습된 근사 모델 출력을 반복 솔버(뉴턴·MPC·물리 투영)의 초기값으로 넣어 반복 수를 줄인다.
- 함정: 후류(난류 운동에너지 큰 곳)만 ML, 나머지는 포텐셜 — 혼합 함수 선택이 결과를 좌우

```
k_lower_threshold = 1.5 * k_freestream; k_upper_threshold = 3 * k_freestream
weight = np.sin(np.pi/2 * np.clip((field_a_k - k_lower)/(k_upper - k_lower), 0, 1))**2
# 결과 = a*weight + b*(1-weight)  (einsum 'i...,i->i...')
```

