# 오버샘플링 + 거듭제곱 반복 q회의 병렬 무작위 SVD로 r개 모드만 계산 (`randomized-svd-power-iteration`)

- 분류: `model-reduction`
- 병목: `algorithmic-complexity`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [ArnauMiro/pyLowOrder](../../analyses/ArnauMiro__pyLowOrder.md)

- 근거: [pyLOM/vmmath/src/svd.c · drandomized_svd (r, q, seed)](https://github.com/ArnauMiro/pyLowOrder/blob/613ffcfb78cf0661c4c8d73ae6b0d643d658a09c/pyLOM/vmmath/src/svd.c), [pyLOM/POD/wrapper.py · run(method='randomized', r, q=3, seed)](https://github.com/ArnauMiro/pyLowOrder/blob/613ffcfb78cf0661c4c8d73ae6b0d643d658a09c/pyLOM/POD/wrapper.py)
- 학습에 쓰는 법: 관측·잠재 공간 차원축소에서 상위 r개 모드만 필요하면 전체 SVD 대신 무작위 스케치로 비용을 줄인다
- 함정: seed=-1이면 실행마다 결과가 달라진다(재현성 위해 고정)

