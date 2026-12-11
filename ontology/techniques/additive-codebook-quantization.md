# 가중치 묶음(in_group 8)을 M개 코드북 항목의 합으로 표현하고 코드는 빔서치로(가중치 MSE 또는 XᵀX 가중 활성 MSE) 최적화 (`additive-codebook-quantization`)

- 분류: `quantization`
- 병목: `memory-bandwidth`, `memory-capacity`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [Vahe1994/AQLM](../../analyses/Vahe1994__AQLM.md)

- 근거: [src/aq.py · QuantizedWeight / init_aq_kmeans](https://github.com/Vahe1994/AQLM/blob/e79a896ed6656fe4ed06193d42d004e7d0bbdbb2/src/aq.py), [src/beam_search_xtx.py · beam_search_optimal_codes](https://github.com/Vahe1994/AQLM/blob/e79a896ed6656fe4ed06193d42d004e7d0bbdbb2/src/beam_search_xtx.py)
- 학습에 쓰는 법: 극저비트 압축이 필요하면 스칼라 대신 다중 코드북 벡터 양자화 + 활성 가중 목적(XᵀX)으로 코드를 고른다
- 함정: 1x16(코드북 65536항목)은 정확도가 좋지만 디코드 시 코드북이 캐시에 안 들어가 느림, 2x8 은 공유메모리에 올라가 빠름

