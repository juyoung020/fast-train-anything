# X-Z 평면 대칭 경상(symmetric=True)으로 종축 해석 시 패널 수를 절반으로 줄여 AIC 조립 4배·LU 분해 8배 절감 (`mirror-symmetry-panel-halving`)

- 분류: `problem-structure`
- 병목: `algorithmic-complexity`, `memory-capacity`
- 사용 저장소: 1개

## 사례

### [byuflowlab/flightlab](../../analyses/byuflowlab__flightlab.md)

- 근거: [flightlab/vlm/analyses.py · steady_analysis](https://github.com/byuflowlab/flightlab/blob/5423d4f472c831121f45c6750f760359cd3d8cb8/flightlab/vlm/analyses.py), [flightlab/vlm/induced.py · _ring_block](https://github.com/byuflowlab/flightlab/blob/5423d4f472c831121f45c6750f760359cd3d8cb8/flightlab/vlm/induced.py)
- 학습에 쓰는 법: 대칭 형상의 종축 평형·최적화 스윕에서 자유도를 절반으로 축소해 밀집 선형풀이 비용을 이론상 8배 줄인다.
- 함정: 대칭 조건을 켜면 횡·방향 계수(CY, Cl, Cn 및 그 미분)가 정확히 0으로 상쇄되므로 측풍·롤/요 해석에는 반드시 mirrored 형상과 symmetric=False를 써야 함

```
if symmetric:
    a1 = P[:, None, :] - flipy(r11)[None, :, :]
    edges(a1, a2, a3, a4, reflected=True)
```

