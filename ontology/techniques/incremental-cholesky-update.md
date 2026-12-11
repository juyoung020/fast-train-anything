# 피벗 하나씩 추가하며 L 과 L^-1 을 블록 rank-1 갱신(실패 시 전체 재계산) (`incremental-cholesky-update`)

- 분류: `linear-algebra`
- 병목: `algorithmic-complexity`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [sandialabs/pyapprox](../../analyses/sandialabs__pyapprox.md)

- 근거: [packages/pyapprox/src/pyapprox/util/linalg/incremental_cholesky.py · IncrementalCholeskyFactorization.add_pivot](https://github.com/sandialabs/pyapprox/blob/0d9acd97c61ba11b478f76059d01031eed6321c5/packages/pyapprox/src/pyapprox/util/linalg/incremental_cholesky.py), [packages/pyapprox/src/pyapprox/surrogates/gaussianprocess/fitters/incremental_fitter.py · 증분 GP 적합](https://github.com/sandialabs/pyapprox/blob/0d9acd97c61ba11b478f76059d01031eed6321c5/packages/pyapprox/src/pyapprox/surrogates/gaussianprocess/fitters/incremental_fitter.py), [packages/pyapprox/src/pyapprox/util/linalg/pivoted_cholesky_numba.py · 피벗 촐레스키 numba 판](https://github.com/sandialabs/pyapprox/blob/0d9acd97c61ba11b478f76059d01031eed6321c5/packages/pyapprox/src/pyapprox/util/linalg/pivoted_cholesky_numba.py)
- 학습에 쓰는 법: 표본을 하나씩 추가하는 능동 학습·베이지안 최적화에서 GP 분해를 O(n^2) 갱신으로 유지한다.
- 함정: L_22^2 <= 0 이면 경고 후 전체 재계산

