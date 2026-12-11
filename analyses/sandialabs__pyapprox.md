# sandialabs/pyapprox

## 개요
Sandia 고차원 근사·UQ 라이브러리(모노레포 1,800 파일). 계산 커널이 아니라 "비싼 모델 평가 횟수 줄이기" 수학이 핵심.

## 속도 주장
| 주장 | 출처 | 비고 |
|---|---|---|
| 없음 | - | - |

## 기법
1. **ACV/MLMC/MFMC 표본 배분** — `statest/acv/allocation.py`: 모델 비용·공분산으로 예산 하 분산 최소 배분, torch 복제로 기울기 최적화, 내림으로 예산 준수.
2. **증분 촐레스키** — `util/linalg/incremental_cholesky.py` L·L⁻¹ rank-1 갱신, 피벗 촐레스키 numba 판.
3. **비용 인식 적응 희소격자** — `surrogates/sparsegrids/adaptive_fitter.py` 잉여/비용 우선순위.
4. **교체형 병렬 백엔드** — `interface/parallel/` joblib·futures·mpire.
5. **NumPy/Torch 이중 백엔드** — `util/backends/`.

학습에 쓰는 법: 정책 평가를 저충실도 시뮬 제어변량으로 분산 축소(1)하면 고충실도 롤아웃 수가 준다.

## 검증·측정
- CI tests/lint, benchmarks 패키지.

## 반면교사
- 해당 없음.

## 출처
- https://github.com/sandialabs/pyapprox/blob/0d9acd97c61ba11b478f76059d01031eed6321c5/packages/pyapprox/src/pyapprox/statest/acv/allocation.py
- https://github.com/sandialabs/pyapprox/blob/0d9acd97c61ba11b478f76059d01031eed6321c5/packages/pyapprox/src/pyapprox/util/linalg/incremental_cholesky.py
- https://github.com/sandialabs/pyapprox/blob/0d9acd97c61ba11b478f76059d01031eed6321c5/packages/pyapprox/src/pyapprox/surrogates/sparsegrids/adaptive_fitter.py
