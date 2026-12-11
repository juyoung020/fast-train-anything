# 함수 평가 병렬 백엔드(joblib·futures·mpire)를 프로토콜로 교체 (`pluggable-parallel-eval-backend`)

- 분류: `cpu-parallel`
- 병목: `wallclock-eval-cost`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [sandialabs/pyapprox](../../analyses/sandialabs__pyapprox.md)

- 근거: [packages/pyapprox/src/pyapprox/interface/parallel/joblib_backend.py · JoblibBackend(n_jobs=-1, prefer='processes')](https://github.com/sandialabs/pyapprox/blob/0d9acd97c61ba11b478f76059d01031eed6321c5/packages/pyapprox/src/pyapprox/interface/parallel/joblib_backend.py), [packages/pyapprox/src/pyapprox/interface/parallel/factory.py · 백엔드 팩토리](https://github.com/sandialabs/pyapprox/blob/0d9acd97c61ba11b478f76059d01031eed6321c5/packages/pyapprox/src/pyapprox/interface/parallel/factory.py)
- 학습에 쓰는 법: 시뮬 평가 배치를 프로세스 풀에 뿌리는 부분을 백엔드 교체 가능하게 두어 노트북·클러스터에서 같은 코드를 쓴다.

