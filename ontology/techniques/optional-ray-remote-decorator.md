# ray 가 있으면 remote 함수로, 없으면 직접 호출로 떨어지는 병렬화 데코레이터 (`optional-ray-remote-decorator`)

- 분류: `cpu-parallel`
- 병목: `developer-time`
- 사용 저장소: 1개

## 사례

### [idaholab/raven](../../analyses/idaholab__raven.md)

- 근거: [ravenframework/Decorators/Parallelization.py · Parallel.__call__](https://github.com/idaholab/raven/blob/804e722fac09b51c475a70884aad38560f40675f/ravenframework/Decorators/Parallelization.py)
- 학습에 쓰는 법: 같은 평가 함수를 로컬 디버그와 클러스터 분산에서 코드 변경 없이 쓴다.

