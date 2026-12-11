# mdolab/pygeo 분석 (relevance: partial)
기하 설계변수(FFD·CST·ESP·VSP)와 제약 도구. 커밋 `c3dc89f`. 속도 주장 없음.

## 기법
1. **캐시된 희소 전체 Jacobian** `pygeo/parameterization/DVGeo.py::totalSensitivity` — `JT[ptSetName]` 을 한 번 만들고 설계변수 변경 시 `zeroJacobians` 로 무효화. N개 목적의 `dI/dpt` 를 `(N,-1) @ JT.T` 한 번에, MPI allreduce. docstring: "많으면 한 번에 하는 게 빠르다".
2. **복소 스텝 전체 연쇄 검증** `isComplex`, `_complexifyCoef`.

## 학습에 쓰는 법
파라미터→상태 사상이 선형(FFD)인 부분은 Jacobian을 캐시하고 여러 손실의 VJP를 묶는다.

## 출처
- https://github.com/mdolab/pygeo/blob/c3dc89f78add0aa040e6647512a164c0c91076c3/pygeo/parameterization/DVGeo.py
