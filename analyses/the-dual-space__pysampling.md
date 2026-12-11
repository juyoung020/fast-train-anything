# the-dual-space/pysampling

## 개요
DoE 표본 생성(random, lhs, halton, sobol, riesz)과 불일치도·최소거리 지표. 순수 NumPy. relevance: partial(HPO·초기조건 풀 설계).

## 속도 주장
없음.

## 기법
1. **증분 거리 갱신** (`src/pysampling/algorithms/lhs.py::maximin_swap`): 열 j 스왑은 두 점의 j 좌표만 바꾸므로 캐시된 제곱거리에서 그 좌표 기여만 빼고 더해 O(n). 채택 시에만 D2 행/열 커밋. 학습: 다중 개체 쌍거리 보상의 증분 갱신.
2. **에너지+기울기 한 번에** (`riesz.py::riesz_energy_and_grad`): 제곱거리로 sqrt 제거, 대각=inf 로 자기쌍 분기 제거.
3. **XOR 누적 scan** (`sobol.py`): 순차 재귀 `_X[i]=_X[i-1]^V[C[i-1]]` 를 `np.bitwise_xor.accumulate` 한 줄로.
4. **정적 표 메모이즈** (`parse_file` + `@cache`): 인스턴스마다 ~1000행 재파싱 제거.
5. **정체 기반 종료**: 정규화 기울기 Adam 은 스텝 크기가 일정해 스텝 기준 종료가 영원히 안 걸림 → 에너지 patience.
6. **maximin LHS + 기존 점 회피**: Xp 를 에너지에 넣어 순차 증분 설계.

## 검증
golden JSON(고정 시드 점 집합), riesz 는 결정성만, Sobol 참조 수열 대조.

## 반면교사
반복 최적화 산출물을 golden 고정값으로 비교하면 numpy 빌드마다 깨짐.

## 출처
- https://github.com/the-dual-space/pysampling/blob/e509d965bc01fdca76443475c8c714e09ee55817/src/pysampling/algorithms/lhs.py
- https://github.com/the-dual-space/pysampling/blob/e509d965bc01fdca76443475c8c714e09ee55817/src/pysampling/algorithms/riesz.py
- https://github.com/the-dual-space/pysampling/blob/e509d965bc01fdca76443475c8c714e09ee55817/src/pysampling/algorithms/sobol.py
- https://github.com/the-dual-space/pysampling/blob/e509d965bc01fdca76443475c8c714e09ee55817/tests/test_golden.py
