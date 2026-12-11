# dict 처럼 키로 접근하지만 numpy 배열이 원본인 상태 컨테이너 — 잡음·갱신은 .matrix 로 벡터 연산 (`dict-api-over-array`)

- 분류: `memory-layout`
- 병목: `python-overhead`
- 사용 저장소: 1개

## 사례

### [nasa/progpy](../../analyses/nasa__progpy.md)

- 근거: [src/progpy/utils/containers.py · DictLikeMatrixWrapper](https://github.com/nasa/progpy/blob/69d625fff76f554f83b43f4f3cc55d6b59eb0f0f/src/progpy/utils/containers.py), [src/progpy/prognostics_model.py · apply_process_noise (x.matrix += dt * np.random.normal(...))](https://github.com/nasa/progpy/blob/69d625fff76f554f83b43f4f3cc55d6b59eb0f0f/src/progpy/prognostics_model.py)
- 학습에 쓰는 법: 가독성용 이름 접근과 배치 연산용 배열을 같은 메모리로.
- 함정: 모델 next_state 가 dict 를 반환하면 매 스텝 래핑 비용 — 코드가 첫 호출로 검사해 감싸는 함수를 만든다.

