# 범위 밖에서 크기가 인자로 정해지는 임시 배열을 호출마다 할당하지 않고 SDFG 수명 동안 한 번만 할당(영구화), 작은 배열은 스택으로 (`persistent-transient-allocation`)

- 분류: `memory-saving`
- 병목: `launch-overhead`, `memory-roundtrip`
- 사용 저장소: 1개

## 사례

### [spcl/dace](../../analyses/spcl__dace.md)

- 근거: [dace/transformation/auto/auto_optimize.py · make_transients_persistent / move_small_arrays_to_stack](https://github.com/spcl/dace/blob/d9a2480f10059924f9ae6f48a6ec6b6ff412e131/dace/transformation/auto/auto_optimize.py)
- 학습에 쓰는 법: 학습 스텝마다 반복 할당되는 작업 버퍼를 한 번만 잡아 재사용
- 함정: 크기가 실행 중 바뀌는 배열은 영구화 불가

