# 문제·알고리즘이 스레드 안전 수준을 선언, 파이썬 객체는 none → 스레드 섬 대신 프로세스 섬 자동 선택 (`thread-safety-level-declaration`)

- 분류: `cpu-parallel`
- 병목: `correctness-risk`, `python-overhead`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [esa/pygmo2](../../analyses/esa__pygmo2.md)

- 근거: [pygmo/problem.cpp · prob_inner<py::object>::get_thread_safety (returns thread_safety::none)](https://github.com/esa/pygmo2/blob/dd86770687ced2f53278516909532ae5755bfec6/pygmo/problem.cpp), [pygmo/island.cpp · gil_thread_ensurer](https://github.com/esa/pygmo2/blob/dd86770687ced2f53278516909532ae5755bfec6/pygmo/island.cpp)
- 학습에 쓰는 법: 환경·보상 함수가 순수 C++/GPU면 스레드, 파이썬이면 프로세스로 실행기를 자동 결정.
- 함정: GIL 때문에 파이썬 적합도는 스레드 병렬 이득이 없다.

