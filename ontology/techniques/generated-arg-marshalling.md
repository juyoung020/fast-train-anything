# 커널 인자 설정·enqueue 파이썬 코드를 시그니처별로 생성해 영속 캐시(인자당 해석 오버헤드 제거) (`generated-arg-marshalling`)

- 분류: `launch-sync`
- 병목: `launch-overhead`, `python-overhead`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [inducer/pyopencl](../../analyses/inducer__pyopencl.md)

- 근거: [pyopencl/invoker.py · generate_enqueue_and_set_args, invoker_cache (WriteOncePersistentDict)](https://github.com/inducer/pyopencl/blob/2a79474f598139298ddc29d08af71e86e8a62f34/pyopencl/invoker.py)
- 학습에 쓰는 법: 파이썬에서 작은 커널을 자주 부를 때 인자 마샬링을 특화 코드로 생성해 호출당 비용 감소

