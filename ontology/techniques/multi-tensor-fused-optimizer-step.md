# 스칼라 파라미터 업데이트를 multi-tensor-apply 융합 커널(_fused_adamw_) 하나로 (`multi-tensor-fused-optimizer-step`)

- 분류: `kernel-fusion`
- 병목: `launch-overhead`, `memory-roundtrip`, `python-overhead`
- 사용 저장소: 2개

다른 이름: torch._foreach_* 로 파라미터 리스트 전체를 한 번에 갱신(foreach 경로) / 스칼라 파라미터 업데이트를 multi-tensor-apply 융합 커널(_fused_adamw_) 하나로

## 사례

### [facebookresearch/schedule_free](../../analyses/facebookresearch__schedule_free.md)

- 근거: [schedulefree/adamw_schedulefree.py · AdamWScheduleFree.step (group['foreach'])](https://github.com/facebookresearch/schedule_free/blob/70785b53e778d0e872c0bbb75ff4ee54ee10c291/schedulefree/adamw_schedulefree.py)
- 학습에 쓰는 법: 파라미터 텐서가 많은 모델에서 옵티마이저 launch 수를 줄인다.
- 함정: foreach 는 텐서 수만큼의 개별 커널 대신 묶음 커널이지만 연산마다 한 번씩 메모리를 읽고 쓴다 — 완전 융합(_fused_*)보다는 느림

### [microsoft/dion](../../analyses/microsoft__dion.md)

- 근거: [dion/scalar_opts.py · adamw_update_foreach](https://github.com/microsoft/dion/blob/7692479288f928a3d61d1cc58137b4dbe4f71000/dion/scalar_opts.py)
- 학습에 쓰는 법: 수백 개 작은 텐서(바이어스·노름)를 한 launch 로 갱신.
- 함정: docstring: _foreach_* 6개 연쇄 대신 융합 커널 1개

