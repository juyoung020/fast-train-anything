# 스칼라 파라미터 업데이트를 multi-tensor-apply 융합 커널(_fused_adamw_) 하나로 (`multi-tensor-fused-optimizer-step`)

- 분류: `kernel-fusion`
- 병목: `launch-overhead`, `memory-roundtrip`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [microsoft/dion](../../analyses/microsoft__dion.md)

- 근거: [dion/scalar_opts.py · adamw_update_foreach](https://github.com/microsoft/dion/blob/7692479288f928a3d61d1cc58137b4dbe4f71000/dion/scalar_opts.py)
- 학습에 쓰는 법: 수백 개 작은 텐서(바이어스·노름)를 한 launch 로 갱신.
- 함정: docstring: _foreach_* 6개 연쇄 대신 융합 커널 1개

