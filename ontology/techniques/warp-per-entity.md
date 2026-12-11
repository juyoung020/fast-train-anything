# 큰 상태는 궤적당 워프 1개(opt-in) (`warp-per-entity`)

- 분류: `kernel-structure`
- 병목: `register-pressure`
- 사용 저장소: 1개

## 사례

### [ECLIPSE-AI4Science/gradsolve](../../analyses/ECLIPSE-AI4Science__gradsolve.md)

- 근거: [gradsolve/cuda/cuda_rodas5p.py · build(layout='warp')](https://github.com/ECLIPSE-AI4Science/gradsolve/blob/fa72af0938ac48f51a1fab2283d0197f9a5874e5/gradsolve/cuda/cuda_rodas5p.py), [gradsolve/cuda/kernels/rodas5p_warp_block.cu.in · WarpShared](https://github.com/ECLIPSE-AI4Science/gradsolve/blob/fa72af0938ac48f51a1fab2283d0197f9a5874e5/gradsolve/cuda/kernels/rodas5p_warp_block.cu.in)
- 학습에 쓰는 법: 상태가 커서 레지스터에 안 들어가면 32 lane 이 개체 하나를 나눠 맡는다.
- 함정: opt-in 스파이크 단계

