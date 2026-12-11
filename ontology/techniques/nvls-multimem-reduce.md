# NVSwitch 멀티캐스트 multimem.ld_reduce 로 스위치에서 감산(NVLS) (`nvls-multimem-reduce`)

- 분류: `communication-overlap`
- 병목: `communication`, `memory-bandwidth`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [NVIDIA/nccl](../../analyses/NVIDIA__nccl.md)

- 근거: [src/device/prims_simple.h · multimem.ld_reduce.acquire.sys.global](https://github.com/NVIDIA/nccl/blob/351f33fd087e0c4d0cfb99f1c61dc13da7996c28/src/device/prims_simple.h), [src/device/common_kernel.h · applyLoadMultimem](https://github.com/NVIDIA/nccl/blob/351f33fd087e0c4d0cfb99f1c61dc13da7996c28/src/device/common_kernel.h)
- 학습에 쓰는 법: NVSwitch 서버에서는 감산을 스위치에 맡겨 SM 사용을 줄이고 계산과 겹친다
- 함정: Hopper 이상 + NVSwitch 필요, 소비자 GPU 에서는 해당 없음

