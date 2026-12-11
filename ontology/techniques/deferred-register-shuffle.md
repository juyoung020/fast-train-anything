# 의존 스톨 생기는 레지스터 재배치를 다른 메모리 요청 발행 뒤로 미뤄 지연 숨김 (`deferred-register-shuffle`)

- 분류: `registers-occupancy`
- 병목: `latency-bound`, `memory-roundtrip`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [NVIDIA/nccl](../../analyses/NVIDIA__nccl.md)

- 근거: [src/device/prims_ll128.h · loadRegsBegin / loadRegsFinish](https://github.com/NVIDIA/nccl/blob/351f33fd087e0c4d0cfb99f1c61dc13da7996c28/src/device/prims_ll128.h)
- 학습에 쓰는 법: 커널에서 적재→재배치→계산 순서를 적재 발행을 먼저 몰아 두는 2단계로 쪼개 메모리 지연을 숨긴다

```
/* The point of splitting into two phases is to defer that shuffle,
 * which incurs a dependency stall, until after other memops are launched */
// By deferring register shuffle here we've overlapped spinning on first
// peer's data with memory loads of src data.
```

