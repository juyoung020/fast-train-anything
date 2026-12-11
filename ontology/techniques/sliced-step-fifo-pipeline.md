# 버퍼를 NCCL_STEPS 칸 FIFO 로 나누고 head/tail 크레딧으로 슬라이스 단위 파이프라인 (`sliced-step-fifo-pipeline`)

- 분류: `communication-overlap`
- 병목: `communication`, `memory-roundtrip`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [NVIDIA/nccl](../../analyses/NVIDIA__nccl.md)

- 근거: [src/device/prims_simple.h · Primitives<ProtoSimple<SlicePerChunk,StepPerSlice,Unroll>>::waitPeer / genericOp](https://github.com/NVIDIA/nccl/blob/351f33fd087e0c4d0cfb99f1c61dc13da7996c28/src/device/prims_simple.h), [src/device/prims_ll128.h · waitSend / postSend (sendConnHeadCache)](https://github.com/NVIDIA/nccl/blob/351f33fd087e0c4d0cfb99f1c61dc13da7996c28/src/device/prims_ll128.h)
- 학습에 쓰는 법: 직접 짠 GPU 간 전송도 칸 나눈 링 버퍼 + 크레딧으로 송신·수신·감산을 겹친다
- 함정: 칸 수·버퍼 크기(NCCL_BUFFSIZE)는 고지연 망에서 키워야 대역폭이 나오지만 GPU 메모리를 먹음

```
while (sendConnHeadCache + NCCL_STEPS < sendConnHead + 1) {
  sendConnHeadCache = *sendConnHeadPtr;   // 원격 head 캐시해 폴링 횟수 줄임
...
__threadfence_system();   // sm90+ 는 system 펜스 후 tail 공개
*sendConnTailPtr = sendConnTail += 1;
```

