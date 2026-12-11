# 호출마다 깃발 값을 1 씩 올리고(세대) 스크래치를 flag%N 으로 번갈아 써 버퍼 초기화·정리 단계 제거 (`epoch-flag-double-buffer`)

- 분류: `launch-sync`
- 병목: `latency-bound`, `launch-overhead`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [microsoft/mscclpp](../../analyses/microsoft__mscclpp.md)

- 근거: [src/ext/collectives/allreduce/allreduce_allpair_packet.cu · allreduceAllPairs](https://github.com/microsoft/mscclpp/blob/800fd558a18ad3229493366be5edf5509806f098/src/ext/collectives/allreduce/allreduce_allpair_packet.cu)
- 학습에 쓰는 법: 반복 호출되는 GPU 간 교환 버퍼는 세대 번호를 데이터와 함께 써서 매 스텝 memset 을 없앤다
- 함정: 깃발 상태가 장치 메모리에 있어야 CUDA Graph 재생에서도 세대가 이어짐

```
uint32_t flag = ((uint32_t*)flags)[blockIdx.x];
size_t scratchBaseOffset = (flag % numScratchBuff) ? (scratchBufferSize / numScratchBuff) : 0;
memoryChannels[warpId].putPackets<LL8Packet>(scratchOffset, ..., flag);
uint32_t val = dstPkt[idx].read(flag, -1);
((uint32_t*)flags)[blockIdx.x] = flag + 1;
```

