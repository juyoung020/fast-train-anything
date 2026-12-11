# 메시지 크기·토폴로지별로 all-pair 패킷 / NVLS / rsag 파이프라인 / zero-copy 변형 커널을 따로 둠 (`algo-variant-per-size`)

- 분류: `algo-selection`
- 병목: `communication`, `latency-bound`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [microsoft/mscclpp](../../analyses/microsoft__mscclpp.md)

- 근거: [src/ext/collectives/allreduce/allreduce_allpair_packet.cu · AllreduceAllpairPacket](https://github.com/microsoft/mscclpp/blob/800fd558a18ad3229493366be5edf5509806f098/src/ext/collectives/allreduce/allreduce_allpair_packet.cu), [src/ext/collectives/allreduce/allreduce_rsag_pipeline.cu · rsag pipeline](https://github.com/microsoft/mscclpp/blob/800fd558a18ad3229493366be5edf5509806f098/src/ext/collectives/allreduce/allreduce_rsag_pipeline.cu), [src/ext/collectives/allreduce/allreduce_nvls_zero_copy.cu · nvls zero copy](https://github.com/microsoft/mscclpp/blob/800fd558a18ad3229493366be5edf5509806f098/src/ext/collectives/allreduce/allreduce_nvls_zero_copy.cu)
- 학습에 쓰는 법: 작은 메시지는 all-pair 직접 쓰기(1 단계), 큰 메시지는 reduce-scatter+all-gather 파이프라인으로

