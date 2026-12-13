# Separate kernel variants per message size and topology: all-pair packet / NVLS / rsag pipeline / zero-copy (`algo-variant-per-size`)

- Category: `algo-selection`
- Bottleneck: `communication`, `latency-bound`
- Repositories: 1

Also known as: Separate kernel variants per message size and topology - all-pair packet / NVLS / rsag pipeline / zero-copy

## Cases

### [microsoft/mscclpp](../../analyses/microsoft__mscclpp.md)

- Evidence: [src/ext/collectives/allreduce/allreduce_allpair_packet.cu · AllreduceAllpairPacket](https://github.com/microsoft/mscclpp/blob/800fd558a18ad3229493366be5edf5509806f098/src/ext/collectives/allreduce/allreduce_allpair_packet.cu), [src/ext/collectives/allreduce/allreduce_rsag_pipeline.cu · rsag pipeline](https://github.com/microsoft/mscclpp/blob/800fd558a18ad3229493366be5edf5509806f098/src/ext/collectives/allreduce/allreduce_rsag_pipeline.cu), [src/ext/collectives/allreduce/allreduce_nvls_zero_copy.cu · nvls zero copy](https://github.com/microsoft/mscclpp/blob/800fd558a18ad3229493366be5edf5509806f098/src/ext/collectives/allreduce/allreduce_nvls_zero_copy.cu)
- Use in training: Small messages by direct all-pair writes (1 stage), large messages by a reduce-scatter+all-gather pipeline

