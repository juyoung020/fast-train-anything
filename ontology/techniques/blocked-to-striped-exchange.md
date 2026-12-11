# cub BlockLoad WARP_TRANSPOSE + 길이가 맞으면 벡터 직접 IO(kDirectIO) (`blocked-to-striped-exchange`)

- 분류: `memory-layout`
- 병목: `memory-bandwidth`, `uncoalesced-access`
- 사용 저장소: 2개

다른 이름: BlockLoad/BlockExchange — 전역은 스트라이프(coalesced)로 읽고 smem 전치로 스레드당 연속 항목(blocked) 배치 변환 / cub BlockLoad WARP_TRANSPOSE + 길이가 맞으면 벡터 직접 IO(kDirectIO)

## 사례

### [NVIDIA/cccl](../../analyses/NVIDIA__cccl.md)

- 근거: [cub/cub/block/block_load.cuh · BLOCK_LOAD_TRANSPOSE / BLOCK_LOAD_WARP_TRANSPOSE / BLOCK_LOAD_VECTORIZE](https://github.com/NVIDIA/cccl/blob/4733e10ff67bb1aaeba9d76646ec21b5cf2a9946/cub/cub/block/block_load.cuh), [cub/cub/block/block_exchange.cuh · BlockExchange::StripedToBlocked](https://github.com/NVIDIA/cccl/blob/4733e10ff67bb1aaeba9d76646ec21b5cf2a9946/cub/cub/block/block_exchange.cuh)
- 학습에 쓰는 법: 스레드당 여러 원소(ILP)를 처리하면서도 전역 접근은 coalesced 로 유지
- 함정: 전치용 smem 은 패딩/스위즐로 뱅크 충돌 방지(내부 처리)

### [state-spaces/mamba](../../analyses/state-spaces__mamba.md)

- 근거: [csrc/selective_scan/selective_scan_fwd_kernel.cuh · Selective_Scan_fwd_kernel_traits (BlockLoadT, kDirectIO, kIsEvenLen)](https://github.com/state-spaces/mamba/blob/e9594ce1c732d97440f0332fdc43170a2294dbfa/csrc/selective_scan/selective_scan_fwd_kernel.cuh)
- 학습에 쓰는 법: 스레드당 연속 항목(kNItems) 스캔을 위해 coalesced 로드 후 워프 전치

```
static constexpr bool kDirectIO = kIsEvenLen && kNLoads == 1;
using BlockLoadT = cub::BlockLoad<input_t, kNThreads, kNItems, cub::BLOCK_LOAD_WARP_TRANSPOSE>;
```

