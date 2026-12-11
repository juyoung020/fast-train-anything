# 선행 타일 대기 스핀에 고정/지수/지터 백오프 __nanosleep — 아키텍처별 튜닝 상수 (`lookback-backoff-delay`)

- 분류: `thread-sync-reduction`
- 병목: `lock-contention`, `memory-bandwidth`
- 사용 저장소: 1개

## 사례

### [NVIDIA/cccl](../../analyses/NVIDIA__cccl.md)

- 근거: [cub/cub/agent/single_pass_scan_operators.cuh · fixed_delay_constructor_t / exponential_backoff_jitter_window_constructor_t](https://github.com/NVIDIA/cccl/blob/4733e10ff67bb1aaeba9d76646ec21b5cf2a9946/cub/cub/agent/single_pass_scan_operators.cuh), [cub/cub/device/dispatch/tuning/tuning_scan.cuh · delay_constructor = fixed_delay_constructor_t<628, 520>](https://github.com/NVIDIA/cccl/blob/4733e10ff67bb1aaeba9d76646ec21b5cf2a9946/cub/cub/device/dispatch/tuning/tuning_scan.cuh)
- 학습에 쓰는 법: GPU 안의 스핀 대기(플래그 폴링) 는 nanosleep 백오프로 메모리 시스템 폭주를 막는다
- 함정: SM70 미만은 nanosleep 이 없어 __threadfence_block 으로 호이스팅만 방지

```
NV_IF_TARGET(NV_PROVIDES_SM_70, (::__nanosleep(Delay);));
using delay_constructor = fixed_delay_constructor_t<628, 520>;   // 형·아키텍처별 튜닝값
```

