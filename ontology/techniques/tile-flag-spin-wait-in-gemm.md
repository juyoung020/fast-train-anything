# GEMM 생산자 워프가 청크별 시스템 플래그를 ld.acquire.sys 로 스핀 대기 후 TMA 적재 (`tile-flag-spin-wait-in-gemm`)

- 분류: `communication-overlap`
- 병목: `communication`, `host-sync`
- 사용 저장소: 1개

## 사례

### [bytedance/flux](../../analyses/bytedance__flux.md)

- 근거: [include/flux/cuda/system_barrier.hpp · GenericSystemBarrier::wait_eq / red_release](https://github.com/bytedance/flux/blob/19831ca2d820e3e782ed1d15d8b52d0898b78b26/include/flux/cuda/system_barrier.hpp), [src/ag_gemm/sm90_all_gather_gemm_tma_warpspecialized_cooperative.hpp · SystemBarrier::wait_eq(params.ptr_barrier, thread_idx, data_chunk_id_end, 1)](https://github.com/bytedance/flux/blob/19831ca2d820e3e782ed1d15d8b52d0898b78b26/src/ag_gemm/sm90_all_gather_gemm_tma_warpspecialized_cooperative.hpp)
- 학습에 쓰는 법: 통신 완료를 호스트 이벤트로 기다리지 않고 소비 커널 안에서 청크 단위로 기다리게 해 통신·계산 경계의 GPU 유휴를 없앤다.
- 함정: 스레드 0 만 스핀하고 나머지는 sync 로 기다려야 메모리 트래픽이 적다
- 함정: 복사는 다른 스트림의 cudaMemcpy(복사 엔진)로 하고 끝나면 플래그를 세움 — SM 을 복사에 쓰지 않는다(design.md)
- 함정: 플래그는 다음 반복 전에 리셋 필요(local_copy_and_reset 커널)

```
asm volatile("ld.global.acquire.sys.b32 %0, [%1];" : "=r"(state) : "l"(ptr));
// release: fence.acq_rel.sys; red.relaxed.sys.global.add.s32
if (thread_idx == 0) { while (ld_acquire(flag_ptr) != val) {} }
Sync::sync();
```

