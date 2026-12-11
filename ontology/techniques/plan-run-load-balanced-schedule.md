# 배치 길이 정보로 CPU 에서 작업 분할 계획(plan)을 세워 페이지 고정 버퍼→비동기 복사, GPU 커널(run)은 계획만 읽음 (`plan-run-load-balanced-schedule`)

- 분류: `scheduling-batching`
- 병목: `host-sync`, `load-imbalance`, `preprocessing-cost`
- 사용 저장소: 1개

## 사례

### [flashinfer-ai/flashinfer](../../analyses/flashinfer-ai__flashinfer.md)

- 근거: [include/flashinfer/attention/scheduler.cuh · PrefillPlan / DecodePlan / CopyToPageLockedBuffer](https://github.com/flashinfer-ai/flashinfer/blob/a27e4bdf46a97cbcb71cadc738245ab9041f8166/include/flashinfer/attention/scheduler.cuh)
- 학습에 쓰는 법: 가변 길이 에피소드 배치의 작업 분할을 스텝당 한 번 CPU 에서 계산하고 pinned 비동기 복사로 GPU 에 넘긴다
- 함정: plan 은 레이어마다가 아니라 배치 구성이 바뀔 때 한 번 — 여러 레이어가 계획을 공유해야 CPU 비용이 숨음

```
CopyToPageLockedBuffer(page_locked_int_buffer, offset, vec);    // 계획 결과를 pinned 버퍼에
FLASHINFER_CUDA_CALL(cudaMemcpyAsync(int_buffer, page_locked_int_buffer, int_workspace_size_out,
                                     cudaMemcpyHostToDevice, stream));
```

