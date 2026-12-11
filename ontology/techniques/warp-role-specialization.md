# 블록 안 워프를 알림(notify)·전송(dispatch) 역할로 나눠 메타데이터 교환과 본 데이터 전송을 동시에 (`warp-role-specialization`)

- 분류: `kernel-structure`
- 병목: `latency-bound`, `low-occupancy`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [deepseek-ai/DeepEP](../../analyses/deepseek-ai__DeepEP.md)

- 근거: [deep_ep/include/deep_ep/impls/ep/dispatch.cuh · kNumNotifyWarps / kNumDispatchWarps 분기](https://github.com/deepseek-ai/DeepEP/blob/091d508330867de3e77c00c2c1afda14bb6e1219/deep_ep/include/deep_ep/impls/ep/dispatch.cuh)
- 학습에 쓰는 법: 한 커널 안에서 작은 제어 계산과 큰 데이터 이동을 워프 역할로 갈라 서로 기다리지 않게 한다
- 함정: 역할 순서를 바꾸면 thread_idx 계산이 깨진다는 주석

```
// Different warp roles
if (warp_idx < kNumNotifyWarps) {
  ... rank_count 계산·prefix sum(ptx::warp_inclusive_sum) 후 put_value
} else {
  const int dispatch_warp_idx = warp_idx - kNumNotifyWarps;
  ptx::tma_load_1d(tma_buffer.get_hidden_ptr(), ...);
```

