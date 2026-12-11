# 단일 패스 스캔 — 타일마다 상태(INVALID/PARTIAL/INCLUSIVE)를 게시하고 워프 32개 선행 타일 창을 뒤로 밀며 접두합 확정 (`decoupled-lookback-scan`)

- 분류: `thread-sync-reduction`
- 병목: `host-sync`, `lock-contention`, `memory-bandwidth`
- 사용 저장소: 1개

## 사례

### [NVIDIA/cccl](../../analyses/NVIDIA__cccl.md)

- 근거: [cub/cub/agent/single_pass_scan_operators.cuh · TilePrefixCallbackOp::operator() / ProcessWindow](https://github.com/NVIDIA/cccl/blob/4733e10ff67bb1aaeba9d76646ec21b5cf2a9946/cub/cub/agent/single_pass_scan_operators.cuh)
- 학습에 쓰는 법: GAE·리턴 같은 누적 계산, 가변 길이 압축(stream compaction) 을 2패스 대신 1패스로 — 읽기 n·쓰기 n 바이트로 memcpy 수준
- 함정: 블록 실행 순서를 가정하므로 타일 번호는 블록 시작 시 atomic 으로 동적 배정해야 교착 없음
- 함정: 상태와 값을 한 워드에 패킹(가능할 때)해야 메모리 순서 문제가 없음

```
int predecessor_idx = tile_idx - threadIdx.x - 1;          // 워프 각 레인이 선행 타일 하나씩
ProcessWindow(predecessor_idx, predecessor_status, window_aggregate, construct_delay());
exclusive_prefix = window_aggregate;
while (::__all_sync(0xffffffff, (predecessor_status != StatusWord(SCAN_TILE_INCLUSIVE)))) {
  predecessor_idx -= detail::warp_threads;
  ProcessWindow(...);  exclusive_prefix = scan_op(window_aggregate, exclusive_prefix);
}
```

