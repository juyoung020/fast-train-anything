# CPU 환경 관측·행동·보상 버퍼를 cudaHostAlloc 고정 메모리로 두고 비동기 복사 (`pinned-host-staging`)

- 분류: `data-pipeline`
- 병목: `host-sync`, `pcie-transfer`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [PufferAI/PufferLib](../../analyses/PufferAI__PufferLib.md)

- 근거: [src/pufferl.cu · cudaHostAlloc(&vec->observations, ..., cudaHostAllocPortable), cudaMemcpyAsync actions D2H](https://github.com/PufferAI/PufferLib/blob/64e45702080a4fd60873ba0fbd0de6f08a16520b/src/pufferl.cu)
- 학습에 쓰는 법: CPU 시뮬 → GPU 정책 경로에서 env 가 고정 메모리에 바로 쓰게 해 중간 복사·페이지 고정 비용 제거

```
cudaHostAlloc((void**)&vec->observations, obs_bytes, cudaHostAllocPortable);
cudaMemcpyAsync(&vec->actions[agent_start * NUM_ATNS], ..., cudaMemcpyDeviceToHost, stream);
```

