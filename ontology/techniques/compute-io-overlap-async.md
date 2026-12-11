# GPU 계산은 비동기로 걸어 두고 그동안 호스트가 직전 결과를 디스크에 쓰기(출력 후처리를 계산 뒤로 숨김) (`compute-io-overlap-async`)

- 분류: `postprocessing-reduction`
- 병목: `gpu-idle`, `host-sync`, `postprocessing-cost`
- 사용 저장소: 1개

## 사례

### [NVIDIA/accelerated-computing-hub](../../analyses/NVIDIA__accelerated-computing-hub.md)

- 근거: [tutorials/cuda-cpp/notebooks/02.04-Pinned-Memory/Solutions/compute-io-overlap.cpp · main (thrust::copy → simulate 500회 비동기 → ach::store → cudaDeviceSynchronize)](https://github.com/NVIDIA/accelerated-computing-hub/blob/bb3d1dbc6bda28922afe3a4dfe56b75b23df7857/tutorials/cuda-cpp/notebooks/02.04-Pinned-Memory/Solutions/compute-io-overlap.cpp)
- 학습에 쓰는 법: 시뮬 롤아웃 중 직전 결과의 로그·체크포인트·비디오 저장을 GPU 계산 뒤에 숨긴다
- 함정: 호스트 버퍼가 pageable이면 복사가 동기화되어 겹치기가 깨짐 — pinned 버퍼와 스트림 필요(02.04 장)

```
thrust::copy(d_prev.begin(), d_prev.end(), h_prev.begin());
for (int compute_step = 0; compute_step < compute_steps; compute_step++) {
  simulate(width, height, d_prev, d_next);   // cub::DeviceTransform, 비동기
  d_prev.swap(d_next);
}
ach::store(write_step, height, width, h_prev);   // GPU 계산 중 호스트 I/O
cudaDeviceSynchronize();
```

