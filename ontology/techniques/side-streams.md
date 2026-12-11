# 캡처 중일 때만 두 번째 스트림을 돌려줘 의존 없는 단계를 분기·합류(side_stream) (`side-streams`)

- 분류: `launch-sync`
- 병목: `communication`, `gpu-idle`, `low-occupancy`, `pcie-transfer`
- 사용 저장소: 4개

다른 이름: NCCL 전용 스트림 + 이벤트 대기로 기울기 통신을 계산 스트림과 겹침 / 스트림 기본·고급 예제(비동기 복사와 커널 겹치기, 이벤트 의존) / 역전파의 가중치 기울기(dW) GEMM 을 보조 스트림에 걸어 dX 계산과 겹침 / 캡처 중일 때만 두 번째 스트림을 돌려줘 의존 없는 단계를 분기·합류(side_stream)

## 사례

### [Infatoshi/cuda-course](../../analyses/Infatoshi__cuda-course.md)

- 근거: [05_Writing_your_First_Kernels/05 Streams/02_stream_advanced.cu · 스트림·이벤트](https://github.com/Infatoshi/cuda-course/blob/79681bfd003d403170dd93c0436c6f2a45cb390f/05_Writing_your_First_Kernels/05 Streams/02_stream_advanced.cu)
- 학습에 쓰는 법: 롤아웃 복사와 학습 커널 겹치기 입문

### [PufferAI/PufferLib](../../analyses/PufferAI__PufferLib.md)

- 근거: [src/algo.cu · puf_mm_tn_async_after, puf_dw_join](https://github.com/PufferAI/PufferLib/blob/64e45702080a4fd60873ba0fbd0de6f08a16520b/src/algo.cu)
- 학습에 쓰는 법: 작은 MLP 학습에서 GPU 가 비는 시간을 dW/dX 병렬로 메운다
- 함정: 층별 dW 버퍼가 겹치지 않아야 함, 옵티마이저 전에 join

```
cudaEventRecord(g_main_ready, main_stream);
cudaStreamWaitEvent(g_dw_stream, g_main_ready, 0);
puf_mm_tn(a, b, out, g_dw_stream);
```

### [google-deepmind/mujoco_warp](../../analyses/google-deepmind__mujoco_warp.md)

- 근거: [mujoco_warp/_src/warp_util.py · side_stream](https://github.com/google-deepmind/mujoco_warp/blob/1dff72d5c6cf2b927816af6889bbc854f6c48eb9/mujoco_warp/_src/warp_util.py)
- 학습에 쓰는 법: 작은 커널 둘을 그래프 안에서 병렬로 띄워 SM 유휴 감소

### [karpathy/llm.c](../../analyses/karpathy__llm.c.md)

- 근거: [llmc/zero.cuh · nccl_stream / compute_nccl_sync](https://github.com/karpathy/llm.c/blob/f1e2ace651495b74ae22d45d1723443fd00ecd3a/llmc/zero.cuh)
- 학습에 쓰는 법: 층 역전파가 끝난 기울기부터 통신 스트림으로 보내 다음 층 역전파와 겹친다.

