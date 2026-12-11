# 의존 없는 단계(jv 계산 등)를 캡처 중 두 번째 스트림으로 (`side-streams`)

- 분류: `launch-sync`
- 병목: `communication`, `low-occupancy`
- 사용 저장소: 3개

다른 이름: NCCL 전용 스트림 + 이벤트 대기로 기울기 통신을 계산 스트림과 겹침 / 역전파의 가중치 기울기(dW) GEMM 을 보조 스트림에 걸어 dX 계산과 겹침 / 의존 없는 단계(jv 계산 등)를 캡처 중 두 번째 스트림으로

## 사례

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
- 학습에 쓰는 법: graph 안에서 독립 단계(센서·관측)를 보조 스트림으로 겹친다.

### [karpathy/llm.c](../../analyses/karpathy__llm.c.md)

- 근거: [llmc/zero.cuh · nccl_stream / compute_nccl_sync](https://github.com/karpathy/llm.c/blob/f1e2ace651495b74ae22d45d1723443fd00ecd3a/llmc/zero.cuh)
- 학습에 쓰는 법: 층 역전파가 끝난 기울기부터 통신 스트림으로 보내 다음 층 역전파와 겹친다.

