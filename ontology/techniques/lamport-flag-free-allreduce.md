# 수신 버퍼를 -0.0 으로 채워 두고 값이 -0 이 아니게 될 때까지 데이터 자체를 폴링 (`lamport-flag-free-allreduce`)

- 분류: `multi-device`
- 병목: `communication`, `latency-bound`
- 사용 저장소: 1개

다른 이름: 수신 버퍼를 -0.0 으로 채워 두고 값이 -0 이 아니게 될 때까지 데이터 자체를 폴링 — 별도 플래그·배리어 없는 one-shot all-reduce, 3중 버퍼 순환 청소

## 사례

### [NVIDIA/TensorRT-LLM](../../analyses/NVIDIA__TensorRT-LLM.md)

- 근거: [cpp/tensorrt_llm/kernels/communicationKernels/allReduceFusionKernels.cu · LamportComm, allreduce_fusion_kernel_oneshot_lamport](https://github.com/NVIDIA/TensorRT-LLM/blob/3429d018f7e6bd4f2c0935984b2e85dc238a7133/cpp/tensorrt_llm/kernels/communicationKernels/allReduceFusionKernels.cu)
- 학습에 쓰는 법: 텐서 병렬 소형 all-reduce(토큰 수 적음)는 왕복 동기화 없이 한 번에 끝내 지연을 줄인다
- 함정: 실제 결과가 -0.0 이면 구분 불가 — 쓰는 쪽이 -0 을 +0 으로 바꿔 써야 한다(추정: 구현이 이를 처리)
- 함정: 버퍼 3개 순환 — 지금 쓰는 것, 남이 읽는 것, 청소할 것

```
int data_offset = flag_value % 3;
int clear_offset = (flag_value + 2) % 3;
...
float4 clear_vec = get_neg_zero();
...
done &= !is_neg_zero(vals[r]);
```

