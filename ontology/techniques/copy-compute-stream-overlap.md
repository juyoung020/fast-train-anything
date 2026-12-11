# 입력 복사·계산·출력 복사를 별도 스트림 3개 + 이벤트로 묶고 반복 깊이 2로 다음 반복 H2D 를 현재 계산과 겹침 (`copy-compute-stream-overlap`)

- 분류: `gpu-residency`
- 병목: `gpu-idle`, `host-sync`, `pcie-transfer`
- 사용 저장소: 1개

## 사례

### [NVIDIA/TensorRT](../../analyses/NVIDIA__TensorRT.md)

- 근거: [samples/trtexecCommon/sampleInference.cpp · IterationBase (mDepth(1 + inference.overlap), mStream{input, compute, output}, query)](https://github.com/NVIDIA/TensorRT/blob/249202464db09fcc17661af1c51a7f9c282e94cd/samples/trtexecCommon/sampleInference.cpp)
- 학습에 쓰는 법: CPU 시뮬→GPU 학습 구조에서 관측 H2D·정책 계산·행동 D2H 를 3스트림 이중 버퍼로 겹친다
- 함정: 겹치려면 호스트 버퍼가 고정(pinned) 메모리여야 함

```
, mDepth(1 + inference.overlap)
, mStream{{TrtCudaStream{}, TrtCudaStream{computeStream}, TrtCudaStream{}}}
record(EventType::kINPUT_S, StreamType::kINPUT);
setInputData(false);
record(EventType::kINPUT_E, StreamType::kINPUT);
wait(EventType::kINPUT_E, StreamType::kCOMPUTE); // Wait for input DMA before compute
```

