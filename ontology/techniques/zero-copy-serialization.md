# 대부분 텐서를 pickle 없이 원시 바이트(memoryview)로 직렬화 (`zero-copy-serialization`)

- 분류: `postprocessing-reduction`
- 병목: `memory-roundtrip`, `serialization`
- 사용 저장소: 1개

## 사례

### [meta-pytorch/torchsnapshot](../../analyses/meta-pytorch__torchsnapshot.md)

- 근거: [torchsnapshot/serialization.py · tensor 직렬화](https://github.com/meta-pytorch/torchsnapshot/blob/271ba4ee23217ad3a9a3afb67aca073ee2eba26c/torchsnapshot/serialization.py), [torchsnapshot/memoryview_stream.py · MemoryviewStream](https://github.com/meta-pytorch/torchsnapshot/blob/271ba4ee23217ad3a9a3afb67aca073ee2eba26c/torchsnapshot/memoryview_stream.py)
- 학습에 쓰는 법: 체크포인트·리플레이 저장은 torch.save(pickle) 대신 원시 바이트 + 메타데이터 매니페스트

