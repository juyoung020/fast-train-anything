# 입력 메모리 출처가 백엔드 import 플래그와 맞으면 Map 후 Import, 아니면만 복사 워크로드 생성 (`input-memory-import-zero-copy`)

- 분류: `gpu-residency`
- 병목: `memory-roundtrip`, `preprocessing-cost`
- 사용 저장소: 1개

## 사례

### [ARM-software/armnn](../../analyses/ARM-software__armnn.md)

- 근거: [src/armnn/LoadedNetwork.cpp · LoadedNetwork::EnqueueInput](https://github.com/ARM-software/armnn/blob/7f59c936bb01b092b08837897e93149eeb7c75bf/src/armnn/LoadedNetwork.cpp)
- 학습에 쓰는 법: 카메라·시뮬 입력을 DmaBuf 등으로 받아 GPU 백엔드에 복사 없이 넘긴다
- 함정: import 실패 시 예외 — 정렬 요구를 만족하는 버퍼를 사용자가 준비해야 함

```
if (CheckFlag(importFlags, m_NetworkProperties.m_InputSource)) {
    needMemCopy = false;
    void* mem = tensorHandle->Map(false);
    if (outputTensorHandle->Import(mem, m_NetworkProperties.m_InputSource)) {
        tensorHandle->Unmap();
        return; // No need for a workload since the import has been done.
```

