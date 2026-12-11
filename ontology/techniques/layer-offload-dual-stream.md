# 층 단위 CPU 오프로드 — 계산 스트림·로드 스트림 2개와 이벤트로 i층 계산 중 i+1층 가중치 업로드·i-1층 해제를 겹침, 첫 블록은 상주 (`layer-offload-dual-stream`)

- 분류: `async-pipelining`
- 병목: `gpu-idle`, `memory-capacity`, `pcie-transfer`
- 사용 저장소: 1개

## 사례

### [nunchux-ai/nunchaku](../../analyses/nunchux-ai__nunchaku.md)

- 근거: [src/Module.h · LayerOffloadHelper::run](https://github.com/nunchux-ai/nunchaku/blob/302e0e97024ebd68688fe890e5df83731edf7b54/src/Module.h), [src/FluxModel.cpp · FluxModel::FluxModel (offload && i > 0)](https://github.com/nunchux-ai/nunchaku/blob/302e0e97024ebd68688fe890e5df83731edf7b54/src/FluxModel.cpp)
- 효과: claim: FLUX 최소 메모리 4GiB 로 2~3배 속도 유지; source: README.md; conditions: v0.1.4, 4비트 텍스트 인코더 + 층별 오프로드
- 학습에 쓰는 법: VRAM 보다 큰 모델의 순전파(교사 모델·대형 비평가)를 층 단위 스트리밍으로 GPU 유휴 없이
- 함정: Windows WDDM 은 스트림 제출이 묶여 겹침이 깨져 flush 우회(workaroundFlush) 필요
- 함정: 핀 메모리가 아니어도 겹치도록 계산 커널을 먼저 제출

```
// issue compute kernels first so that we could still overlap compute and memcpy if memory is not pinned
{ CUDAStreamContext ctx(streamCompute->stream); waitEvent(eventLoadDone.get()); funcCompute(layer); ... }
{ CUDAStreamContext ctx(streamLoad->stream); waitEvent(eventComputeDone.get());
  if (layer - 1 > 0) funcUnload(layer - 1);
  if (layer + 1 < numLayers) funcLoad(layer + 1); ... }
```

