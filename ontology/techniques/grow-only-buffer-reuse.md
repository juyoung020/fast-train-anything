# 핀·GPU 버퍼는 모자랄 때만 키우고 줄이지 않음(재할당·장치 동기화 제거), 호스트 버퍼만 축소 임계값 (`grow-only-buffer-reuse`)

- 분류: `memory-layout`
- 병목: `host-sync`, `memory-capacity`
- 사용 저장소: 1개

## 사례

### [NVIDIA/DALI](../../analyses/NVIDIA__DALI.md)

- 근거: [docs/advanced_topics_performance_tuning.rst · Memory Consumption / shrink threshold / growth factor](https://github.com/NVIDIA/DALI/blob/f0763b404c0dcc223d2e4c23c298ee9b489251f0/docs/advanced_topics_performance_tuning.rst)
- 학습에 쓰는 법: 롤아웃·관측 버퍼는 최대 크기로 한 번 잡고 재사용, cudaFree/cudaFreeHost 를 스텝 루프에서 없앤다
- 함정: 비연속(샘플별) CPU 배치는 최대 샘플 크기 x 배치 수까지 커질 수 있음

```
Allocating and freeing GPU and host page-locked (or pinned) memory require
device synchronization. As a result, when possible, DALI avoids reallocating
The buffers ... will only grow when the existing buffer is too small
```

