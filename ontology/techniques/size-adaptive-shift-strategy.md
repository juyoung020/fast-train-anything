# 링 버퍼 이동을 프레임 크기로 분기 — 작으면 cat 2커널(지연 지배), 크면 슬롯별 복사(대역폭 지배) (`size-adaptive-shift-strategy`)

- 분류: `memory-layout`
- 병목: `launch-overhead`, `memory-bandwidth`
- 사용 저장소: 1개

## 사례

### [isaac-sim/IsaacLab](../../analyses/isaac-sim__IsaacLab.md)

- 근거: [source/isaaclab/isaaclab/utils/buffers/circular_buffer.py · CircularBuffer.append (_STAGED_SHIFT_MAX_FRAME_BYTES)](https://github.com/isaac-sim/IsaacLab/blob/fc1f5ea4b6066913c85529761e748186f255189b/source/isaaclab/isaaclab/utils/buffers/circular_buffer.py)
- 학습에 쓰는 법: 같은 연산도 크기에 따라 '실행 수 최소'와 '바이트 최소' 중 지배 병목에 맞춰 구현을 고른다
- 함정: 읽기 API 는 LIFO 이지만 내부 저장은 오래된 것이 index 0 — stacked 뷰가 무복사

```
if k > 2 and data.numel() * data.element_size() <= _STAGED_SHIFT_MAX_FRAME_BYTES:
    # small frames are launch bound: stage the overlapping shift in two kernels regardless of K
    self._buffer.copy_(torch.cat((self._buffer.narrow(k_pos, 1, k - 1), data.unsqueeze(k_pos)), dim=k_pos))
else:
    # large frames are bandwidth bound: front-to-back slot copies move the least data
```

