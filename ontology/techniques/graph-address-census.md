# CUDA Graph가 구운 모든 텐서의 data_ptr·shape를 리셋 전후로 조사해 재바인딩(p.data=...)을 단언으로 차단 (`graph-address-census`)

- 분류: `verification`
- 병목: `correctness-risk`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [KellerJordan/modded-nanogpt](../../analyses/KellerJordan__modded-nanogpt.md)

- 근거: [track_1_short/perf/cuda_graphs/baked_addresses.py · baked_addresses / assert_addresses_unchanged](https://github.com/KellerJordan/modded-nanogpt/blob/4ea6b937337a4889b8cfe3f38a93d120048d8f71/track_1_short/perf/cuda_graphs/baked_addresses.py)
- 학습에 쓰는 법: 그래프 캡처를 쓰는 학습·환경 리셋 코드는 제자리 쓰기만 하도록 주소 조사로 강제.
- 함정: 재바인딩하면 그래프가 해제된 메모리를 조용히 읽고 쓴다.

```
census = {role: (t.data_ptr(), tuple(t.shape)) for role, t in roles}
...
moved = {role: (before[role], after.get(role)) for role in before if after.get(role) != before[role]}
assert not moved, f"rebound or reshaped across the reset (a graph baked them): {moved}"
```

