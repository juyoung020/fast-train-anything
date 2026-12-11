# n:m(2:4) 반구조 희소 마스크를 m열마다 OBS 점수 w²/[H⁻¹]²_ii 최소 n개로 선택 (`semi-structured-2-4-sparsity`)

- 분류: `sparsity`
- 병목: `compute-bound`, `memory-bandwidth`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [IST-DASLab/sparsegpt](../../analyses/IST-DASLab__sparsegpt.md)

- 근거: [sparsegpt.py · SparseGPT.fasterprune (prunen/prunem)](https://github.com/IST-DASLab/sparsegpt/blob/147d2159dc4f3e9f73e47b32c04d7b3708f44436/sparsegpt.py)
- 학습에 쓰는 법: 희소 텐서코어 가속을 노리는 추론용 정책망은 2:4 마스크를 OBS 점수로 고른다
- 함정: 2:4 만 Ampere+ 희소 텐서코어로 실제 가속, 비구조 50%는 이 저장소만으론 속도 이득 없음(추정: 전용 커널 필요)

```
if prunen != 0 and i % prunem == 0:
    tmp = W1[:, i:(i + prunem)] ** 2 / (torch.diag(Hinv1)[i:(i + prunem)].reshape((1, -1))) ** 2
    mask1.scatter_(1, i + torch.topk(tmp, prunen, dim=1, largest=False)[1], True)
```

