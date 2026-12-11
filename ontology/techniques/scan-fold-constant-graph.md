# 루프를 fold 노드 하나로 — 길이와 무관한 고정 크기 그래프 (`scan-fold-constant-graph`)

- 분류: `jit-compilation`
- 병목: `memory-capacity`, `recompilation`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [PineTreeLabs/archimedes](../../analyses/PineTreeLabs__archimedes.md)

- 근거: [src/archimedes/_core/_function/_control_flow.py · scan](https://github.com/PineTreeLabs/archimedes/blob/5a5b82dc3ee82547c58667f68179136a9d0e2914/src/archimedes/_core/_function/_control_flow.py)
- 학습에 쓰는 법: 롤아웃·칼만 필터·다단 적분을 scan 으로 써서 추적·미분 그래프 크기를 지평선과 무관하게 유지
- 함정: 파이썬 for 로 펼치면 그래프 크기가 지평선에 비례

```
# the compiled ``scan`` is more efficient for long loops because it creates a
# fixed-size computational graph regardless of loop length.
# scan_func = specialized_func.func.mapaccum(length, {"base": unroll})
scan_func = specialized_func.func.fold(length)
```

