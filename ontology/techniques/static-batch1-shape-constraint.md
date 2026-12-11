# NPU 컴파일은 배치 1·정적 형상만 — 내보낼 때 더미 입력 배치 1로 고정하고 입력 이름 일치 확인 (`static-batch1-shape-constraint`)

- 분류: `verification`
- 병목: `correctness-risk`, `developer-time`
- 사용 저장소: 1개

## 사례

### [DEEPX-AI/dx-compiler](../../analyses/DEEPX-AI__dx-compiler.md)

- 근거: [.deepx/memory/common_pitfalls.md · 1. Batch Size Must Be 1 / 4. Dynamic Shapes Not Supported](https://github.com/DEEPX-AI/dx-compiler/blob/3213281dc77030eeaf4d9d12c058d303a1c7ac05/.deepx/memory/common_pitfalls.md)
- 학습에 쓰는 법: 보드용 정책 내보내기 스크립트에 배치 1·정적 형상·입력 이름 검사를 넣는다
- 함정: onnx-simplifier 후 입력 이름이 바뀔 수 있음 — config inputs 키 재확인

```
for inp in model.graph.input:
    shape = [d.dim_value for d in inp.type.tensor_type.shape.dim]
    assert shape[0] == 1
```

