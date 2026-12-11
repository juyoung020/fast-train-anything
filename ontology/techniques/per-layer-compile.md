# 모델 전체 대신 트랜스포머 층마다 torch.compile(동일 층 재사용으로 컴파일 시간 단축) (`per-layer-compile`)

- 분류: `jit-compilation`
- 병목: `developer-time`, `recompilation`
- 사용 저장소: 1개

## 사례

### [meta-pytorch/torchtune](../../analyses/meta-pytorch__torchtune.md)

- 근거: [torchtune/training/_compile.py · compile_model](https://github.com/meta-pytorch/torchtune/blob/adf8db3311f433ad0cf1cd4cf2792e9aa284ea52/torchtune/training/_compile.py)
- 학습에 쓰는 법: 같은 블록이 반복되는 정책망·월드모델은 블록 단위로 컴파일해 시작 지연을 줄인다
- 함정: 첫 스텝이 느림(로그로 경고)

```
Utility to compile a transformer model inplace. On PyTorch nightlies we use per-layer compile
to reduce compile times. Otherwise we compile the full model, which takes longer.
m.compile(backend=backend)
```

