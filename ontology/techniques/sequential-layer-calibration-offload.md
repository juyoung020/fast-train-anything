# 보정을 층 하나씩 GPU 에 올려 수행, 첫 층 입력은 Catcher 로 가로채고 압축된 층의 출력을 다음 층 입력으로(나머지는 CPU) (`sequential-layer-calibration-offload`)

- 분류: `memory-saving`
- 병목: `correctness-risk`, `memory-capacity`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [IST-DASLab/sparsegpt](../../analyses/IST-DASLab__sparsegpt.md)

- 근거: [opt.py · opt_sequential (Catcher, register_forward_hook, inps/outs swap)](https://github.com/IST-DASLab/sparsegpt/blob/147d2159dc4f3e9f73e47b32c04d7b3708f44436/opt.py)
- 학습에 쓰는 법: 단일 GPU 메모리보다 큰 모델의 보정·증류도 층 단위 스트리밍으로 처리
- 함정: 압축 후 다시 순전파해 outs 를 만들어야 오차 누적을 다음 층이 보정함(압축 전 출력을 쓰면 안 됨)

```
layers[0] = Catcher(layers[0])
for i in range(len(layers)):
    layer = layers[i].to(dev)
    ... handles.append(subset[name].register_forward_hook(add_batch(name)))
    layers[i] = layer.cpu(); torch.cuda.empty_cache()
    inps, outs = outs, inps
```

