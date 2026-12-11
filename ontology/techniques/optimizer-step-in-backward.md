# 파라미터별 기울기가 나오자마자 옵티마이저 스텝을 걸고 기울기 버퍼 해제 (`optimizer-step-in-backward`)

- 분류: `memory-saving`
- 병목: `memory-capacity`, `optimizer-state-memory`
- 사용 저장소: 2개

다른 이름: register_post_accumulate_grad_hook 으로 층별 즉시 갱신(기울기 버퍼 제거) / 파라미터별 기울기가 나오자마자 옵티마이저 스텝을 걸고 기울기 버퍼 해제

## 사례

### [jiaweizzhao/GaLore](../../analyses/jiaweizzhao__GaLore.md)

- 근거: [README.md · Save weight gradient memory using per-layer weight updates](https://github.com/jiaweizzhao/GaLore/blob/2cc66f88cce189e505affbb91042a8e77f5bf4e9/README.md)
- 학습에 쓰는 법: 단일 GPU 사전학습에서 기울기 전체를 동시에 들고 있지 않는다
- 함정: 그래디언트 누적·전역 기울기 클리핑과 양립 어려움

```
def optimizer_hook(p):
    optimizer_dict[p].step()
    optimizer_dict[p].zero_grad()
p.register_post_accumulate_grad_hook(optimizer_hook)
```

### [meta-pytorch/torchtune](../../analyses/meta-pytorch__torchtune.md)

- 근거: [docs/source/tutorials/memory_optimizations.rst · Fusing Optimizer Step into Backward Pass (OptimizerInBackward)](https://github.com/meta-pytorch/torchtune/blob/adf8db3311f433ad0cf1cd4cf2792e9aa284ea52/docs/source/tutorials/memory_optimizations.rst)
- 학습에 쓰는 법: 전체 파인튜닝에서 모든 기울기를 동시에 들고 있는 피크를 없앤다
- 함정: 그래디언트 누적과 함께 쓸 수 없음(gradient_accumulation_steps=1)
- 함정: LoRA 처럼 학습 파라미터가 적으면 효과 미미

