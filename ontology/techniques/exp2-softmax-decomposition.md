# softmax를 max 감산 → x/ln2 → exp2 → 합 역수 곱으로 분해(가속기 기본 연산에 맞춤) (`exp2-softmax-decomposition`)

- 분류: `precision`
- 병목: `instruction-throughput`, `numerical-drift`
- 사용 저장소: 1개

## 사례

### [apple-aiml-research/ml-stable-diffusion](../../analyses/apple-aiml-research__ml-stable-diffusion.md)

- 근거: [python_coreml_stable_diffusion/attention.py · softmax (SPLIT_SOFTMAX)](https://github.com/apple-aiml-research/ml-stable-diffusion/blob/ea2805dc1945be20561c77e5f6d1d9a5a637cda2/python_coreml_stable_diffusion/attention.py)
- 학습에 쓰는 법: 커스텀 커널의 softmax는 exp2 + 역수 곱(나눗셈 대신)으로 쓰고 max 감산으로 FP16 오버플로 방지
- 함정: 기본값 SPLIT_SOFTMAX=False — 장치에서 이득을 확인한 뒤 켬

```
max_x = x.max(dim=dim, keepdim=True).values
x -= max_x
scaled_x = x * (1 / math.log(2))
exp_act = torch.exp2(scaled_x)
exp_sum_inv = 1 / exp_act.sum(dim=dim, keepdims=True)
return exp_act * exp_sum_inv
```

