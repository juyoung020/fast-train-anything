# HQQ — 보정 데이터 없이 영점(zero)을 lp(p<1) 노름 축소 연산자 기반 반이차 교대 최적화로 20회 갱신, β 를 κ 배씩 키움 (`hqq-zero-point-shrinkage`)

- 분류: `quantization`
- 병목: `correctness-risk`, `preprocessing-cost`
- 사용 저장소: 1개

## 사례

### [huggingface/optimum-quanto](../../analyses/huggingface__optimum-quanto.md)

- 근거: [optimum/quanto/tensor/optimizers/hqq_optimizer.py · shrink_lp_op / HqqOptimizer.optimize](https://github.com/huggingface/optimum-quanto/blob/d0b252b64a93df68594cf8674818df509737c77b/optimum/quanto/tensor/optimizers/hqq_optimizer.py)
- 학습에 쓰는 법: 보정 롤아웃 없이 학습 끝난 정책을 즉시 저비트화할 때 데이터 없는 영점 최적화
- 함정: 반복마다 float(torch.abs(base - base_q).mean()) 로 호스트 동기화 — 대형 모델 양자화 시간 증가(추정)

```
return torch.sign(x) * torch.nn.functional.relu(
    torch.abs(x) - (1.0 / beta) * torch.pow(torch.abs(x), lp_norm - 1))
e = shrink_lp_op(error, beta, self.lp_norm)
hqq_shift = torch.mean(base_q._data * scale - (base - e), axis=mean_axis, keepdim=True)
beta *= self.kappa
```

