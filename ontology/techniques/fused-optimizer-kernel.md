# 파라미터·기울기·모멘텀을 한 번 읽고 한 번 쓰는 원소별 Triton 융합 업데이트 (`fused-optimizer-kernel`)

- 분류: `kernel-fusion`
- 병목: `launch-overhead`, `memory-bandwidth`
- 사용 저장소: 3개

다른 이름: Adam 의 m·v·p 갱신·편향 보정·가중치 감쇠·기울기 역스케일을 원소당 한 번 로드/스토어로 융합(ILP 4) / torch.optim.AdamW(fused=True) — 파라미터 전체를 하나의 융합 커널로 갱신 / 파라미터·기울기·모멘텀을 한 번 읽고 한 번 쓰는 원소별 Triton 융합 업데이트

## 사례

### [NVIDIA/apex](../../analyses/NVIDIA__apex.md)

- 근거: [csrc/multi_tensor_adam.cu · AdamFunctor (ILP=4, r_g/r_p/r_m/r_v 레지스터)](https://github.com/NVIDIA/apex/blob/dd26d1c2da71fe2b93242976c2e1c69b7e4dc991/csrc/multi_tensor_adam.cu)
- 학습에 쓰는 법: 옵티마이저 단계는 순수 메모리형 — 원소당 읽기 4·쓰기 3 을 한 커널로 묶는 것이 상한
- 함정: 정렬이 맞을 때만 벡터 로드 경로(is_aligned) — 아니면 스칼라

```
#define ILP 4
for (i_start = 0; i_start < n && i_start < chunk_size; i_start += blockDim.x * ILP) {
  MATH_T r_g[ILP], r_p[ILP], r_m[ILP], r_v[ILP];   // 레지스터에 4원소씩, 독립 명령으로 지연 숨김
```

### [karpathy/nanoGPT](../../analyses/karpathy__nanoGPT.md)

- 근거: [model.py · configure_optimizers (use_fused)](https://github.com/karpathy/nanoGPT/blob/3adf61e154c3fe3fca428ad6bc3818b27a3b8291/model.py)
- 학습에 쓰는 법: 파라미터 텐서가 많은 모델에서 옵티마이저 런치 수 절감.

### [lucidrains/lion-pytorch](../../analyses/lucidrains__lion-pytorch.md)

- 근거: [lion_pytorch/triton.py · update_fn_kernel](https://github.com/lucidrains/lion-pytorch/blob/e9fbcfa59d126097433838e255e1468b55567658/lion_pytorch/triton.py)
- 학습에 쓰는 법: 대역폭 한계인 원소별 옵티마이저는 읽기·쓰기 바이트 수가 곧 시간 — 연산을 한 커널로 묶어 HBM 왕복을 1회로.
- 함정: autotune 이 같은 커널을 여러 번 실행하므로 제자리 갱신 텐서는 restore_value=['p_ptr','exp_avg_ptr'] 로 복원해야 함 — 빠뜨리면 튜닝 중 파라미터가 여러 번 갱신됨
- 함정: diff=exp_avg−grad 를 공유해 lerp 두 번을 FMA 2개로(update=β1·diff+grad, exp_avg=β2·diff+grad)
- 함정: 텐서마다 커널 1회 — 작은 텐서가 많으면 launch 오버헤드, 이 경우 foreach 판이 나을 수 있음

```
p = p * (1 - lr * wd)
diff = exp_avg - grad
update = diff * beta1 + grad
can_update = update != 0
update_sign = tl.where(update > 0, -lr, lr)
p = p + update_sign * can_update
exp_avg = diff * beta2 + grad
```

