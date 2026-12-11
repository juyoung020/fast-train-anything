# 모멘텀 업데이트를 Newton-Schulz 5차 반복으로 직교화(bf16, SVD 없음) (`newton-schulz-orthogonalized-update`)

- 분류: `optimizer-design`
- 병목: `compute-bound`, `iteration-count`, `launch-overhead`
- 사용 저장소: 2개 · 씨앗 목록에 없는 새 기법

다른 이름: Newton-Schulz 5차 직교화를 torch.compile 로 융합 / 모멘텀 업데이트를 Newton-Schulz 5차 반복으로 직교화(bf16, SVD 없음)

## 사례

### [KellerJordan/Muon](../../analyses/KellerJordan__Muon.md)

- 근거: [muon.py · zeropower_via_newtonschulz5](https://github.com/KellerJordan/Muon/blob/f98f1cacc0263b04290753e32be8d498c1efc806/muon.py)
- 효과: claim: GPT-2 small 스피드런 1.35배, CIFAR-10 94% 3.3→2.6 A100초; source: README.md; conditions: modded-nanogpt·airbench 레시피 안
- 학습에 쓰는 법: 트랜스포머·CNN 은닉 가중치 업데이트에 적용해 같은 손실을 더 적은 스텝으로 도달. 행렬곱 3개×5회라 GEMM 비용만 추가되고 bf16 텐서코어로 돈다.
- 함정: 계수는 0 근처 기울기를 최대로 키워 반복 5회로 끝내도록 고른 것 — 특이값이 1로 수렴하지 않고 약 0.5~1.5 범위(US'V^T). 정확한 극분해가 필요한 용도엔 부적합
- 함정: 넓은 쪽으로 전치해 X@X^T 를 작은 정사각으로 만든다(행>열이면 .mT). 전치를 빠뜨리면 matmul 비용이 커짐
- 함정: Frobenius 노름으로 나눠 스펙트럴 노름 ≤1 보장 — 이 정규화 없으면 bf16 반복이 발산

```
a, b, c = (3.4445, -4.7750,  2.0315)
X = G.bfloat16()
if G.size(-2) > G.size(-1): X = X.mT
X = X / (X.norm(dim=(-2, -1), keepdim=True) + 1e-7)
for _ in range(steps):
    A = X @ X.mT
    B = b * A + c * A @ A
    X = a * X + B @ X
```

### [MoonshotAI/Moonlight](../../analyses/MoonshotAI__Moonlight.md)

- 근거: [examples/toy_train.py · zeropower_via_newtonschulz5](https://github.com/MoonshotAI/Moonlight/blob/c2ad5b20c605086526a179d36901bfc41b52b44b/examples/toy_train.py)
- 학습에 쓰는 법: 원소 연산(스케일·덧셈)을 matmul 사이에 융합해 커널 수를 줄인다.
- 함정: @torch.compile 을 붙인 함수는 형상마다 재컴파일 — 행렬 형상 종류가 많으면 컴파일 시간 증가

