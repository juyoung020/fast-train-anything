# Gram 행렬 행 노름(AOL)으로 사전 스케일하고 그 Gram 을 첫 반복에 재사용해 5회→4회 (`gram-prescale-skip-iteration`)

- 분류: `optimizer-design`
- 병목: `compute-bound`, `iteration-count`
- 사용 저장소: 2개

다른 이름: AOL 첫 반복 재스케일(행 합 역제곱근)로 NS 반복 수 절감 / Gram 행렬 행 노름(AOL)으로 사전 스케일하고 그 Gram 을 첫 반복에 재사용해 5회→4회

## 사례

### [google-deepmind/optax](../../analyses/google-deepmind__optax.md)

- 근거: [optax/contrib/_muon.py · _aol_first_newton_schulz_iteration](https://github.com/google-deepmind/optax/blob/c285edbf5f66c6a99758dda3e8a75513b6dd1cc5/optax/contrib/_muon.py)
- 학습에 쓰는 법: NS 4회로 줄이기.

### [microsoft/dion](../../analyses/microsoft__dion.md)

- 근거: [dion/newton_schulz_triton.py · newton_schulz_triton_fast](https://github.com/microsoft/dion/blob/7692479288f928a3d61d1cc58137b4dbe4f71000/dion/newton_schulz_triton.py)
- 학습에 쓰는 법: 직교화 GEMM 한 회차(약 20%) 절감.
- 함정: 계수는 유전 알고리즘으로 찾은 4단 다항(flash-newton-schulz) — 5단 계수와 섞으면 안 됨

```
ns_line_1(X, out=A)
s = torch.rsqrt(torch.clamp_min(A.abs().sum(dim=-1), min=eps))
X = X * s.unsqueeze(-1)
A = A * s.unsqueeze(-1) * s.unsqueeze(-2)   # Gram 재계산 없이 재사용
```

