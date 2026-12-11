# 복잡도 추정으로 무작위 SVD 를 자동 선택 (`randomized-svd-auto-switch`)

- 분류: `linear-algebra`
- 병목: `algorithmic-complexity`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [mathLab/ATHENA](../../analyses/mathLab__ATHENA.md)

- 근거: [athena/subspaces.py · Subspaces._check_rsvd](https://github.com/mathLab/ATHENA/blob/bfd14a1bdad66bfac8b34164ee5603bdbf74bdad/athena/subspaces.py)
- 학습에 쓰는 법: 큰 스냅숏·기울기 행렬은 크기 문턱을 넘을 때만 무작위 SVD 로 바꾼다.
- 함정: 벡터값 출력(3차원 기울기 텐서)엔 rsvd 미구현

```
svd_complexity = n_samples * n_pars * dim
rsvd_complexity = n_samples * n_pars * np.log(dim) + (n_samples + n_pars) * dim**2
return svd_complexity > rsvd_complexity and (n_samples > 10000 or n_pars > 10000)
```

