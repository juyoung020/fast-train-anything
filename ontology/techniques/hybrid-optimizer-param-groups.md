# 파라미터 종류별 옵티마이저 분리(은닉 2D=Muon, 임베딩·헤드·게인·바이어스=AdamW) (`hybrid-optimizer-param-groups`)

- 분류: `optimizer-design`
- 병목: `developer-time`, `sample-efficiency`
- 사용 저장소: 3개

다른 이름: multi_transform/masked — 파라미터 라벨별로 다른 변환(행렬=Muon, 나머지=Adam) / 파라미터 종류별 옵티마이저 분리(2D 은닉=Muon, embed·lm_head·1D=AdamW) / 파라미터 종류별 옵티마이저 분리(은닉 2D=Muon, 임베딩·헤드·게인·바이어스=AdamW)

## 사례

### [KellerJordan/Muon](../../analyses/KellerJordan__Muon.md)

- 근거: [muon.py · MuonWithAuxAdam](https://github.com/KellerJordan/Muon/blob/f98f1cacc0263b04290753e32be8d498c1efc806/muon.py)
- 학습에 쓰는 법: 옵티마이저 하나로 두 규칙을 돌려 step() 호출을 하나로 유지; 정책·가치망의 은닉층만 Muon, 입출력층은 Adam.
- 함정: 첫 conv 필터·임베딩·출력 헤드에 Muon을 쓰면 성능이 떨어진다고 명시 — 반드시 그룹 분리
- 함정: 그룹 키를 assert 로 엄격 검사(lr·momentum·weight_decay·use_muon 외 키 금지)

```
adam_groups = [dict(params=head_params, lr=0.22), dict(params=embed_params, lr=0.6), dict(params=scalar_params, lr=0.04)]
muon_group = dict(params=hidden_matrix_params, lr=0.05, momentum=0.95, use_muon=True)
```

### [MoonshotAI/Moonlight](../../analyses/MoonshotAI__Moonlight.md)

- 근거: [examples/toy_train.py · get_optimizer](https://github.com/MoonshotAI/Moonlight/blob/c2ad5b20c605086526a179d36901bfc41b52b44b/examples/toy_train.py)
- 학습에 쓰는 법: 이름 규칙(embed_tokens, lm_head)과 ndim 으로 자동 분류.

### [google-deepmind/optax](../../analyses/google-deepmind__optax.md)

- 근거: [optax/transforms/_combining.py · partition](https://github.com/google-deepmind/optax/blob/c285edbf5f66c6a99758dda3e8a75513b6dd1cc5/optax/transforms/_combining.py), [optax/transforms/_masking.py · masked](https://github.com/google-deepmind/optax/blob/c285edbf5f66c6a99758dda3e8a75513b6dd1cc5/optax/transforms/_masking.py)
- 학습에 쓰는 법: Muon+AdamW 혼합.

