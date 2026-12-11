# 행렬 업데이트 RMS를 AdamW 수준(0.2~0.4)으로 맞추는 형상별 lr 보정 (`update-rms-shape-scaling`)

- 분류: `optimizer-design`
- 병목: `developer-time`, `sample-efficiency`
- 사용 저장소: 3개

다른 이름: scale_by_shape — 폭 전이(sqrt(out/in)) 또는 RMS 일치(0.2·sqrt(max)) 스케일 / 업데이트 크기를 행렬 형상(fan_out/fan_in)으로 보정해 학습률을 폭에 무관하게 / 행렬 업데이트 RMS를 AdamW 수준(0.2~0.4)으로 맞추는 형상별 lr 보정

## 사례

### [KellerJordan/Muon](../../analyses/KellerJordan__Muon.md)

- 근거: [muon.py · muon_update](https://github.com/KellerJordan/Muon/blob/f98f1cacc0263b04290753e32be8d498c1efc806/muon.py)
- 학습에 쓰는 법: 모델 폭을 키워도 lr 재튜닝을 줄이는 내장 muP식 보정.
- 함정: README: lr 은 '업데이트당 스펙트럴 노름 단위' — AdamW lr 과 숫자 스케일이 다르다(기본 0.02)

```
update = zeropower_via_newtonschulz5(update, steps=ns_steps)
update *= max(1, update.size(-2) / update.size(-1))**0.5
```

### [MoonshotAI/Moonlight](../../analyses/MoonshotAI__Moonlight.md)

- 근거: [examples/toy_train.py · Muon.adjust_lr_for_muon](https://github.com/MoonshotAI/Moonlight/blob/c2ad5b20c605086526a179d36901bfc41b52b44b/examples/toy_train.py)
- 효과: claim: AdamW 하이퍼파라미터(lr·wd)를 Muon에 그대로 재사용, 스케일링 법칙상 FLOPs 약 52%; source: README.md; conditions: compute-optimal 학습
- 학습에 쓰는 법: 기존 AdamW 레시피를 가진 학습에서 Muon 으로 갈아탈 때 lr 재탐색 없이 같은 lr·wd 를 쓰게 한다.
- 함정: 직교 행렬의 RMS 는 1/sqrt(max(A,B)) 이므로 sqrt(max) 를 곱해 RMS≈0.2 로 맞춘 것 — KellerJordan 판(max(1,A/B)^0.5)과 lr 숫자 스케일이 완전히 다르다
- 함정: README 경고: 작은 배치·사전학습 모델 파인튜닝에선 잘 안 될 수 있음(미검증)

```
A, B = param_shape[:2]
adjusted_ratio = 0.2 * math.sqrt(max(A, B))
adjusted_lr = lr * adjusted_ratio
```

### [google-deepmind/optax](../../analyses/google-deepmind__optax.md)

- 근거: [optax/contrib/_muon.py · scale_by_shape](https://github.com/google-deepmind/optax/blob/c285edbf5f66c6a99758dda3e8a75513b6dd1cc5/optax/contrib/_muon.py)
- 학습에 쓰는 법: AdamW lr 를 Muon 그룹에 그대로 쓰기.

