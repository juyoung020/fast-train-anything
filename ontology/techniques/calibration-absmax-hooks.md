# forward hook 으로 모든 Linear 입력의 채널별 max|X| 를 보정 데이터 512개에 걸쳐 누적 (`calibration-absmax-hooks`)

- 분류: `diagnose`
- 병목: `correctness-risk`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [mit-han-lab/smoothquant](../../analyses/mit-han-lab__smoothquant.md)

- 근거: [smoothquant/calibration.py · get_act_scales](https://github.com/mit-han-lab/smoothquant/blob/c61476d728e42ae0d8a35e7e78494edcac3237b5/smoothquant/calibration.py)
- 학습에 쓰는 법: 롤아웃 관측 분포로 보정해야 RL 정책의 저정밀 추론이 안정
- 함정: 보정 데이터가 실제 입력 분포와 다르면 스케일이 틀어짐(기본 pile 검증셋 512개·길이 512)

```
comming_max = torch.max(tensor, dim=0)[0].float().cpu()
act_scales[name] = torch.max(act_scales[name], comming_max)
```

