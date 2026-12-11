# 학습 중 poly(1/t 계열)·EMA 가중치 평균을 별도 state_dict 로 유지 (`online-weight-averaging`)

- 분류: `optimizer-design`
- 병목: `sample-efficiency`, `wallclock-eval-cost`
- 사용 저장소: 1개

## 사례

### [mlfoundations/open_lm](../../analyses/mlfoundations__open_lm.md)

- 근거: [open_lm/utils/averaging_utils.py · Averager.update](https://github.com/mlfoundations/open_lm/blob/9bb92ef1689333534b7057942a20d18a46d1fa52/open_lm/utils/averaging_utils.py)
- 학습에 쓰는 법: lr 감쇠 없이도 평균 가중치로 좋은 체크포인트를 얻는다 — Schedule-Free 의 외부 평균판.
- 함정: 평균 모델 메모리 추가(파라미터 1벌씩)

```
# poly: av.add_(model_sd[k] - av, alpha=(eta + 1) / (eta + t))
av_sd[av_sd_k].mul_(self.gamma).add_(model_sd[k], alpha=1 - self.gamma)
```

