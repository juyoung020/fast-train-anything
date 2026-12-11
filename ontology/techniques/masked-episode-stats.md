# 에피소드 리턴·길이를 done 곱셈 마스크로 장치에서 누적(파이썬 콜백 없는 통계) (`masked-episode-stats`)

- 분류: `postprocessing-reduction`
- 병목: `host-sync`, `postprocessing-cost`
- 사용 저장소: 1개

## 사례

### [luchris429/purejaxrl](../../analyses/luchris429__purejaxrl.md)

- 근거: [purejaxrl/wrappers.py · LogWrapper.step](https://github.com/luchris429/purejaxrl/blob/31756b197773a52db763fdbe6d635e4b46522a73/purejaxrl/wrappers.py)
- 학습에 쓰는 법: 로그용 통계를 env 상태에 넣어 jit 안에서 갱신, 출력은 업데이트마다 한 번만

```
episode_returns=new_episode_return * (1 - done),
returned_episode_returns=state.returned_episode_returns * (1 - done) + new_episode_return * done,
```

