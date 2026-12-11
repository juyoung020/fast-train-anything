# 반복 스텝 사이 첫 블록 출력 잔차의 상대 변화가 임계값 미만이면 나머지 블록 계산을 건너뛰고 캐시한 잔차를 더함 (`first-block-residual-cache`)

- 분류: `model-reduction`
- 병목: `compute-bound`, `wallclock-eval-cost`
- 사용 저장소: 1개

## 사례

### [nunchux-ai/nunchaku](../../analyses/nunchux-ai__nunchaku.md)

- 근거: [nunchaku/caching/fbcache.py · are_two_tensors_similar / apply_prev_hidden_states_residual](https://github.com/nunchux-ai/nunchaku/blob/302e0e97024ebd68688fe890e5df83731edf7b54/nunchaku/caching/fbcache.py)
- 학습에 쓰는 법: 연속 스텝 입력이 거의 같은 반복 계산(확산 샘플링·느린 관측 변화)에서 값비싼 뒷단 계산을 조건부 생략
- 함정: 결과를 바꾸는 근사 — 임계값별 품질 검증 필요
- 함정: is_similar 를 파이썬 if 로 쓰면 스텝마다 호스트 동기화(추정)

```
mean_diff = (t1 - t2).abs().mean()
mean_t1 = t1.abs().mean()
diff_ratio = mean_diff / mean_t1
is_similar = diff_ratio < threshold
```

