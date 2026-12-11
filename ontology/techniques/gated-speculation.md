# 이득일 때만 켜는 추측 실행(MTP 초안 + 손익 게이트) (`gated-speculation`)

- 분류: `speculative-decoding`
- 병목: `iteration-count`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [JustVugg/colibri](../../analyses/JustVugg__colibri.md)

- 근거: [README.md · Speculation that earns its keep](https://github.com/JustVugg/colibri/blob/3f367b9bd0b426db1856948c0df94219e1b1a0b7/README.md)
- 효과: claim: Qwen3.6 CUDA 99.7–104.5 → 115.8–120.1 tok/s, 같은 출력; source: README.md; conditions: RTX PRO 4000 등
- 학습에 쓰는 법: 추정: 학습 루프에서도 결과 동일한 투기적 실행(예 다음 롤아웃 선계산)은 손익을 측정해 조건부로만 켠다.
- 함정: DeepSeek V4 처럼 초안 비용이 더 크면 끔

