# 목표보다 많은 그룹을 과샘플링하고 완료 그룹이 차면 나머지를 중단, 접두사를 저장해 다음 롤아웃에 이어 생성 (`oversample-partial-rollout`)

- 분류: `async-pipelining`
- 병목: `gpu-idle`, `straggler`, `tail-latency`
- 사용 저장소: 1개

## 사례

### [THUDM/slime](../../analyses/THUDM__slime.md)

- 근거: [docs/en/advanced/rollout-scheduling.md · What partial rollout saves (--partial-rollout, --over-sampling-batch-size)](https://github.com/THUDM/slime/blob/8ec3d9edd9d19ac08e989770dad502f9e3d4db89/docs/en/advanced/rollout-scheduling.md)
- 학습에 쓰는 법: 느린 그룹 하나 때문에 배치 전체가 기다리는 꼬리를 잘라내되 생성한 토큰은 버리지 않는다
- 함정: 여러 버전으로 생성된 응답은 토큰별 실제 생성 정책 로그확률로 중요도 비율을 계산해야 함
- 함정: 접두사 손실 마스킹은 학습 신호를 줄이며 완전한 온폴리시를 회복하지 못함
- 함정: 과샘플링 여유가 없으면 저장할 부분 작업도 거의 없음

```
q(y|x) = prod_{t<=k} q_{v0}(y_t|...) * prod_{t>k} q_{v1}(y_t|...)
--mask-offpolicy-in-partial-rollout sets loss masks of an existing prefix to zero on continuation
```

