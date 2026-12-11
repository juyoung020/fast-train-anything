# 카운터가 모자라면 그룹을 쪼개 다중화(오차 감수)하거나, 재현 가능한 작업이면 다중화 없이 여러 번 재실행 (`counter-multiplex-vs-rerun`)

- 분류: `measurement`
- 병목: `measurement-error`
- 사용 저장소: 1개

## 사례

### [andikleen/pmu-tools](../../analyses/andikleen__pmu-tools.md)

- 근거: [toplev.py · execute_no_multiplex, split_groups, --no-multiplex](https://github.com/andikleen/pmu-tools/blob/2568760ffc9394ddaa7a71f0c39930e780cf2dca/toplev.py)
- 학습에 쓰는 법: 학습 스텝처럼 반복적인 작업은 고정 시드 스텝 N개를 여러 번 돌려 다중화 없이 카운터 수집
- 함정: 상위 레벨일수록 다중화로 덜 정확, 같은 일을 반복하는 프로그램에서 가장 잘 맞음

```
# 다중화는 정상 상태가 아닌 작업에서 측정 오차를 냄
# 재현성 높은 커널이면 --no-multiplex: 모든 데이터가 모일 때까지 작업을 반복 실행
```

