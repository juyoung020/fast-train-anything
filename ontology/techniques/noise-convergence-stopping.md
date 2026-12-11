# 상대 표준편차 0.5% 또는 잡음 안정화(창 64)·엔트로피 기울기 수렴 시 샘플링 종료 (`noise-convergence-stopping`)

- 분류: `measurement`
- 병목: `measurement-error`, `wallclock-eval-cost`
- 사용 저장소: 1개

## 사례

### [NVIDIA/nvbench](../../analyses/NVIDIA__nvbench.md)

- 근거: [nvbench/detail/stdrel_criterion.cxx · stdrel_criterion::do_is_finished](https://github.com/NVIDIA/nvbench/blob/7ec2272b9199647f82f5021d74d545b2244678b9/nvbench/detail/stdrel_criterion.cxx), [nvbench/detail/entropy_criterion.cxx · entropy_criterion::do_add_measurement](https://github.com/NVIDIA/nvbench/blob/7ec2272b9199647f82f5021d74d545b2244678b9/nvbench/detail/entropy_criterion.cxx)
- 학습에 쓰는 법: 학습 스텝 시간 벤치도 고정 반복 수 대신 '잡음이 수렴할 때까지' 재서 시간과 신뢰도를 같이 확보
- 함정: 본질적으로 잡음 많은 벤치는 0.5%에 영원히 못 가므로 잡음 안정화 검사로 끝냄
- 함정: 최소 측정 시간 0.5초 미만이면 종료 안 함

```
{{"max-noise", 0.005}, // 0.5% stdrel
 {"min-time", 0.5}}    // 0.5 seconds
// 잡음이 목표보다 높아도 마지막 64개 잡음값이 안정되면 종료
entropy_criterion: {"max-angle", 0.048}, {"min-r2", 0.36}
// 정렬 벡터 lower_bound 빈도표 — unordered_map보다 약 3배 빠름
```

