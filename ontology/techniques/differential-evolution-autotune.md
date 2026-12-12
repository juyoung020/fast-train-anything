# 커널 하나에서 자동 도출한 설정 공간(블록·루프순서·L2 그룹·언롤·워프특화·스테이지·다중버퍼·인덱싱·PID 매핑)을 차분 진화(개체 40 (`differential-evolution-autotune`)

- 분류: `autotuning`
- 병목: `compute-bound`, `developer-time`, `memory-bandwidth`
- 사용 저장소: 1개

다른 이름: 커널 하나에서 자동 도출한 설정 공간(블록·루프순서·L2 그룹·언롤·워프특화·스테이지·다중버퍼·인덱싱·PID 매핑)을 차분 진화(개체 40, 세대 20, 교차율 0.8)로 탐색

## 사례

### [pytorch/helion](../../analyses/pytorch__helion.md)

- 근거: [helion/autotuner/differential_evolution.py · DifferentialEvolutionSearch](https://github.com/pytorch/helion/blob/17a8d6d2ddd6f2b34f2a4e3b7de4f5734609cad1/helion/autotuner/differential_evolution.py), [helion/autotuner/config_spec.py · ConfigSpec](https://github.com/pytorch/helion/blob/17a8d6d2ddd6f2b34f2a4e3b7de4f5734609cad1/helion/autotuner/config_spec.py)
- 학습에 쓰는 법: 학습 루프의 핫 커널을 Helion 으로 쓰고 한 번 튜닝한 설정을 고정해 재사용
- 함정: 첫 실행 자동 조정에 수 분 걸림 — 결과 설정을 config= 로 고정해 배포

```
[0s] Starting DifferentialEvolutionSearch with population=40, generations=20, crossover_rate=0.8
```

