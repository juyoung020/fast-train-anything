# 체크포인트 로드·런타임 초기화·컴파일·워밍업은 측정 밖, 대신 setup_wall_time_seconds 로 따로 보고, 정밀도·배치·워밍업 수·소프트웨어 버전 선언 (`setup-warmup-outside-timer`)

- 분류: `measurement`
- 병목: `measurement-error`, `preprocessing-cost`, `recompilation`
- 사용 저장소: 3개

다른 이름: 매 실행 전·후 준비/정리 명령(캐시 비우기, 상태 리셋)을 측정 밖에서 실행하고 그 시간은 반복 수 계산에만 반영 / 입력 준비(setup)를 측정에서 빼고 배치 크기를 골라 실행하는 iter_batched / 체크포인트 로드·런타임 초기화·컴파일·워밍업은 측정 밖, 대신 setup_wall_time_seconds 로 따로 보고, 정밀도·배치·워밍업 수·소프트웨어 버전 선언

## 사례

### [FluidsBench/fluidsbench-submission](../../analyses/FluidsBench__fluidsbench-submission.md)

- 근거: [METHODOLOGY.md · setup_wall_time_seconds / warmup_cases](https://github.com/FluidsBench/fluidsbench-submission/blob/b5c75604fdb9ad8bf0654dba8c28e146ef3d62af/METHODOLOGY.md)
- 학습에 쓰는 법: 컴파일·초기화 비용을 숨기지도 섞지도 않고 별도 숫자로 남긴다.

### [bheisler/criterion.rs](../../analyses/bheisler__criterion.rs.md)

- 근거: [src/bencher.rs · Bencher::iter_batched, BatchSize](https://github.com/bheisler/criterion.rs/blob/3dbc6c618acb48885066422d81d50729aa17b2b7/src/bencher.rs)
- 학습에 쓰는 법: 환경 리셋·버퍼 복사는 측정에서 빼고 스텝 함수만 잰다
- 함정: PerIteration은 타이머 호출 오버헤드가 섞임, 큰 입력은 LargeInput으로 메모리 제한

```
b.iter_batched(|| data.clone(), |mut data| sort(&mut data), BatchSize::SmallInput)
```

### [sharkdp/hyperfine](../../analyses/sharkdp__hyperfine.md)

- 근거: [src/benchmark/mod.rs · run_preparation_command, run_conclusion_command, runs_in_min_time](https://github.com/sharkdp/hyperfine/blob/c5161524980522320c7d3425e714cc0965a869a5/src/benchmark/mod.rs)
- 학습에 쓰는 법: 데이터 로더 콜드/핫 시작 비교 때 준비 단계로 페이지 캐시 상태를 통제
- 함정: 콜드 캐시 측정은 --prepare 'sync; echo 3 > /proc/sys/vm/drop_caches'

