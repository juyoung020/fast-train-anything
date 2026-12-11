# 캐시 상태·요청 크기·큐 깊이·커밋까지 기록하는 최소 보고서 (`bench-record-provenance`)

- 분류: `measurement`
- 병목: `measurement-error`
- 사용 저장소: 5개

다른 이름: --batches 정상상태 처리량 JSON 에 git 리비전·환경 기록 / bench 결과에 CPU 모델·스레드 수·OS 를 남기고 report(markdown+SVG 카드)는 저장된 bench 로만, 안드로이드 장치 증거는 별도 절 / 내보내기마다 장비·패키지 버전·연산 개수를 turnkey_stats.yaml 로 기록 / 벤치 결과 JSON 에 git 리비전·CPU·스레드 수 기록, 두 기록 비교 / 캐시 상태·요청 크기·큐 깊이·커밋까지 기록하는 최소 보고서

## 사례

### [EL4CTEO/fast-anything](../../analyses/EL4CTEO__fast-anything.md)

- 근거: [src/bench.rs · Scope::here / cpu_model](https://github.com/EL4CTEO/fast-anything/blob/27cb75353acedd90265336cb78297d2052f60275/src/bench.rs), [src/report.rs · report](https://github.com/EL4CTEO/fast-anything/blob/27cb75353acedd90265336cb78297d2052f60275/src/report.rs)
- 학습에 쓰는 법: 학습 속도 보고에 장비 정보를 항상 붙인다
- 함정: ART 시간과 호스트 시간은 비교하지 않음

### [JustVugg/colibri](../../analyses/JustVugg__colibri.md)

- 근거: [docs/benchmarking.md · Minimum viable report](https://github.com/JustVugg/colibri/blob/3f367b9bd0b426db1856948c0df94219e1b1a0b7/docs/benchmarking.md)
- 학습에 쓰는 법: 데이터 로딩 벤치는 콜드/웜 캐시를 명시하고 실제 접근 패턴(블록 크기·동시성)으로 잰다.
- 함정: 같은 디스크에서 방법에 따라 75 MB/s ~ 3683 MB/s — 웜 페이지 캐시를 장치 성능으로 착각

### [giovannicatalani/jax-rans](../../analyses/giovannicatalani__jax-rans.md)

- 근거: [scripts/benchmark.py · --batches JSON output](https://github.com/giovannicatalani/jax-rans/blob/f3e67e8042f6993f1f1fccf4c7dc5b788c7f97c9/scripts/benchmark.py)
- 학습에 쓰는 법: 벤치 결과 파일마다 커밋·장비 정보를 남겨 회귀 비교.

### [onnx/models](../../analyses/onnx__models.md)

- 근거: [Computer_Vision/efficientnet_b0_Opset17_timm/turnkey_stats.yaml · system_info / onnx_ops_counter / completed_build_stages](https://github.com/onnx/models/blob/c5cae0f1942c8d7727372c7b1f6b485aa39e4421/Computer_Vision/efficientnet_b0_Opset17_timm/turnkey_stats.yaml)
- 학습에 쓰는 법: 정책 내보내기·추론 벤치 결과에 장비·버전·연산 구성을 함께 저장해 재현성을 확보한다.

### [radarsimx/radarsimpy](../../analyses/radarsimx__radarsimpy.md)

- 근거: [benchmarks/bench_sbr.py · --out baseline.json / --compare](https://github.com/radarsimx/radarsimpy/blob/ed8310e6a2c0d6d77675cc278e8413c08448d807/benchmarks/bench_sbr.py), [benchmarks/baseline/gpu_after.json · environment.radarsimpy_rev / radarsimcpp_rev](https://github.com/radarsimx/radarsimpy/blob/ed8310e6a2c0d6d77675cc278e8413c08448d807/benchmarks/baseline/gpu_after.json)
- 학습에 쓰는 법: 학습 처리량 측정도 커밋·장비·스레드 설정을 결과 JSON 에 함께 기록해 커밋 간 비교
- 함정: OpenMP 런타임은 병렬 구역 사이 spin-wait 하므로 CPU 시간은 유효 작업이 아님 — 벽시계로 판단(bench_sbr.py docstring)

