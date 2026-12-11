# 프로파일 작업 id·도구 버전(litert, qairt)·NPU 층 수·피크 메모리 범위를 결과와 함께 저장 (`bench-record-provenance`)

- 분류: `measurement`
- 병목: `correctness-risk`, `measurement-error`
- 사용 저장소: 12개

다른 이름: --batches 정상상태 처리량 JSON 에 git 리비전·환경 기록 / bench 결과에 CPU 모델·스레드 수·OS 를 남기고 report(markdown+SVG 카드)는 저장된 bench 로만, 안드로이드 장치 증거는 별도 절 / 내보내기마다 장비·패키지 버전·연산 개수를 turnkey_stats.yaml 로 기록 / 백엔드별 fit/predict 시간 + 디스패치 오버헤드 + 수치 동등성(RRSE·최대차) + 개발판 vs PyPI v0.8.0 동일성까지 한 문서로 / 버전별 벤치마크 — 출시일 해석 스택(uv --require-hashes) 재구성, 동일 호스트만 차트(혼합 거부), 평균 headline 미보고, 시간·메모리 두 프로브 / 벤치 결과 JSON 에 git 리비전·CPU·스레드 수 기록, 두 기록 비교 / 벤치 실험 스크립트가 CPU 거버너·터보 끄기·CPU 친화도를 고정하고 조건을 기록 / 시스템 JSON(가속기·인터커넥트·호스트 CPU·메모리)과 로그를 결과와 함께 제출 / 작업×백엔드×워크로드별 FPS·VRAM·GPU 사용률·드라이버·git 커밋을 CSV 로 기록 / 체크포인트 원본 SHA-256·사전 평가 선택 규칙·정확한 파라미터 수·학습 장치-시간 기록, 클러스터 이름으로 가속기 추측 금지 / 캐시 상태·요청 크기·큐 깊이·커밋까지 기록하는 최소 보고서 / 프로파일 작업 id·도구 버전(litert, qairt)·NPU 층 수·피크 메모리 범위를 결과와 함께 저장

## 사례

### [EL4CTEO/fast-anything](../../analyses/EL4CTEO__fast-anything.md)

- 근거: [src/bench.rs · Scope::here / cpu_model](https://github.com/EL4CTEO/fast-anything/blob/27cb75353acedd90265336cb78297d2052f60275/src/bench.rs), [src/report.rs · report](https://github.com/EL4CTEO/fast-anything/blob/27cb75353acedd90265336cb78297d2052f60275/src/report.rs)
- 학습에 쓰는 법: 학습 속도 보고에 장비 정보를 항상 붙인다
- 함정: ART 시간과 호스트 시간은 비교하지 않음

### [FluidsBench/fluidsbench-submission](../../analyses/FluidsBench__fluidsbench-submission.md)

- 근거: [METHODOLOGY.md · raw-file SHA-256 and pre-evaluation selection rule](https://github.com/FluidsBench/fluidsbench-submission/blob/b5c75604fdb9ad8bf0654dba8c28e146ef3d62af/METHODOLOGY.md)
- 학습에 쓰는 법: 학습 결과 비교 기록에 체크포인트 해시·선택 규칙을 남겨 사후 선택 편향을 막는다.
- 함정: 테스트 라벨로 튜닝 금지

### [JustVugg/colibri](../../analyses/JustVugg__colibri.md)

- 근거: [docs/benchmarking.md · Minimum viable report](https://github.com/JustVugg/colibri/blob/3f367b9bd0b426db1856948c0df94219e1b1a0b7/docs/benchmarking.md)
- 학습에 쓰는 법: 데이터 로딩 벤치는 콜드/웜 캐시를 명시하고 실제 접근 패턴(블록 크기·동시성)으로 잰다.
- 함정: 같은 디스크에서 방법에 따라 75 MB/s ~ 3683 MB/s — 웜 페이지 캐시를 장치 성능으로 착각

### [RobotLocomotion/drake](../../analyses/RobotLocomotion__drake.md)

- 근거: [tools/performance/benchmark_tool.py · CpuSpeedSettings.set_cpu_governor (cpupower frequency-set --governor) / NO_TURBO_CONTROL_FILE](https://github.com/RobotLocomotion/drake/blob/b7e435642eec13fdfa17b15b1c892ede74df4c6b/tools/performance/benchmark_tool.py), [multibody/benchmarking/README.md · cassie_experiment ("controlling cpu throttling and by setting a cpu affinity mask")](https://github.com/RobotLocomotion/drake/blob/b7e435642eec13fdfa17b15b1c892ede74df4c6b/multibody/benchmarking/README.md)
- 학습에 쓰는 법: 스텝 속도 비교 전에 거버너 performance·터보 끄기·코어 고정으로 분산을 줄인다.
- 함정: README - 같은 기계·같은 소프트웨어 환경끼리만 비교하라, git 해시는 아직 기록 안 됨

### [camUrban/PteraSoftware](../../analyses/camUrban__PteraSoftware.md)

- 근거: [docs/website/performance.md · Methodology / Notes on what's shown](https://github.com/camUrban/PteraSoftware/blob/1c7b09f84910baf851b4d4d471c71c6f7be6f5e0/docs/website/performance.md), [docs/_static/benchmarks/host.json · host snapshot](https://github.com/camUrban/PteraSoftware/blob/1c7b09f84910baf851b4d4d471c71c6f7be6f5e0/docs/_static/benchmarks/host.json)
- 학습에 쓰는 법: 버전 간 속도 비교는 의존성 고정·같은 호스트·구성별 개별 비교로.
- 함정: 벤치마크 아카이브 자체는 비공개

```
The publishing step refuses to emit a chart that mixes bars from different hosts
No aggregate or "headline" speedup is reported.
```

### [giovannicatalani/jax-rans](../../analyses/giovannicatalani__jax-rans.md)

- 근거: [scripts/benchmark.py · --batches JSON output](https://github.com/giovannicatalani/jax-rans/blob/f3e67e8042f6993f1f1fccf4c7dc5b788c7f97c9/scripts/benchmark.py)
- 학습에 쓰는 법: 벤치 결과 파일마다 커밋·장비 정보를 남겨 회귀 비교.

### [isaac-sim/IsaacLab](../../analyses/isaac-sim__IsaacLab.md)

- 근거: [docs/source/_static/benchmarks/environment-performance.csv · 헤더 total_fps_mean,total_fps_std,total_fps_peak,vram_*,gpu_util_*,git_commit](https://github.com/isaac-sim/IsaacLab/blob/fc1f5ea4b6066913c85529761e748186f255189b/docs/source/_static/benchmarks/environment-performance.csv)
- 학습에 쓰는 법: 시뮬 처리량과 학습 처리량을 따로, 평균·표준편차·최대와 장비 정보를 함께 남긴다
- 함정: runtime(정책 없음)과 training 을 분리해 보고 — 섞으면 비교 불가

```
benchmark_date_utc,...,num_envs,seed,measured_iterations,total_fps_mean,total_fps_std,total_fps_peak,vram_mean_gb,...,nvidia_driver_version,git_commit
```

### [mlcommons/training_results_v6.0](../../analyses/mlcommons__training_results_v6.0.md)

- 근거: [NVIDIA/systems/theia_ngpu8_ngc26.04_nemo.json · system_name, accelerator_interconnect](https://github.com/mlcommons/training_results_v6.0/blob/eabf23a07b2a0c60a289ff871dc3a46fff0d0421/NVIDIA/systems/theia_ngpu8_ngc26.04_nemo.json)
- 학습에 쓰는 법: 학습 속도 기록마다 하드웨어·드라이버·컨테이너 버전 JSON을 남긴다

### [onnx/models](../../analyses/onnx__models.md)

- 근거: [Computer_Vision/efficientnet_b0_Opset17_timm/turnkey_stats.yaml · system_info / onnx_ops_counter / completed_build_stages](https://github.com/onnx/models/blob/c5cae0f1942c8d7727372c7b1f6b485aa39e4421/Computer_Vision/efficientnet_b0_Opset17_timm/turnkey_stats.yaml)
- 학습에 쓰는 법: 정책 내보내기·추론 벤치 결과에 장비·버전·연산 구성을 함께 저장해 재현성을 확보한다.

### [qualcomm/ai-hub-models](../../analyses/qualcomm__ai-hub-models.md)

- 근거: [src/qai_hub_models/models/yolov11_det/perf.yaml · profile_job / tool_versions / layer_counts](https://github.com/qualcomm/ai-hub-models/blob/f590637b947711f203b6eb99a0a417cd2c73ebe8/src/qai_hub_models/models/yolov11_det/perf.yaml)
- 학습에 쓰는 법: 측정 기록에 도구 버전·가속기 배치 층 수를 함께 남겨 회귀 원인 추적
- 함정: NPU 층 수 < total 이면 CPU 폴백 층이 있다는 뜻 — 지연 원인 1순위

```
layer_counts: {npu: 349, total: 349}
profile_job: {id: jgdydj8zg, status: Passed}
tool_versions: {litert: 1.4.2, qairt: 2.51.0.260929181845}
```

### [radarsimx/radarsimpy](../../analyses/radarsimx__radarsimpy.md)

- 근거: [benchmarks/bench_sbr.py · --out baseline.json / --compare](https://github.com/radarsimx/radarsimpy/blob/ed8310e6a2c0d6d77675cc278e8413c08448d807/benchmarks/bench_sbr.py), [benchmarks/baseline/gpu_after.json · environment.radarsimpy_rev / radarsimcpp_rev](https://github.com/radarsimx/radarsimpy/blob/ed8310e6a2c0d6d77675cc278e8413c08448d807/benchmarks/baseline/gpu_after.json)
- 학습에 쓰는 법: 학습 처리량 측정도 커밋·장비·스레드 설정을 결과 JSON 에 함께 기록해 커밋 간 비교
- 함정: OpenMP 런타임은 병렬 구역 사이 spin-wait 하므로 CPU 시간은 유효 작업이 아님 — 벽시계로 판단(bench_sbr.py docstring)

### [wilsonrljr/sysidentpy](../../analyses/wilsonrljr__sysidentpy.md)

- 근거: [docs/en/user-guide/how-to/array-api-benchmark.md · 7. Consistency Validation / 9. Local (dev) vs PyPI](https://github.com/wilsonrljr/sysidentpy/blob/486612c9fa4f9f1c8f50f98ce375a651958320c5/docs/en/user-guide/how-to/array-api-benchmark.md), [examples/array-api-benchmark.ipynb · notebook](https://github.com/wilsonrljr/sysidentpy/blob/486612c9fa4f9f1c8f50f98ce375a651958320c5/examples/array-api-benchmark.ipynb)
- 학습에 쓰는 법: 가속 백엔드 도입 시 속도표와 결과 동등성표를 함께 낸다.
- 함정: 반복 횟수·워밍업 서술 없음(단일 측정으로 보임 — 추정)

