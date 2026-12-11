# 온톨로지 스키마 (v0.1)

저장소 하나 = `ontology/repos/<owner>__<repo>.yaml` 하나 + 사람용 분석 `analyses/<owner>__<repo>.md` 하나.
기법은 저장소 기록에서 모아 `tfa build`가 `ontology/techniques/` 와 색인을 만든다.

## 저장소 기록

```yaml
repo: owner/name
url: https://github.com/owner/name
commit: <읽은 시점 HEAD sha, gh api repos/O/R/commits/HEAD --jq .sha>
analyzed: 2026-12-12
domains: [rl-env]            # DOMAINS 중 1개 이상
relevance: core              # core | partial | none  (학습·시뮬·수치 고속화와의 관련도)
summary: 한 줄 요약 (한국어)
speed_claims:                # 저장소가 스스로 발표한 수치만. 없으면 []
  - quote: "원문 그대로"
    source: README.md        # 파일 경로 또는 URL
    hardware: RTX 4090
    precision: fp32          # fp16 | bf16 | fp32 | fp64 | mixed | unknown
    scale: "262K worlds"     # 배치·문제 크기
    step_definition: "500 Hz 물리 1회 + 제어 1회"
    value: 914000000
    unit: steps/s
    normalized: null         # 또는 {value: 1.83e6, unit: "entity-sim-seconds/s", note: "914M/500"}
    caveats: []
techniques:
  - id: substeps-in-kernel   # TECHNIQUES.md 의 id 재사용, 없으면 새 kebab-case id + new: true
    new: false
    name: 하위 스텝 루프를 커널 안에
    category: kernel-structure   # CATEGORIES 중 하나
    bottlenecks: [launch-overhead, memory-roundtrip]   # BOTTLENECKS 중
    evidence:
      - path: crazyflow/sim/sim.py
        symbol: build_step_fn
    excerpt: |               # 10줄 이하, 선택
      ...
    effect: null             # 또는 {claim: "87–227배", source: docs/benchmarks.md, conditions: "..."}
    pitfalls: []
    training_use: RL 학습 루프에 어떻게 쓰나 한 줄
verification:                # 정답 대조·테스트·CI 방식
  - kind: reference-parity   # reference-parity | golden-trajectory | bit-determinism | mms | convergence-order | fuzzing | unit | ci-perf-gate | static-analysis | other
    path: tests/...
    desc: ...
benchmark_method: []         # 측정 방법(문장)
anti_patterns:               # 반면교사
  - desc: cuda.synchronize 없이 시간 측정
    evidence: envs/measure_env.py
notes: []                    # 추정은 문장 앞에 "추정:"
```

`relevance: none` 저장소도 기록은 남긴다(summary + domains + 왜 none인지 notes 한 줄). 기법이 있으면 성능 무관 저장소라도 적는다(예: 빌드·캐시·병렬 실행 도구).

## DOMAINS
rl-env, rl-algorithm, ml-framework, physics-engine, flight-dynamics, drone, aircraft-design, aerodynamics, cfd, fem-structures, multiphysics, ode-dae, pde, optimal-control, mpc, trajectory-optimization, math-optimization, black-box-optimization, surrogate-uq, system-identification, sciml-pinn, reduced-order-model, symbolic-regression, robotics, gnc-autopilot, ground-station, radar-sensing, propulsion-thermo, battery, rocketry, hpc-scheduling, gpu-programming, compiler-dsl, visualization, docs-publishing, dev-tooling, agent-skills, reverse-engineering, cad-geometry, mesh, dataset, awesome-list, other

## CATEGORIES (기법 분류)
성능:
- diagnose — 병목 측정·프로파일
- kernel-structure — 메가커널, 개체당 스레드, 하위 스텝 융합
- memory-layout — SoA, coalescing, 캐시, 테이블 보간, 버퍼 사전 할당
- registers-occupancy — 레지스터 상한, 블록 크기, 컴파일 상수
- precision — FP32/FP64/혼합, FMA, 근사 함수
- divergence — 분기 제거, 마스크, 고정 스텝, 조기 종료
- launch-sync — CUDA Graph, 동기화 제거, 스트림
- jit-compilation — jit/trace, 재컴파일 방지, AOT
- vectorization — vmap, SIMD, 배치
- cpu-parallel — 스레드 풀, OpenMP, 다중 프로세스
- multi-device — 샤딩, 헤일로, 통신 숨기기
- training-loop — 관측·보상 융합, 자동 리셋, GPU 상주 버퍼, 비동기 수집
- data-pipeline — 입출력, 로깅, 체크포인트, 리플레이
- codegen — 모델에서 코드 생성, 템플릿, NVRTC, 자동 튜닝
- linear-algebra — 구조 활용, 행렬 없는 방법, 전처리, 희소
- differentiation — 자동 미분, adjoint, 기울기 비용
- model-reduction — 대리모델, ROM, 학습된 근사로 계산 대체
- measurement — 벤치마크 방법
- verification — 정답 대조·결정성·회귀
수학적 최적화:
- algo-selection — 문제 유형별 알고리즘 선택
- problem-structure — 희소성·분리성·Riccati 등 구조 활용
- gradient-based — SQP, 내부점, L-BFGS, 기울기 활용
- gradient-free — CMA-ES, 진화, 베이지안
- multi-objective — 파레토, NSGA
- surrogate-optimization — 대리모델 기반 최적화
- hyperparameter-optimization — HPO, 학습 설정 탐색
- warm-start-continuation — 초기값 재사용, 연속법
- convergence-control — 종료 조건, 허용오차 설계

## BOTTLENECKS
launch-overhead, host-sync, memory-bandwidth, memory-roundtrip, memory-capacity, uncoalesced-access, register-pressure, low-occupancy, branch-divergence, tail-latency, fp64-throughput, numerical-drift, recompilation, python-overhead, serialization, pcie-transfer, communication, load-imbalance, algorithmic-complexity, iteration-count, ill-conditioning, sample-efficiency, wallclock-eval-cost, correctness-risk, measurement-error, developer-time
