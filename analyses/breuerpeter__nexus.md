# breuerpeter/nexus

commit `69cfbf86b6f87bffa21ecb9f3b1a4f5ace5a091e` · Apache-2.0 · Python(Warp/Newton) · relevance: core

## 개요
Newton(Warp) 물리 위 비행 스택 시뮬레이터. PX4 SITL lockstep, PID, acados MPC, 샘플링 MPC, 학습 정책을 같은 틱 고리에서 돌린다. `nexus-rl/` 은 Isaac Lab을 Kit 없이 Newton 백엔드로 돌리는 쿼드콥터 GoTo PPO 과제.

## 속도 주장
| 출처 | 조건 | 값 |
|---|---|---|
| docs/data/examples_bench.json (CI) | A10G, PID 예제, steady | 6.24× 실시간 |
| docs/design/execution.md | RTX 5080, PID 1그래프 | ~19× (참고치) |
| 같은 문서 | PX4 lockstep | ~3.7× (이전 CPU ~1.0×) |
| 같은 문서 | acados / 학습 정책 | 1.4× / 4.8× (CPU 0.7× / 0.5×) |
폐루프 RTF라 물리 단독 처리량이 아님. 하위 스텝 주파수 미확인.

## 기법
### 1. 단계 고리 + 호스트 단계에서만 자르는 CUDA Graph (cuda-graph-capture)
`nexus_uav/_src/core/stages.py` `build_ring` 이 clock → [clear → 명령·액추에이터·힘 → step]×substeps → state → 센서 → 추정기 → 유도 → 제어 → record 순서로 고리를 만들고, `partition` 이 host 단계에서 잘라 장치 단계 최대 구간을 segment로. `loop.py`:
```python
with wp.ScopedCapture() as cap:
    for st in seg.stages: st.run(tick)
graphs.append(cap.graph)
...
replay = wp.capture_launch
```
로그 예: `graph(clock -> clear -> esc×4 -> propeller×4 -> step -> state -> imu -> mag -> baro -> gps) host(truth) host(exchange) graph(record)`. 함정: 캡처 전 버퍼 전부 할당, 기록도 장치 단계(D2H 없음).

### 2. 하위 스텝 펼치기 (substeps-in-kernel)
`build_ring` 의 `for _ in range(substeps)` 로 하위 스텝을 같은 그래프 안에.

### 3. 그래프 안전 난수 (device-counter-rng, 새 기법)
`core/seedtree.py` `seed_for` = sha256(seed:name) 32비트 → `wp.rand_init` + 장치 틱 카운터. 그래프 재생마다 노이즈가 바뀌지 않으면 PX4가 센서 고장으로 판단해 위치 융합이 시작되지 않는다(문서 명시).

### 4. 캡처와 AD가 같은 커널 공유 (shared-kernels-capture-and-ad, 새 기법)
`execution.md` "Capture and automatic differentiation share one prerequisite": 호스트 경계를 넘지 않는 것이 둘의 공통 전제. 부품은 버퍼를 인자로 받는다(캡처=지속 이중버퍼, BPTT=스텝당 상태). `gradient_cosine[gain_tuning]=1.0` 이 bench 데이터에 있음.

### 5. 고장 주입 지연 캡처 (lazy-auxiliary-compute)
`ARCHITECTURE.md:70`: 신호 첫 고장 때 그 세그먼트만 재캡처 → 주입 없으면 비용 0.

## 검증·측정
- 결정성: CPU 단일 스레드 = 비트 기준(두 번 실행 비교), GPU = 허용오차 게이트. mujoco-warp float atomic 때문.
- steady RTF: 첫 250 제어 스텝 제외, 1000틱 창 min/avg/max/σ (`loop.py` `_record_rtf`).
- CI 게이트: `scripts/ci/examples_baselines.json` (A10G 고정, min_frac/max_frac), 커밋별 `bench/<sha>.json` 추세.
- 품질: evo APE, 도달 수, 기울기 코사인을 RTF와 같은 레코드에.

## 반면교사
- 전체 벽시계를 속도 지표로 쓰지 말 것(컴파일·안정화 포함).
- 캡처 그래프 안 호스트 RNG 노이즈 = 고정된 센서값.
- 실제 PX4는 다중 스레드 작업큐로 비트 재현 불가 → 액추에이터 스트림 개루프 재생으로 대체.

## 출처
- https://github.com/breuerpeter/nexus/blob/69cfbf86b6f87bffa21ecb9f3b1a4f5ace5a091e/docs/design/execution.md
- https://github.com/breuerpeter/nexus/blob/69cfbf86b6f87bffa21ecb9f3b1a4f5ace5a091e/nexus_uav/_src/core/stages.py
- https://github.com/breuerpeter/nexus/blob/69cfbf86b6f87bffa21ecb9f3b1a4f5ace5a091e/nexus_uav/_src/core/loop.py
- https://github.com/breuerpeter/nexus/blob/69cfbf86b6f87bffa21ecb9f3b1a4f5ace5a091e/nexus_uav/_src/core/seedtree.py
- https://github.com/breuerpeter/nexus/blob/69cfbf86b6f87bffa21ecb9f3b1a4f5ace5a091e/docs/reference/benchmarking.md
- https://github.com/breuerpeter/nexus/blob/69cfbf86b6f87bffa21ecb9f3b1a4f5ace5a091e/docs/data/examples_bench.json
