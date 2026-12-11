# radarsimx/radarsimpy 분석

## 개요
레이더 시뮬레이터 파이썬/Cython 패키지. 메쉬 표적 SBR(광선추적), 점표적, 레이더 간 간섭, RCS, LiDAR. C++/CUDA 코어 `src/radarsimcpp` 는 비공개 서브모듈(gh api 404)이라 커널은 못 봄. 대신 `CHANGELOG.md` 와 `benchmarks/` 가 고속화 과정을 매우 자세히 기록 — "어떻게 재고 어떻게 판정했나"의 교본. commit ed8310e.

## 속도 주장
| 주장 | 출처 | 조건 |
|---|---|---|
| mesh baseband 약 4배(혼합정밀) | CHANGELOG 15.5.0 | RTX 3050, 오차 -113 dBc 이하 |
| 점표적·간섭 GPU 1.1–2.6배, CPU 1.05–4.4배 | CHANGELOG 15.5.0 | 오차 -145 dBc 이하 |
| SBR GPU 1.1–8.2배, CPU 2.9–6.3배, level=sample 10.7→1.7 s | CHANGELOG | RTX 3050 / 16 논리코어, CPU 출력 비트 동일 |
| GPU 빌드 CPU 경로 64.9 s → 0.64 s | CHANGELOG | 호스트 OpenMP 추가 |
| sim_rcs 2.69 → 0.23 s | CHANGELOG | 타일 메모리 예산 버그 수정 |
| DEVICE_PARITY 빌드 1.7배 느림 | CHANGELOG 15.5.0 | GPU=CPU 비트 일치 |

baseline JSON 직접 재계산: GPU(ball_1m) 1.05×(level=sample)~7.73×(density 2), CPU 2.89×~6.54×.

## 기법
1. **혼합정밀(선택적 FP64)** — `benchmarks/precision_ab.py` docstring: 절대 거리·지연·게이트·파형 위상차만 `H`(double), 나머지 `L`=`float_t`. 근거: 4 km 에서 샘플당 거리 증분 ~5e-5 m 는 float ulp 보다 작음. 학습 시뮬에서도 "누적되는 절대량만 FP64".
2. **typedef 하나로 빌드 정밀도 전환** — `includes/type_def.pxd` `ctypedef float float_t`. FP64 기준 빌드와 고속 빌드를 같은 소스로.
3. **정밀도 A/B 스크립트** — capture(빌드별 npz) → compare(피크 대비 dBc). 노트북 GPU 시간은 수 % 흔들리므로 그 이상만 의미.
4. **기준 baseband 저장 비교** — `capture_reference.py`: 의도적 결과 변경을 실패 assert 더미가 아니라 "얼마나·어디가" 수치로 검토.
5. **피크 상대 허용오차** — 테스트가 원소별 비교 대신 기대 신호 피크 대비 1e-6(점표적)/3e-5(메쉬).
6. **벤치 JSON + 비교** — `bench_sbr.py`: density/level/tx/rx/model/pulses 스윕, environment 에 radarsimpy·radarsimcpp git rev. `--omp-scaling` 은 OMP_NUM_THREADS 별 하위 프로세스. CPU 시간은 OpenMP spin-wait 때문에 의미 없음을 명시.
7. **dry_run 작업량 덤프로 알고리즘 A/B** — `occupancy_ab.py`: 거친 각도 셀 탐침 → 점유 셀만 조밀 광선. A(출하) = AABB 를 `0.5·tan(grid)·(range+radius)` 만큼 키워 탐침(놓침 없음, 과대), B = 실제 메쉬 탐침 후 격자 팽창(타이트, 놓침 가능). 파이썬 재현 공식을 A 실측 총합과 먼저 대조.
8. **메모리 예산 타일** — 타일 광선 수 상한이 광선 바이트 크기를 무시 → 4 GB 카드에 4.97 GB 요청 → 실패 대신 PCIe 페이징. 바이트 예산으로 고침.
9. **고정 용량 overflow 를 명시 오류로** — `[ERROR_PO_LUT_OVERFLOW]`.
10. **단일 모듈 GPU/CPU 폴백** — 정적 cudart, 구형 GPU 감지 시 CPU, CPU 경로도 OpenMP·표준 sin/cos.
11. **결정성 예산** — GPU atomicAdd 순서 ~1e-15 허용, 비트 일치는 느린 빌드 옵션.

## 검증·측정
pytest + C++ gtest(러너당 1개만), 기준 npz, 비트 결정성(CPU), CUDA 툴킷 CI 캐시.

## 반면교사
- GPU 빌드 호스트 경로에 OpenMP 누락(20배 손해), CUDA 호스트 sin/cos 사용.
- 개수 기준 타일 상한 → 조용한 페이징.
- Morton 복셀 중심이 같은 삼각형 삭제 — 가속 구조가 정확도를 조용히 깸.

## 출처
- https://github.com/radarsimx/radarsimpy/blob/ed8310e6a2c0d6d77675cc278e8413c08448d807/CHANGELOG.md
- https://github.com/radarsimx/radarsimpy/blob/ed8310e6a2c0d6d77675cc278e8413c08448d807/benchmarks/precision_ab.py
- https://github.com/radarsimx/radarsimpy/blob/ed8310e6a2c0d6d77675cc278e8413c08448d807/benchmarks/bench_sbr.py
- https://github.com/radarsimx/radarsimpy/blob/ed8310e6a2c0d6d77675cc278e8413c08448d807/benchmarks/occupancy_ab.py
- https://github.com/radarsimx/radarsimpy/blob/ed8310e6a2c0d6d77675cc278e8413c08448d807/benchmarks/capture_reference.py
- https://github.com/radarsimx/radarsimpy/blob/ed8310e6a2c0d6d77675cc278e8413c08448d807/benchmarks/baseline/gpu_after.json
- https://github.com/radarsimx/radarsimpy/blob/ed8310e6a2c0d6d77675cc278e8413c08448d807/src/radarsimpy/includes/type_def.pxd
