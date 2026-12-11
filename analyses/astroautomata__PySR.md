# astroautomata/PySR 분석

- 커밋 a306393b1888d72fefab6c44b8ba3246a7c8fa67 / 별 4.3k / Apache-2.0 / relevance: core

## 개요
파이썬 scikit-learn 인터페이스로 감싼 줄리아 `SymbolicRegression.jl`. 섬 모델 정규화 진화(regularized evolution) + 상수 BFGS 최적화 + 단순화. 이 저장소의 핫루프는 줄리아 쪽이고, 여기서는 옵션 기본값과 문서로 성능 설계를 읽을 수 있다.

## 속도 주장
| 출처 | 값 | 조건 |
|---|---|---|
| benchmarks/README.md | v0.3.23: 64,000 cycles/s | 40코어 노드, procs=4, pop 1000, ncycles 1000, 완전 점유 아님 |
| pysr/sr.py fast_cycle | cycle 15% 빠름 | 알고리즘 효율 저하 가능 |

버전 표에서 v0.3.8 이 7,470 으로 급락했다가 v0.3.15 에서 42,000 으로 회복 — 회귀를 버전별 동일 명령으로 잡은 사례.

## 기법
1. **미니배치 적합도 + 전체 HoF** (`batching="auto"`): N≤1000 전체, <5000 128, <50000 256, 그 이상 512. 예제는 2만 행에서 256 행으로 비교.
2. **섬 모델**: populations=31, 코어당 2개 이상 두라고 README 주석. 이주 비율 0.00036, HoF 이주 0.0614, topn 12.
3. **병렬 모드**: serial/multithreading(기본)/multiprocessing/cluster_manager(slurm, pbs, lsf…), heap_size_hint, worker_timeout 재시작. 결정론은 serial+random_state 에서만.
4. **정밀도**: fp32 기본(16/64).
5. **turbo(LoopVectorization)·bumper(Bumper.jl)**: 실험적 평가 가속.
6. **상수 최적화 빈도 제어**: optimize_probability 0.14, BFGS 8회, 재시작 2.
7. **조기 종료·예산**: early_stop_condition(줄리아 함수), timeout_in_seconds, max_evals.
8. **웜스타트**: warm_start, guesses 시드.
9. **자체 HPO**: benchmarks/hyperparamopt.py 가 hyperopt TPE.
10. autodiff_backend(Zygote/Mooncake/Enzyme) 선택, 기본은 forward-mode/유한차분.

## 검증
- 플랫폼별 CI(Windows, mac, slurm, apptainer, docker, conda-forge), 대형 야간 CI.

## 반면교사
- 공유 노드에서의 벤치(점유율 통제 안 됨).

## 학습에 쓰는 법
진화/PBT 류에서: 비교는 미니배치, 채택은 전체 평가 / 코어당 개체군 2개 / 비싼 내부 최적화는 확률적으로 / 재현 실행은 serial.

## 출처
- https://github.com/astroautomata/PySR/blob/a306393b1888d72fefab6c44b8ba3246a7c8fa67/pysr/sr.py
- https://github.com/astroautomata/PySR/blob/a306393b1888d72fefab6c44b8ba3246a7c8fa67/benchmarks/README.md
- https://github.com/astroautomata/PySR/blob/a306393b1888d72fefab6c44b8ba3246a7c8fa67/examples/automatic_batching.py
- https://github.com/astroautomata/PySR/blob/a306393b1888d72fefab6c44b8ba3246a7c8fa67/benchmarks/hyperparamopt.py
