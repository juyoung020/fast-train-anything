# 일괄 풀이에서 외부 워커 수 × 내부 스레드 수를 8 이하로 제한. 작은 NLP 는 8 워커 × 1 스레드로 돌리고, 스레드 풀 대신 전용 스레드를 쓴다 (`thread-oversubscription-guard`)

- 분류: `thread-sync-reduction`
- 병목: `cache-miss`, `thread-oversubscription`
- 사용 저장소: 6개

다른 이름: OPENBLAS_NUM_THREADS 로 BLAS 내부 스레드 수 제한, 작업 취소 폴링(openblas_cancel_poll) 으로 블록 경계에서 중단 / OpenMP 병렬 정렬은 기본 꺼짐, 켜도 임계 크기 이상 배열에서만 사용 / 병렬 워커마다 계산 스레드 1개로 고정해 과다 구독 방지 / 부모 프로세스 torch 스레드 수를 (전체 - 워커 수)로, 워커는 num_sub_threads(기본 1)로 제한해 과다 구독 방지 / 스레딩을 기본 끔(configure 시 명시적 활성) + 루프별 스레드 수(JC/IC/JR/IR_NT) 지정 — 바깥 병렬(프로세스·OpenMP) 과 중첩 과다구독 방지 / 일괄 풀이에서 외부 워커 수 × 내부 스레드 수를 8 이하로 제한. 작은 NLP 는 8 워커 × 1 스레드로 돌리고, 스레드 풀 대신 전용 스레드를 쓴다

## 사례

### [OpenMathLib/OpenBLAS](../../analyses/OpenMathLib__OpenBLAS.md)

- 근거: [driver/level3/level3.c · openblas_cancel_poll](https://github.com/OpenMathLib/OpenBLAS/blob/603885ed3864ac951764dc752924fe206e21f274/driver/level3/level3.c)
- 학습에 쓰는 법: PyTorch DataLoader 워커·환경 프로세스에서 OPENBLAS_NUM_THREADS=1
- 함정: 추정: 데이터로더 워커 프로세스마다 OpenBLAS 스레드 풀을 만들면 코어 과다구독 — 워커에서는 1 로

### [UCBCFD/AirDbM](../../analyses/UCBCFD__AirDbM.md)

- 근거: [AirOptimizer.m · maxNumCompThreads(1)](https://github.com/UCBCFD/AirDbM/blob/8679960a76afed84999812170e445069f3a2b09f/AirOptimizer.m)
- 학습에 쓰는 법: 환경 프로세스 N개 × 내부 BLAS/OMP 스레드 M개로 코어를 초과하지 않게 워커당 스레드 1로 고정
- 함정: 클라이언트 세션에서만 호출 — 풀 워커 쪽 설정은 MATLAB 기본(워커는 기본 단일 스레드) 에 의존

```
n_processors=128;
maxNumCompThreads(1);
```

### [dietmarwo/SQP-craft](../../analyses/dietmarwo__SQP-craft.md)

- 근거: [crates/sqp/src/batch.rs · try_solve_many](https://github.com/dietmarwo/SQP-craft/blob/912875425e277750b42ccba992d4561e8d4a0da2/crates/sqp/src/batch.rs)
- 학습에 쓰는 법: 병렬 평가 안에서 다시 병렬화하면 코어를 과다 구독한다. 외부 × 내부 예산을 명시적으로 제한하고, 작은 작업은 바깥에서만 병렬화한다.
- 함정: 모델과 백엔드는 각 워커에서 생성하므로 Send/Sync 가 필요 없다

```
if workers == 0 || workers > 8 || workers.saturating_mul(options.threads) > 8 {
// Dedicated threads, not a pool: a solve's inner kernels then block
// instead of starting another task on the same stack.
```

### [flame/blis](../../analyses/flame__blis.md)

- 근거: [docs/Multithreading.md · BLIS disables multithreading by default / BLIS_JC_NT 등](https://github.com/flame/blis/blob/190611518155446aea76e7306c98c999a1a5cfdd/docs/Multithreading.md)
- 학습에 쓰는 법: 벡터 환경 워커 N 개가 각자 BLAS 를 부르면 BLAS 스레드는 1 로 — 코어 수 = 워커 × BLAS 스레드

```
BLIS disables multithreading by default. In order to allow multithreaded parallelism from BLIS,
you must first enable multithreading explicitly at configure-time.
```

### [intel/x86-simd-sort](../../analyses/intel__x86-simd-sort.md)

- 근거: [README.md · Build using OpenMP](https://github.com/intel/x86-simd-sort/blob/a96a61d788a4cfacb50d182052186a8c36da5269/README.md)
- 학습에 쓰는 법: 작은 배열에 스레드를 쓰지 않도록 크기 임계로 병렬 여부 결정

```
OpenMP-based parallel sorting routines are used for arrays larger than a
```

### [pytorch/rl](../../analyses/pytorch__rl.md)

- 근거: [torchrl/envs/batched_envs.py · ParallelEnv._start_workers (num_threads = max(1, torch.get_num_threads() - self.num_workers)), num_sub_threads](https://github.com/pytorch/rl/blob/e53e12fc4f207b2b478d94f8f7bc019b87fb9ba7/torchrl/envs/batched_envs.py)
- 학습에 쓰는 법: N 개 env 프로세스 × 각 프로세스 기본 intra-op 스레드 = 코어 수² 과다 구독을 막는다
- 함정: 종료 시 initial_num_threads 로 되돌림

```
num_threads = max(1, torch.get_num_threads() - self.num_workers)  # 1 more thread for this proc
if self.num_threads != torch.get_num_threads():
    torch.set_num_threads(self.num_threads)
```

