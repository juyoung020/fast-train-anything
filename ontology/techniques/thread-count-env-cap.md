# 스레드 수를 환경 변수(DRAKE_NUM_THREADS→OMP_NUM_THREADS)로 받고 하드웨어 동시성으로 상한, 테스트는 1스레드 기본 (`thread-count-env-cap`)

- 분류: `thread-sync-reduction`
- 병목: `thread-oversubscription`
- 사용 저장소: 1개

## 사례

### [RobotLocomotion/drake](../../analyses/RobotLocomotion__drake.md)

- 근거: [common/parallelism.h · Parallelism::Max (DRAKE_NUM_THREADS, OMP_NUM_THREADS, hardware_concurrency 상한)](https://github.com/RobotLocomotion/drake/blob/b7e435642eec13fdfa17b15b1c892ede74df4c6b/common/parallelism.h)
- 학습에 쓰는 법: 벡터 환경 워커 N 개 × 내부 스레드 M 개가 코어 수를 넘지 않게 한 곳(환경 변수)에서 조절.
- 함정: 바깥(파이썬 멀티프로세스·벡터 환경)에서 이미 병렬이면 안쪽 Max 가 과다 구독을 만든다 — 환경 변수로 1 고정

