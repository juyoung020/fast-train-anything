# 태스크 실행 시 대상 데이터를 memento 로 직렬화·태스크 복제 → QThreadPool 에서 사본 위 실행 → 초기/결과 memento diff 만 원본… (`snapshot-run-diff-merge`)

- 분류: `thread-sync-reduction`
- 병목: `lock-contention`
- 사용 저장소: 1개

다른 이름: 태스크 실행 시 대상 데이터를 memento 로 직렬화·태스크 복제 → QThreadPool 에서 사본 위 실행 → 초기/결과 memento diff 만 원본 모델에 적용(실행 중 모델 락 없음), 프로젝트당 실행 가드

## 사례

### [dlr-gtlab/gtlab-core](../../analyses/dlr-gtlab__gtlab-core.md)

- 근거: [src/core/process_management/gt_taskrunner.cpp · GtTaskRunner::run (toMemento, cloneTask, QThreadPool::globalInstance()->start) / dataDiffFor](https://github.com/dlr-gtlab/gtlab-core/blob/eee986b379c1f4f3e2b88de6ef73306e527d566c/src/core/process_management/gt_taskrunner.cpp), [src/core/gt_coreprocessexecutor.cpp · GtCoreProcessExecutor::handleTaskFinishedHelper (applyDiff) / GtProjectExecutionGuard::tryAcquire](https://github.com/dlr-gtlab/gtlab-core/blob/eee986b379c1f4f3e2b88de6ef73306e527d566c/src/core/gt_coreprocessexecutor.cpp)
- 학습에 쓰는 법: 추정: GUI·뷰어가 학습 상태를 읽을 때 락 대신 스냅샷 복사 후 결과 diff 만 반영하는 구조로 쓸 수 있음.
- 함정: 사본 직렬화·diff 비용은 데이터 크기에 비례(추정: 큰 모델에선 전처리 비용 지배)
- 함정: 같은 프로젝트 동시 실행은 Busy 로 거부

