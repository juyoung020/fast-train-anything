# mlcommons/algorithmic-efficiency (AlgoPerf)

## 개요
학습 알고리즘 비교 벤치마크. "같은 하드웨어에서 목표 지표까지 걸린 시간"을 규칙으로 측정해 옵티마이저·스케줄·자체 튜닝을 공정 비교. Distributed Shampoo(외부 튜닝)·Schedule-Free(자가 튜닝)가 우승. 이 저장소의 가치는 **측정 규칙**이다.

## 기법
1. **목표 도달 시간 타이머 (time-to-target-untimed-eval)**
```python
def _get_time_ddp():
    torch.cuda.synchronize(); t = time.time()
    return sync_ddp_time(t, DEVICE)        # 랭크 간 시각 맞춤
train_state['accumulated_submission_time'] += train_step_end_time - train_state['last_step_end_time']
# eval_period_time_sec 마다: prepare_for_eval (시간 포함) → 평가 (시간 제외)
```
단계 사이 `_reset_cuda_mem()`(cuBLAS 워크스페이스·gc·empty_cache·peak 리셋).
2. **성능 프로파일 (performance-profile-aggregate)**: 워크로드별 시간/최고 시간 = τ, ρ(τ) 누적분포 면적. 미도달은 ∞.
3. **숨은 워크로드 변형 (held-out-workload-variants)**: 과적합 튜닝 방지.
4. **스트림 프리페치 (async-prefetch-overlap)**: PrefetchedWrapper — 보조 스트림 non_blocking 복사 + wait_stream. 추정 함정: record_stream 없음.

## 학습에 쓰는 법
학습 가속 실험의 판정 기준을 이 규칙으로: 동기화된 시계, 평가 제외·평가 준비 포함, 여러 환경 성능 프로파일, 숨긴 변형 환경.

## 출처
- https://github.com/mlcommons/algorithmic-efficiency/blob/58491177c1a0cfcf75f6b2331c512a7d6facd842/submission_runner.py
- https://github.com/mlcommons/algorithmic-efficiency/blob/58491177c1a0cfcf75f6b2331c512a7d6facd842/scoring/performance_profile.py
- https://github.com/mlcommons/algorithmic-efficiency/blob/58491177c1a0cfcf75f6b2331c512a7d6facd842/scoring/algoperf_v05/generate_held_out_workloads.py
- https://github.com/mlcommons/algorithmic-efficiency/blob/58491177c1a0cfcf75f6b2331c512a7d6facd842/algoperf/data_utils.py
