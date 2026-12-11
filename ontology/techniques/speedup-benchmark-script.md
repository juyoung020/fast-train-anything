# 시뮬시간/벽시계 배속·스텝시간·처리량을 반복 평균±표준편차로 출력 (`speedup-benchmark-script`)

- 분류: `measurement`
- 병목: `measurement-error`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [JacopoPan/aerial-autonomy-stack](../../analyses/JacopoPan__aerial-autonomy-stack.md)

- 근거: [start_here/gym_run.py · speedup / vectorenv-speedup](https://github.com/JacopoPan/aerial-autonomy-stack/blob/94a3edd012328f9181da41c08d5c2a3c097ca7e7/start_here/gym_run.py)
- 학습에 쓰는 법: 환경 처리량을 배속·steps/s 두 단위로 반복 측정해 보고한다.

```
all_speedups = [TIME_TO_SIMULATE_SEC / t for t in run_times]
print(f"Avg Speedup:        {avg_speedup:.2f}x ± {std_speedup:.2f}x wall-clock")
```

