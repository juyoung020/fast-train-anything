# 통신 커널 시간 중 계산과 겹친 비율을 누적 상태 스윕으로 계산 (`comm-comp-overlap-ratio`)

- 분류: `diagnose`
- 병목: `communication`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [facebookresearch/HolisticTraceAnalysis](../../analyses/facebookresearch__HolisticTraceAnalysis.md)

- 근거: [hta/analyzers/communication_analysis.py · CommunicationAnalysis.get_comm_comp_overlap](https://github.com/facebookresearch/HolisticTraceAnalysis/blob/6bdc67c9cabf4ed73b380d50d7c1b04d5991b71a/hta/analyzers/communication_analysis.py)
- 학습에 쓰는 법: DDP/FSDP 학습에서 겹침 비율이 낮으면 버킷 크기·prefetch·스트림 배치를 조정하는 근거
- 함정: 같은 종류끼리는 먼저 merge_kernel_intervals로 합쳐야 누적합 코드(1/2/3)가 성립
- 함정: 커널 종류는 이름 패턴(nccl 등)으로 분류하므로 커스텀 통신 커널은 COMPUTATION으로 잘못 분류될 수 있음

```
# 통신 시작/끝 = +1/-1, 계산 시작/끝 = +2/-2, 누적합이 3인 구간 = 겹침
status_df["running"] = status_df["status"].cumsum()
overlap = status_df[status_df["running"].eq(3)]
return (shifted_overlap["time_y"] - shifted_overlap["time_x"]).sum() / (comm_kernels["end"] - comm_kernels["ts"]).sum()
```

