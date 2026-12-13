# Compute fraction of communication-kernel time overlapped with compute via a cumulative-state sweep (`comm-comp-overlap-ratio`)

- Category: `diagnose`
- Bottleneck: `communication`
- Repositories: 1

Also known as: Compute the fraction of comm kernel time overlapped with compute via a cumulative-state sweep

## Cases

### [facebookresearch/HolisticTraceAnalysis](../../analyses/facebookresearch__HolisticTraceAnalysis.md)

- Evidence: [hta/analyzers/communication_analysis.py · CommunicationAnalysis.get_comm_comp_overlap](https://github.com/facebookresearch/HolisticTraceAnalysis/blob/6bdc67c9cabf4ed73b380d50d7c1b04d5991b71a/hta/analyzers/communication_analysis.py)
- Use in training: In DDP/FSDP training, a low overlap ratio justifies tuning bucket size, prefetch and stream placement
- Pitfalls: Same-kind intervals must first be merged with merge_kernel_intervals for the cumulative codes (1/2/3) to hold
- Pitfalls: Kernel kinds are classified by name pattern (nccl etc.), so custom comm kernels may be misclassified as COMPUTATION

```
# comm start/end = +1/-1, compute start/end = +2/-2, intervals with cumulative sum 3 = overlap
status_df["running"] = status_df["status"].cumsum()
overlap = status_df[status_df["running"].eq(3)]
return (shifted_overlap["time_y"] - shifted_overlap["time_x"]).sum() / (comm_kernels["end"] - comm_kernels["ts"]).sum()
```

