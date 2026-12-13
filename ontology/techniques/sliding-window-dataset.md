# Pre-unfold time series into (batch, seq, window, dim) windows without crossing recording boundaries (`sliding-window-dataset`)

- Category: `data-pipeline`
- Bottleneck: `dataloader-stall`
- Repositories: 1

## Cases

### [tonegas/nnodely](../../analyses/tonegas__nnodely.md)

- Evidence: [src/nnodely/core/dataloader.py · DataLoader](https://github.com/tonegas/nnodely/blob/9237c71efdb09b38e86632056ea9438960437519/src/nnodely/core/dataloader.py)
- Use in training: Unfold sequence data for system identification into windows before training to remove indexing cost during training.
- Pitfalls: Short recordings are skipped with on_short='skip' or raise an exception

```
No window spans two recordings
```

