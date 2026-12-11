# 샤딩된 행렬 묶음을 all-to-all 한 번으로 '모으기+분배' 하고 랭크마다 다른 행렬 전체를 계산 (`all-to-all-megabatch-unshard`)

- 분류: `communication-overlap`
- 병목: `communication`, `compute-bound`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [microsoft/dion](../../analyses/microsoft__dion.md)

- 근거: [dion/megabatch_base.py · megabatch_orthogonalize_async](https://github.com/microsoft/dion/blob/7692479288f928a3d61d1cc58137b4dbe4f71000/dion/megabatch_base.py)
- 학습에 쓰는 법: FSDP 로 쪼갠 가중치에 행렬 전체 연산(직교화·Shampoo 전처리)을 할 때 all-gather 전체 복제 대신 all-to-all 로 통신량과 중복 계산을 줄인다.
- 함정: 행렬 수를 world_size 배수로 0 패딩, 샤드 길이도 ceil(global/ws) 로 패딩해야 all_to_all 크기가 균일
- 함정: stack+unflatten 한 번으로 묶어 world_size 번 stack 하는 파이썬 오버헤드 제거

```
input_chunks = list(torch.stack(U_work).unflatten(0, (world_size, per_rank)).unbind(0))
work = dist.all_to_all(output_chunks, input_chunks, group=pg, async_op=True)
yield; work.wait()
full_matrices = torch.cat(output_chunks, dim=comm_dim)
full_matrices = muon_update_newton_schulz(full_matrices, ...)
work = dist.all_to_all(recv_chunks, split_chunks, group=pg, async_op=True)
```

