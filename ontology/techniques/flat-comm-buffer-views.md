# 랭크별 블록을 64B 정렬된 단일 평탄 버퍼의 view 로 잡아 all_gather_into_tensor 한 번 (`flat-comm-buffer-views`)

- 분류: `memory-layout`
- 병목: `communication`, `launch-overhead`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [facebookresearch/optimizers](../../analyses/facebookresearch__optimizers.md)

- 근거: [distributed_shampoo/distributor/shampoo_ddp_distributor.py · DDPDistributor._split_local_dist_buffers](https://github.com/facebookresearch/optimizers/blob/2837ffc80e1b50f325821b53bd6d8ac8247dbae1/distributed_shampoo/distributor/shampoo_ddp_distributor.py), [distributed_shampoo/distributor/shampoo_ddp_distributor.py · DDPDistributor.update_params](https://github.com/facebookresearch/optimizers/blob/2837ffc80e1b50f325821b53bd6d8ac8247dbae1/distributed_shampoo/distributor/shampoo_ddp_distributor.py)
- 학습에 쓰는 법: 텐서마다 집단통신을 부르지 않고 연속 버퍼 하나로 묶어 통신 launch 수를 줄인다.
- 함정: @torch.compiler.disable 로 all_gather 를 컴파일에서 제외(PT2 functional collective 미지원)

```
buffer.split(blocked_param.numel() * get_dtype_size(communication_dtype))[0]
      .view(communication_dtype).view(blocked_param.shape)
```

