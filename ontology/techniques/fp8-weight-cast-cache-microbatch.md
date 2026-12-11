# 기울기 누적 마이크로배치 중 첫 마이크로배치에서만 가중치를 FP8 로 양자화하고 나머지는 캐시 재사용(is_first_microbatch) (`fp8-weight-cast-cache-microbatch`)

- 분류: `preprocessing-reduction`
- 병목: `memory-bandwidth`, `preprocessing-cost`
- 사용 저장소: 1개

## 사례

### [NVIDIA/TransformerEngine](../../analyses/NVIDIA__TransformerEngine.md)

- 근거: [transformer_engine/pytorch/module/linear.py · _Linear.forward (update_workspace=is_first_microbatch)](https://github.com/NVIDIA/TransformerEngine/blob/4885d2cd3ad9074230e30abdb618a3aaedd57a48/transformer_engine/pytorch/module/linear.py)
- 학습에 쓰는 법: 기울기 누적·여러 미니배치 에폭(PPO)에서 바뀌지 않은 가중치의 변환은 한 번만
- 함정: 옵티마이저 스텝 사이에 가중치가 안 바뀐다는 전제 — 첫 마이크로배치 표시를 잘못 주면 낡은 가중치로 계산
- 함정: CUDA Graph 에선 skip_fp8_weight_update 텐서 플래그로 장치에서 분기

```
update_ws = is_first_microbatch is None or is_first_microbatch
... update_workspace=update_ws, skip_update_flag=args.skip_fp8_weight_update, cache=args.cache_weight,
```

