# MoE layer0 은 M 축, layer1 은 N 축으로 타일 재배치 + 통신 전용 CTA 를 수평 융합(Comet) (`moe-comm-gemm-reschedule-hfusion`)

- 분류: `communication-overlap`
- 병목: `communication`, `load-imbalance`
- 사용 저장소: 1개

## 사례

### [bytedance/flux](../../analyses/bytedance__flux.md)

- 근거: [docs/design.md · Design of MoE kernels](https://github.com/bytedance/flux/blob/19831ca2d820e3e782ed1d15d8b52d0898b78b26/docs/design.md), [docs/tuning_guide.md · GatherRSHParams(gather_rs_ctas=26)](https://github.com/bytedance/flux/blob/19831ca2d820e3e782ed1d15d8b52d0898b78b26/docs/tuning_guide.md), [src/moe_gather_rs/epilogue_gather.hpp · gather epilogue](https://github.com/bytedance/flux/blob/19831ca2d820e3e782ed1d15d8b52d0898b78b26/src/moe_gather_rs/epilogue_gather.hpp)
- 효과: claim: MoE layer0 4.702→1.146ms, layer1 10.452→1.863ms (H800, TP8, 32E top4); source: docs/performance.md; conditions: M=K=N=8192
- 학습에 쓰는 법: MoE 전문가 GEMM 과 all-gather/scatter/reduce-scatter 를 한 커널로, 통신용 SM 수를 튜닝 파라미터로 둔다.
- 함정: 통신 CTA 수(gather_rs_ctas)는 형상·기기마다 튜닝해야 함(24~30 범위가 상위)

```
* TopK=1 (1.87 ms): ... GatherRSHParams(gather_rs_ctas=26, n_dim=8192),
  tile_shape=(128,256,64), kernel_schedule=Cooperative
```

