# 후보 타일·클러스터마다 L1/L2 이동 바이트와 웨이브 효율로 사이클을 추정해 최소인 구성 선택(측정 없는 튜닝) (`analytic-tile-cost-model`)

- 분류: `autotuning`
- 병목: `developer-time`, `load-imbalance`, `tail-latency`
- 사용 저장소: 1개

## 사례

### [deepseek-ai/DeepGEMM](../../analyses/deepseek-ai__DeepGEMM.md)

- 근거: [csrc/jit_kernels/heuristics/sm90.hpp · get_layout_info / compare](https://github.com/deepseek-ai/DeepGEMM/blob/09e7d8e7edfb12b84042526bff814844b2c1dbbf/csrc/jit_kernels/heuristics/sm90.hpp), [csrc/jit_kernels/heuristics/common.hpp · get_best_config](https://github.com/deepseek-ai/DeepGEMM/blob/09e7d8e7edfb12b84042526bff814844b2c1dbbf/csrc/jit_kernels/heuristics/common.hpp)
- 학습에 쓰는 법: 형상이 계속 바뀌는 학습(MoE 토큰 수)에서 매번 측정 튜닝 대신 해석 모델로 즉시 구성 선택
- 함정: HBM 대역폭·총 연산량은 구성 간 불변이라 모델에서 뺌 — 변수인 L1/L2 만 모델링(주석)
- 함정: DG_PRINT_CONFIGS=1 로 선택 결과 출력해 확인

```
const auto num_waves = ceil_div(num_blocks, desc.num_sms);
int64_t num_bytes_l2_ab = expected_k * (block_m / cluster_n + block_n / cluster_m) * elem_size_ab;
int64_t num_l2_cycles = (num_bytes_l2_ab + num_bytes_l1_l2_cd) * num_blocks / l2_bandwidth_per_cycle;
float wave_efficiency = float(num_blocks) / (num_waves * desc.num_sms);
int64_t num_cycles = std::max(num_l1_cycles, num_l2_cycles) / wave_efficiency;
if (cluster_n * cluster_m > 1 and num_waves <= 1) num_cycles = INT64_MAX;   // 1웨이브면 멀티캐스트 끔
```

