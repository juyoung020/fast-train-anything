# log2(행 길이)를 템플릿 인자로 받아 WARP_ITERATIONS·WARP_BATCH·벡터 폭을 컴파일 상수로 정하고 행 전체를 워프의 레지스터 배열에 올… (`register-resident-row-softmax`)

- 분류: `registers-occupancy`
- 병목: `memory-bandwidth`, `memory-roundtrip`
- 사용 저장소: 1개

다른 이름: log2(행 길이)를 템플릿 인자로 받아 WARP_ITERATIONS·WARP_BATCH·벡터 폭을 컴파일 상수로 정하고 행 전체를 워프의 레지스터 배열에 올려 scale·마스크·max·sum·정규화를 한 번 읽기로

## 사례

### [EleutherAI/gpt-neox](../../analyses/EleutherAI__gpt-neox.md)

- 근거: [megatron/fused_kernels/scaled_upper_triang_masked_softmax.h · scaled_upper_triang_masked_softmax_warp_forward<input_t, output_t, acc_t, log2_elements>](https://github.com/EleutherAI/gpt-neox/blob/4b7d32bb7f6b96ce3ff6014b83a174a4448043d4/megatron/fused_kernels/scaled_upper_triang_masked_softmax.h)
- 학습에 쓰는 법: 행 길이가 작고 고정된 축소(행동 logit softmax, 소형 어텐션)는 행을 레지스터에 올리는 워프-당-행 커널로.
- 함정: 행 길이 상한(2048 등)마다 커널 인스턴스를 만든다 — 길면 레지스터 스필.
- 함정: 짧은 행은 워프 하나가 2행(WARP_BATCH=2) 처리해 유휴 레인 줄임.
- 함정: causal 마스크 밖 원소는 로드하지 않고 -inf로 채움(local_seq 경계).

```
constexpr int next_power_of_two = 1 << log2_elements;
constexpr int WARP_ITERATIONS = next_power_of_two / WARP_SIZE;
constexpr int WARP_BATCH = (next_power_of_two <= 128) ? 2 : 1;
constexpr int ELEMENTS_PER_LDG_STG = (WARP_ITERATIONS < 4) ? 1 : 4;
acc_t elements[WARP_BATCH][WARP_ITERATIONS];   // whole row in registers
copy_vector<input_t, ELEMENTS_PER_LDG_STG>(temp_data, src + ...);
```

