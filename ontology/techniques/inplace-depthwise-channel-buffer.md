# depthwise 합성곱을 채널 하나씩 임시 버퍼로 복사 후 출력을 입력 자리에 덮어쓰기 (`inplace-depthwise-channel-buffer`)

- 분류: `memory-saving`
- 병목: `memory-capacity`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [mit-han-lab/tinyengine](../../analyses/mit-han-lab__tinyengine.md)

- 근거: [TinyEngine/src/kernels/int_forward_op/patchpadding_depthwise_kernel3x3_stride1_inplace_CHW.c · patchpadding_depthwise_kernel3x3_stride1_inplace_CHW](https://github.com/mit-han-lab/tinyengine/blob/47bb283ce9d7e33c6fea623b3792726046dc9cfa/TinyEngine/src/kernels/int_forward_op/patchpadding_depthwise_kernel3x3_stride1_inplace_CHW.c)
- 학습에 쓰는 법: 채널 독립 연산(정규화·depthwise·원소별)은 출력 버퍼를 따로 잡지 말고 제자리 갱신 + 채널 하나 크기 임시 버퍼
- 함정: stride 2는 출력이 작아 덮어쓰기 순서가 달라짐 — 별도 커널과 스케줄러 표시(stride2_inplace_idx)
- 함정: 채널 간 의존이 있는 연산(일반 conv)엔 불가

```
q7_t *inplace_out = input;           // 출력 = 입력 위치
for (c = 0; c < input_ch; c++){
    ... // 채널 c 를 HWC -> CHW 로 cols_8b(채널 1개 크기, 패딩 포함)에 복사
    patch_depthwise_kernel3x3_stride1_inplace_kernel_CHW(..., inplace_out, ..., cols_8b_start, ...);
    inplace_out++; input++; ksrc += 9;
}
```

