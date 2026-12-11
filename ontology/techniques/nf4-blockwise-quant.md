# 정규분포 분위수 4비트 코드북(NF4) 블록별 absmax 양자화 (`nf4-blockwise-quant`)

- 분류: `quantization`
- 병목: `memory-bandwidth`, `memory-capacity`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [bitsandbytes-foundation/bitsandbytes](../../analyses/bitsandbytes-foundation__bitsandbytes.md)

- 근거: [csrc/kernels.cu · dQuantizeNF4](https://github.com/bitsandbytes-foundation/bitsandbytes/blob/43bbf8bdef94f0120dba1a7180fd4baa9e077f04/csrc/kernels.cu), [csrc/kernels.cu · kQuantizeBlockwise](https://github.com/bitsandbytes-foundation/bitsandbytes/blob/43bbf8bdef94f0120dba1a7180fd4baa9e077f04/csrc/kernels.cu)
- 학습에 쓰는 법: 얼린 기반 가중치를 4비트로 두고 LoRA 만 학습(QLoRA)해 7B~70B 를 단일 GPU 에 올린다
- 함정: 양자화는 16칸 탐색 대신 4단 비교 트리(분기 4번), 경계값은 테스트로 생성
- 함정: 바이트당 2값 패킹, 상위 니블이 낮은 K 인덱스

```
if (x > 0.03979014977812767f)
    if (x > 0.3893125355243683f)         // 1
        if (x > 0.6427869200706482f)     // 11
            if (x > 0.8614784181118011f) // 111
                return 0b1111;
qvals[j] = dQuantizeNF4(((float)vals[2 * j]) * local_abs_max) << 4;
qvals[j] |= dQuantizeNF4(((float)vals[2 * j + 1]) * local_abs_max);
```

