# k 축을 CHUNK 단위로 누산한 부분합을 스택에 쌓고 룰러 함수(bsr(step & -step)) 횟수만큼 병합 — 이진 트리 합산으로 오차가 O(log k) (`pairwise-chunked-accumulation`)

- 분류: `precision`
- 병목: `numerical-drift`
- 사용 저장소: 1개

## 사례

### [Mozilla-Ocho/llamafile](../../analyses/Mozilla-Ocho__llamafile.md)

- 근거: [llamafile/tinyblas_cpu.h · tinyBLAS::gemm (stack[bsr(k / CHUNK + 1) + 1][RN][RM], rule = bsr(step & -step))](https://github.com/Mozilla-Ocho/llamafile/blob/389ca81d4bdd5bfe0f2be86dfae3a05cb7606cff/llamafile/tinyblas_cpu.h)
- 학습에 쓰는 법: fp16/bf16 긴 합산(큰 k, 긴 에피소드 리턴 합) 에서 정밀도를 떨어뜨리지 않고 같은 연산량
- 함정: 스택 부분합 RN×RM×log 단계만큼 메모리(레지스터 밖) 사용

```
// With the F32, F16, and BF16 data types, the accumulation of roundoff
// errors will only grow logarithmically, thanks to the ruler function.
for (rule = bsr(step & -step); --rule;)
    for (--sp, j = 0; j < RN; ++j)
        for (i = 0; i < RM; ++i)
            Cv[j][i] += stack[sp][j][i];
```

