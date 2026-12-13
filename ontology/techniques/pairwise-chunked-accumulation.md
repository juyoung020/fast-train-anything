# Push per-CHUNK partial sums along k on a stack and merge ruler-function (bsr(step & -step)) times: binary tree summation, O(log k) error (`pairwise-chunked-accumulation`)

- Category: `precision`
- Bottleneck: `numerical-drift`
- Repositories: 1

Also known as: Push partial sums accumulated per CHUNK along k onto a stack and merge a ruler-function (bsr(step & -step)) number of times - binary-tree summation keeps error at O(log k)

## Cases

### [Mozilla-Ocho/llamafile](../../analyses/Mozilla-Ocho__llamafile.md)

- Evidence: [llamafile/tinyblas_cpu.h · tinyBLAS::gemm (stack[bsr(k / CHUNK + 1) + 1][RN][RM], rule = bsr(step & -step))](https://github.com/Mozilla-Ocho/llamafile/blob/389ca81d4bdd5bfe0f2be86dfae3a05cb7606cff/llamafile/tinyblas_cpu.h)
- Use in training: Same operation count without losing precision in long fp16/bf16 sums (large k, long-episode return sums)
- Pitfalls: Stack partial sums use memory (outside registers) of RN×RM×log levels

```
// With the F32, F16, and BF16 data types, the accumulation of roundoff
// errors will only grow logarithmically, thanks to the ruler function.
for (rule = bsr(step & -step); --rule;)
    for (--sp, j = 0; j < RN; ++j)
        for (i = 0; i < RM; ++i)
            Cv[j][i] += stack[sp][j][i];
```

