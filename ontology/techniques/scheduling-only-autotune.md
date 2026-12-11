# 품질 무관 스케줄링 손잡이만 결정론적 재생으로 자동 튜닝 (`scheduling-only-autotune`)

- 분류: `measurement`
- 병목: `developer-time`, `measurement-error`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [JustVugg/colibri](../../analyses/JustVugg__colibri.md)

- 근거: [c/autotune.py · TUNABLE_KEYS](https://github.com/JustVugg/colibri/blob/3f367b9bd0b426db1856948c0df94219e1b1a0b7/c/autotune.py)
- 학습에 쓰는 법: 학습 처리량 튜너는 스레드 수·파이프라인 깊이 같은 결과 불변 손잡이만 돌리고, 결과를 바꾸는 설정(정밀도·배치 등)은 정확도 게이트로 따로 판정한다.

```
# Only scheduling / placement knobs belong here.  Quality-affecting knobs such
# as TOPK, TOPP, DRAFT, quantization and CACHE_ROUTE are intentionally excluded.
TUNABLE_KEYS = frozenset({"OMP_NUM_THREADS", "COLI_NUMA", "PIPE", "DIRECT", ...})
```

