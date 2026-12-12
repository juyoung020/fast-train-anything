# FSDP backward_prefetch=BACKWARD_PRE + limit_all_gathers + bf16 MixedPrecision + HYBRID_S… (`fsdp-prefetch-limit-allgathers`)

- 분류: `communication-overlap`
- 병목: `communication`, `memory-capacity`
- 사용 저장소: 1개

다른 이름: FSDP backward_prefetch=BACKWARD_PRE + limit_all_gathers + bf16 MixedPrecision + HYBRID_SHARD

## 사례

### [mlfoundations/open_lm](../../analyses/mlfoundations__open_lm.md)

- 근거: [open_lm/main.py · main](https://github.com/mlfoundations/open_lm/blob/9bb92ef1689333534b7057942a20d18a46d1fa52/open_lm/main.py)
- 학습에 쓰는 법: 다음 층 all-gather 를 역전파 계산과 겹치되, 동시 all-gather 수를 제한해 메모리 폭주 방지.
- 함정: 모든 워커에서 같은 시드로 초기화해야 reset_parameters 결과가 같다(코드 주석)
- 함정: meta 장치 생성(experimental_meta_device)으로 큰 모델 초기화 메모리 회피

```
if args.fsdp_backward_prefetch: fsdp_kwargs["backward_prefetch"] = BackwardPrefetch.BACKWARD_PRE
model = FSDP(model, auto_wrap_policy=transformer_auto_wrapper_policy, mixed_precision=mp_policy,
             limit_all_gathers=args.fsdp_limit_all_gathers, **fsdp_kwargs)
```

