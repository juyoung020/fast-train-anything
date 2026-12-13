# FSDP backward_prefetch=BACKWARD_PRE + limit_all_gathers + bf16 MixedPrecision + HYBRID_S… (`fsdp-prefetch-limit-allgathers`)

- Category: `communication-overlap`
- Bottleneck: `communication`, `memory-capacity`
- Repositories: 1

Also known as: FSDP backward_prefetch=BACKWARD_PRE + limit_all_gathers + bf16 MixedPrecision + HYBRID_SHARD

## Cases

### [mlfoundations/open_lm](../../analyses/mlfoundations__open_lm.md)

- Evidence: [open_lm/main.py · main](https://github.com/mlfoundations/open_lm/blob/9bb92ef1689333534b7057942a20d18a46d1fa52/open_lm/main.py)
- Use in training: Overlap the next layer's all-gather with backward compute while limiting the number of concurrent all-gathers to prevent memory blowup.
- Pitfalls: All workers must initialize with the same seed for reset_parameters results to match (code comment)
- Pitfalls: Meta-device creation (experimental_meta_device) avoids large-model initialization memory

```
if args.fsdp_backward_prefetch: fsdp_kwargs["backward_prefetch"] = BackwardPrefetch.BACKWARD_PRE
model = FSDP(model, auto_wrap_policy=transformer_auto_wrapper_policy, mixed_precision=mp_policy,
             limit_all_gathers=args.fsdp_limit_all_gathers, **fsdp_kwargs)
```

