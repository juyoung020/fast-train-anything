# Reintroduce bugs to verify the verifier (`negative-verification`)

- Category: `verification`
- Bottleneck: `correctness-risk`
- Repositories: 2

Also known as: Use --negative to revert one real bug fix and confirm the validator catches it / selftest — plants 17 deliberately wrong ports (no-op, always throws, recorded-value table, calls original, embeds cases, etc.) and checks diff/gate rejects each

## Cases

### [erkamyaman/rust-anything](../../analyses/erkamyaman__rust-anything.md)

- Evidence: [src/selftest.rs · PLANTS](https://github.com/erkamyaman/rust-anything/blob/3bccc0f4bd2af69c12e742b23e511aded533cb47/src/selftest.rs)
- Use in training: Validate tfa's parity/gate checkers themselves with deliberately wrong kernels (constant return, recorded-value table, ignored NaN)
- Pitfalls: 'Caught' counts only when the check designed for that bug rejects it

### [juyoung020/jsbsim-f16-cuda](../../analyses/juyoung020__jsbsim-f16-cuda.md)

- Evidence: [jsbsim_f16_cuda/fdm_verify.py · --negative](https://github.com/juyoung020/jsbsim-f16-cuda/blob/1462017f6a5c724f9780c5d65b0c9552538ef426/jsbsim_f16_cuda/fdm_verify.py)
- Effect: claim: Removing the vertical centrifugal term (0.2% g) fails with w-dot error 100x the threshold; source: docs/verification.md; conditions: both torch and kernel
- Use in training: After building a cross-check validator, first confirm it detects a revived known bug.

