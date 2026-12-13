# Floats compared loosely only as /e-a/ <= tol*max(/e/,/a/,1), above 1e-6 needs explicit approval; ints, strings and 3 vs 3.0 exact (`float-relative-tolerance-parity`)

- Category: `verification`
- Bottleneck: `correctness-risk`, `numerical-drift`
- Repositories: 1

Also known as: Floats compared loosely only as |e-a| <= tol*max(|e|,|a|,1), above 1e-6 needs explicit approval; ints, strings and 3 vs 3.0 compared exactly

## Cases

### [erkamyaman/rust-anything](../../analyses/erkamyaman__rust-anything.md)

- Evidence: [src/tolerance.rs · near / check_bounded / LARGE](https://github.com/erkamyaman/rust-anything/blob/3bccc0f4bd2af69c12e742b23e511aded533cb47/src/tolerance.rs)
- Use in training: For GPU kernel ports with different FMA/op order, judge by a user-set relative tolerance instead of 'bit-identical', and show that value on the verdict's first line
- Pitfalls: Never widen tolerance to hide mismatches — differences outside tolerance are port bugs
- Pitfalls: tolerance is stored in the crate so later diff, gate, enable and report all use the same value

```
pub const LARGE: f64 = 1e-6;
pub(crate) fn near(e: f64, a: f64, tolerance: f64) -> bool {
    (e - a).abs() <= tolerance * e.abs().max(a.abs()).max(1.0)
}
```

