# Run original and port side by side on new seeds to find mismatches the recording missed; add cases with --keep (`differential-fuzzing`)

- Category: `verification`
- Bottleneck: `correctness-risk`
- Repositories: 1

Also known as: Run original and port together on new seeds to find mismatches recording missed, adding them to cases via --keep

## Cases

### [erkamyaman/rust-anything](../../analyses/erkamyaman__rust-anything.md)

- Evidence: [src/fuzz.rs · fuzz (seed, time, keep, generator, journal)](https://github.com/erkamyaman/rust-anything/blob/3bccc0f4bd2af69c12e742b23e511aded533cb47/src/fuzz.rs)
- Use in training: After porting an env kernel, keep feeding random states/actions under a time limit and freeze divergence points as cases
- Pitfalls: Separate fix lane and exploration lane: don't search for new inputs while fixing diffs

