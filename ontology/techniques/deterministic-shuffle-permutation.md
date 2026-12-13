# Compute index→sample with a pseudorandom permutation (_prp, Feistel-like) for deterministic, instantly resumable random access without a shuffle buffer (`deterministic-shuffle-permutation`)

- Category: `data-pipeline`
- Bottleneck: `correctness-risk`, `memory-capacity`
- Repositories: 1

Also known as: Compute index -> sample with a pseudo-random permutation (_prp, Feistel-like) for deterministic random access that resumes instantly without a shuffle buffer

## Cases

### [marin-community/levanter](../../analyses/marin-community__levanter.md)

- Evidence: [src/levanter/data/_prp.py · Permutation](https://github.com/marin-community/levanter/blob/982cef7f1d8d1a642b825fcd30ab1b44a912f478/src/levanter/data/_prp.py), [src/levanter/data/permutation.py · PermutationDataset / EraShufflingDataset](https://github.com/marin-community/levanter/blob/982cef7f1d8d1a642b825fcd30ab1b44a912f478/src/levanter/data/permutation.py)
- Use in training: Restoring the data position on resume is O(1) - no need to save shuffle state.

