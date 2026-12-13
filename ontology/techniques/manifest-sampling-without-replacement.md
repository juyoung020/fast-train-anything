# Sample shards without replacement from a manifest for exact token progress per checkpoint (`manifest-sampling-without-replacement`)

- Category: `data-pipeline`
- Bottleneck: `correctness-risk`, `dataloader-stall`
- Repositories: 1

Also known as: Sample shards without replacement based on the manifest so the token count advances exactly per checkpoint

## Cases

### [mlfoundations/open_lm](../../analyses/mlfoundations__open_lm.md)

- Evidence: [open_lm/data.py · get_wds_dataset](https://github.com/mlfoundations/open_lm/blob/9bb92ef1689333534b7057942a20d18a46d1fa52/open_lm/data.py), [README.md · Dataset manifest](https://github.com/mlfoundations/open_lm/blob/9bb92ef1689333534b7057942a20d18a46d1fa52/README.md)
- Use in training: Manage shard consumption deterministically so the same data is not seen again on resume.

