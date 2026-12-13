# Write checkpoints to a temp file and swap with os.replace, keep only the latest N (`atomic-checkpoint-write`)

- Category: `postprocessing-reduction`
- Bottleneck: `correctness-risk`, `postprocessing-cost`
- Repositories: 1

Also known as: Write checkpoints to a temp file and swap via os.replace, keeping only the latest N

## Cases

### [kyegomez/OpenMythos](../../analyses/kyegomez__OpenMythos.md)

- Evidence: [training/3b_fine_web_edu.py · save_checkpoint](https://github.com/kyegomez/OpenMythos/blob/155430a88d2a98322fc4c79b2a067792c3c9579a/training/3b_fine_web_edu.py)
- Use in training: So the previous checkpoint is not corrupted if a long run dies during saving.

```
tmp_path = final_path + ".tmp"
...
os.replace(tmp_path, final_path)
```

