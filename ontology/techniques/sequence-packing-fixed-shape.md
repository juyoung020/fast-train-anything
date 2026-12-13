# Concatenate documents and cut into fixed-length chunks: same shape every step (no padding mask) (`sequence-packing-fixed-shape`)

- Category: `preprocessing-reduction`
- Bottleneck: `dataloader-stall`, `preprocessing-cost`, `recompilation`
- Repositories: 1

Also known as: Concatenate documents and cut into fixed-length chunks so every step has the same shape (no padding mask needed)

## Cases

### [kyegomez/OpenMythos](../../analyses/kyegomez__OpenMythos.md)

- Evidence: [training/3b_fine_web_edu.py · dataset __iter__ (rolling buffer)](https://github.com/kyegomez/OpenMythos/blob/155430a88d2a98322fc4c79b2a067792c3c9579a/training/3b_fine_web_edu.py)
- Use in training: Pack variable-length episodes/sequences into fixed-length chunks to fix shapes (removes recompiles and padding waste).

```
Documents are concatenated into a rolling buffer and sliced into fixed-length chunks ...
This keeps every step at the same shape, which under FSDP avoids recompute from
variable-length inputs and removes the need for a pad-aware attention mask.
```

