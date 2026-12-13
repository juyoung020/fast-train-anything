# kyegomez/OpenMythos analysis

- Commit 155430a88d2a98322fc4c79b2a067792c3c9579a / 14.9k stars / MIT / relevance: partial

## Overview
A recurrent-depth transformer (RDT) guessed from public literature. Prelude layers → a looped repeated block (up to 16 times, loop-index RoPE and per-depth LoRA) → Coda. Attention is MLA/GQA (flash-attn optional), the FFN is shared + routed MoE, with ACT halting. Includes a FineWeb-Edu FSDP pretraining script. No performance numbers.

## Techniques
1. **ACT early halting**: per-position cumulative probability, remainder handling, and break when all have stopped (`halted.all()`).
2. **Auxiliary-loss-free MoE balancing**: the bias only affects top-k selection.
3. **Fixed-shape sequence packing**: a rolling buffer concatenates documents into fixed length → removes FSDP recomputation and padding masks.
4. **bf16/fp16 MixedPrecision**, linear warmup → cosine LR.
5. **Atomic checkpoints**: tmp + os.replace, keep_last.
6. **Benchmark function**: warmup + median + synchronize.

## Anti-patterns (key)
```python
for i in range(self.topk):
    for eid in range(self.n_experts):
        mask = expert_ids == eid
        if not mask.any():      # host synchronization per expert
            continue
        out[mask] += token_scores[mask] * self.routed_experts[eid](flat[mask])
```
- Synchronizations and small GEMMs proportional to number of experts × top-k. The standard approach is to sort tokens by expert and do one grouped GEMM.
- KV cache `torch.cat` accumulation, and ACT `halted.all()` synchronization on every iteration.

## Use in training
For adaptive iterative computation use masks + rare exit checks, for variable length use packing, and for checkpoints use atomic writes. For sparse dispatch like MoE, use sorted/grouped operations instead of loops.

## Sources
- https://github.com/kyegomez/OpenMythos/blob/155430a88d2a98322fc4c79b2a067792c3c9579a/open_mythos/main.py
- https://github.com/kyegomez/OpenMythos/blob/155430a88d2a98322fc4c79b2a067792c3c9579a/training/3b_fine_web_edu.py
- https://github.com/kyegomez/OpenMythos/blob/155430a88d2a98322fc4c79b2a067792c3c9579a/tests/bench_vs_transformer.py
