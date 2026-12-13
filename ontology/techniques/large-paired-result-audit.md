# Independent audit of 17,372 before/after result pairs (34,744 calls): no convergence loss, no outer-iteration change, max objective difference 0.0 (`large-paired-result-audit`)

- Category: `verification`
- Bottleneck: `correctness-risk`
- Repositories: 1

Also known as: Verify before/after results with an independent audit of 17,372 pairs (34,744 calls). No convergence loss, no change in outer iteration count, max objective difference 0.0

## Cases

### [dietmarwo/SQP-craft](../../analyses/dietmarwo__SQP-craft.md)

- Evidence: [docs/performance-30/RESULTS.md · Paired independent NLP audit](https://github.com/dietmarwo/SQP-craft/blob/912875425e277750b42ccba992d4561e8d4a0da2/docs/performance-30/RESULTS.md)
- Use in training: After speed changes, audit result identity (including iteration counts) on a large set of paired inputs.
- Pitfalls: The direct QP path changed the last bit on 1,036 CUTEst problems and was flagged for review

