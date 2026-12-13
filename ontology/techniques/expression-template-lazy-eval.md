# Fuse elementwise expressions like a+b*c into one loop and one packet op via expression templates (CwiseBinaryOp etc.) + evaluators (`expression-template-lazy-eval`)

- Category: `kernel-fusion`
- Bottleneck: `memory-bandwidth`, `memory-roundtrip`
- Repositories: 1

Also known as: Expression templates (CwiseBinaryOp etc.) + evaluators fuse elementwise expressions like a+b*c into one loop of packet ops; only products create temporaries without noalias

## Cases

### [libeigen/eigen](../../analyses/libeigen__eigen.md)

- Evidence: [Eigen/src/Core/CoreEvaluators.h · evaluator<CwiseBinaryOp>](https://github.com/libeigen/eigen/blob/4ac692e5408be98af64a5944f2ef45ad60d421f3/Eigen/src/Core/CoreEvaluators.h), [Eigen/src/Core/AssignEvaluator.h · dense_assignment_loop (LinearVectorizedTraversal)](https://github.com/libeigen/eigen/blob/4ac692e5408be98af64a5944f2ef45ad60d421f3/Eigen/src/Core/AssignEvaluator.h)
- Use in training: Single pass without intermediate arrays for CPU-side reward/observation computation
- Pitfalls: Capturing an expression with auto turns lazy evaluation into a dangling reference
- Pitfalls: Matrix products assume aliasing and create a temporary -> C.noalias() += A*B

