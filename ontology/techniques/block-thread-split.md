# Split panels into blocks, one std::thread per block, partial sums after join (`block-thread-split`)

- Category: `cpu-parallel`
- Bottleneck: `wallclock-eval-cost`
- Repositories: 1

Also known as: Split panels into blocks with one std::thread per block and sum partials after join

## Cases

### [techwinder/flow5](../../analyses/techwinder__flow5.md)

- Evidence: [flow5-lib/analysis3d/panelanalysis.cpp · makeUnitRHSVectors / makeRHS / makeWakeContribution / makeRHSVWVelocities (hardware_concurrency split)](https://github.com/techwinder/flow5/blob/66031cf70c57454f56dd2be7add6d682f87eedd1/flow5-lib/analysis3d/panelanalysis.cpp), [flow5-lib/analysis3d/p3analysis.cpp · P3Analysis::getVelocityVector (per-block VBlock then sum)](https://github.com/techwinder/flow5/blob/66031cf70c57454f56dd2be7add6d682f87eedd1/flow5-lib/analysis3d/p3analysis.cpp)
- Use in training: Writing partial sums to per-block buffers and merging at the end gives lock-free parallel accumulation.
- Pitfalls: Creates and joins threads on every call - for small jobs the creation cost eats the gain (not a thread pool)
- Pitfalls: The BLAS thread count (openblas_set_num_threads/mkl_set_num_threads) is set separately - beware of nested oversubscription

