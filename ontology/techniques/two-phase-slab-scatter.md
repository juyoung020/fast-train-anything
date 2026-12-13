# Group cells into z-slabs, even slabs then odd slabs concurrently: two-phase scatter-add without atomics or locks (8-color pass -> 2 joins) (`two-phase-slab-scatter`)

- Category: `thread-sync-reduction`
- Bottleneck: `cache-miss`, `load-imbalance`, `lock-contention`
- Repositories: 1

Also known as: Group cells into z-slabs; even slabs concurrently then odd slabs concurrently, a two-phase scatter-add parallel without atomics or locks (8 color passes -> 2 joins)

## Cases

### [CNCKitchen/smartInfillGenerator](../../analyses/CNCKitchen__smartInfillGenerator.md)

- Evidence: [crates/filasim-core/src/mg.rs · Level::slabs comment / Level::build_slabs / Level::apply_k32 (for phase in 0..2, slabs.iter().skip(phase).step_by(2))](https://github.com/CNCKitchen/smartInfillGenerator/blob/32e368c853caebdc530e6e50fc63ed5afdca7778/crates/filasim-core/src/mg.rs)
- Use in training: Handle particle->grid and element->node scatter with two-phase spatial partitioning instead of atomics. Sync points also drop from 8 to 2.
- Pitfalls: unsafe relies on the invariant that same-phase slabs are at least two cells apart in z (UnsafeSlice)
- Pitfalls: Split slab boundaries by active cell count for load balance

```
for phase in 0..2 {
    let slabs: Vec<&Vec<u32>> = self.slabs.iter().skip(phase).step_by(2).collect();
    // SAFETY: same-phase slabs are ≥2 cells apart in z.
    par::for_each(&slabs, |slab| {
        for &ci in slab.iter() {
            unsafe { self.apply_cell_both::<COLUMN>(ci as usize, x, &ys) };
```

