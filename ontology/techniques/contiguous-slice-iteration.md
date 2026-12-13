# Take queries as contiguous per-table slices for compiler autovectorization (AVX2) (`contiguous-slice-iteration`)

- Category: `simd-intrinsics`
- Bottleneck: `instruction-throughput`, `python-overhead`
- Repositories: 1

Also known as: Receive queries as per-table contiguous slices for compiler auto-vectorization (AVX2)

## Cases

### [bevyengine/bevy](../../analyses/bevyengine__bevy.md)

- Evidence: [benches/benches/bevy_ecs/iteration/iter_simple_contiguous_avx2.rs · Benchmark::run (contiguous_iter_mut, #[target_feature(enable = "avx2")])](https://github.com/bevyengine/bevy/blob/3818d2003a0f3f1ac4b7ed188a60995cbccfcfcc/benches/benches/bevy_ecs/iteration/iter_simple_contiguous_avx2.rs)
- Use in training: Write entity loops as contiguous slice kernels instead of per-entity iterators to get SIMD.
- Pitfalls: Change-detection tick updates reduce the slice-iteration benefit, so a separate no_detection variant bench exists

```
#[target_feature(enable = "avx2")]
unsafe fn exec(position: &mut [Position], velocity: &[Velocity]) {
    for i in 0..position.len() { position[i].0 += velocity[i].0; }
}
let iter = self.1.contiguous_iter_mut(&mut self.0).unwrap();
```

