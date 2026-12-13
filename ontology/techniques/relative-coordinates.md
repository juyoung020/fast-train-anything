# Local origin instead of large absolute coordinates (`relative-coordinates`)

- Category: `precision`
- Bottleneck: `numerical-drift`
- Repositories: 3

Also known as: Keep large-world precision with big_space grid cells (100 m) + local coordinates inside the cell / Normalize the mesh to a unit box, compute, then restore at the end / Transform observations into the agent-centric frame (relative position and heading)

## Cases

### [Emerge-Lab/gpudrive](../../analyses/Emerge-Lab__gpudrive.md)

- Evidence: [src/knn.hpp · relativeObservation](https://github.com/Emerge-Lab/gpudrive/blob/aa48a431ed127a37610cc2176db30ec73d0c55df/src/knn.hpp)
- Use in training: Relative instead of absolute map coordinates (km scale) for fp32 precision and policy generalization

### [MmgTools/mmg](../../analyses/MmgTools__mmg.md)

- Evidence: [src/common/scalem.c · MMG5_boundingBox / MMG5_scale_meshAndSol](https://github.com/MmgTools/mmg/blob/8ed2259164fa4c90be6301d247ecb1db7bd61228/src/common/scalem.c), [src/mmg3d/libmmg3d.c · MMG5_unscaleMesh](https://github.com/MmgTools/mmg/blob/8ed2259164fa4c90be6301d247ecb1db7bd61228/src/mmg3d/libmmg3d.c)
- Use in training: Normalize states and observations into a fixed box so tolerances and comparison ops stay consistent even in FP32
- Pitfalls: The size map (metric) and tolerances must be scaled by the same factor (scalem.c handles them together)

```
*dd = 1.0 / mesh->info.delta;
for (k=1; k<=mesh->np; k++) { ... ppt->c[i] = dd * (ppt->c[i] - mesh->info.min[i]); }
```

### [wesfly/kestrel](../../analyses/wesfly__kestrel.md)

- Evidence: [src/big_space_compatibility.rs · CELL_SIZE / sync_to_avian / sync_from_avian](https://github.com/wesfly/kestrel/blob/86cba907d341b50336ea6e04e205edf29f24d021/src/big_space_compatibility.rs)
- Use in training: When running a wide-airspace sim in fp32, use cell + local coordinates instead of large absolute coordinates to avoid precision loss.
- Pitfalls: Physics engine and grid coordinates are synchronized in both directions every FixedPostUpdate

```
pub const CELL_SIZE: f64 = 100.0;
```

