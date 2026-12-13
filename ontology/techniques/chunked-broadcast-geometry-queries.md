# Split point x face broadcast computation into chunks under a memory cap (~5e5 elements) (`chunked-broadcast-geometry-queries`)

- Category: `memory-layout`
- Bottleneck: `memory-capacity`, `python-overhead`
- Repositories: 1

Also known as: Point x face broadcast computation split into chunks sized by a memory cap (~5e5 elements)

## Cases

### [LSDOlab/lsdo_geo](../../analyses/LSDOlab__lsdo_geo.md)

- Evidence: [lsdo_geo/core/geometry/signed_distance.py · compute_solid_angles_3d](https://github.com/LSDOlab/lsdo_geo/blob/a52d21599ddf41c970a4df10caaa28ed4f27bd85/lsdo_geo/core/geometry/signed_distance.py)
- Use in training: For large batched broadcast ops, size chunks by intermediate tensor size to stay vectorized without memory blowup.
- Pitfalls: Brute-force O(points x faces) without spatial data structures (BVH etc.)

```
chunk_size = max(1, min(100, int(5e5 // max(len(faces), 1))))
for i in range(0, num_pts, chunk_size):
    q_chunk = query_pts[i : i + chunk_size, None, :]  # (C, 1, 3)
```

