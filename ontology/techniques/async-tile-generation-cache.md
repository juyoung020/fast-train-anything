# Generate terrain quadtree tile meshes and colliders on AsyncComputeTaskPool, DashMap cache (`async-tile-generation-cache`)

- Category: `async-pipelining`
- Bottleneck: `tail-latency`
- Repositories: 1

Also known as: Generate terrain quadtree tile meshes and colliders in AsyncComputeTaskPool, with a DashMap cache

## Cases

### [wesfly/kestrel](../../analyses/wesfly__kestrel.md)

- Evidence: [src/scenery/terrain.rs · TileCache (Arc<DashMap>) / Task<Option<(Mesh, Collider)>>](https://github.com/wesfly/kestrel/blob/86cba907d341b50336ea6e04e205edf29f24d021/src/scenery/terrain.rs)
- Use in training: Move environment-asset (terrain, obstacle) generation into asynchronous work outside the main step loop and cache it to remove step-latency spikes.

