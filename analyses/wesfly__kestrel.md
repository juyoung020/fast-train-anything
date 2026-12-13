# wesfly/kestrel analysis

- Commit 86cba907d341b50336ea6e04e205edf29f24d021 / 87 stars / Rust / relevance: partial

## Overview
A Bevy game-engine flight simulation. Physics is avian3d and the flight model is the avian_fdm crate (external). It is far from training speedups, but large-world coordinate precision, asynchronous asset generation and build profiles are worth a look.

## Techniques
1. **Grid-relative coordinates** (`big_space_compatibility.rs`): 100 m cells + local coordinates, synchronized in both directions with physics.
2. **Asynchronous terrain tiles** (`scenery/terrain.rs`): meshes and colliders via AsyncComputeTaskPool tasks, an Arc<DashMap> tile cache.
3. **Build profile** (`Cargo.toml`): release with fat LTO, codegen-units 1; dev with opt-level 3 for dependencies only + dynamic_linking.

## Use in training
When implementing a large-airspace air-combat simulation in fp32, use relative coordinates, and build training binaries with LTO.

## Sources
- https://github.com/wesfly/kestrel/blob/86cba907d341b50336ea6e04e205edf29f24d021/src/big_space_compatibility.rs
- https://github.com/wesfly/kestrel/blob/86cba907d341b50336ea6e04e205edf29f24d021/src/scenery/terrain.rs
- https://github.com/wesfly/kestrel/blob/86cba907d341b50336ea6e04e205edf29f24d021/Cargo.toml
