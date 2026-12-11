//! fta-core — pre-verified base parts for generated native training programs (T0 skeleton, frozen
//! module list). This crate is copied into a user project's `native/fta-core/` by `tfa native new`
//! (vendored source, not a dependency). Each part carries its techniques inside it: using the part
//! applies them. Every CUDA kernel has a Rust CPU reference `*_cpu`, bit-compatible where the part
//! says so. API per part: skills/training-fast-anything/interfaces.md §5.
//!
//! Built with CUDA when `cfg(fta_cuda)` (toolkit found at build time); [`CUDA`] tells callers.
//! Without it, `Ctx::new` returns the CPU context and every part runs its `*_cpu` path.

/// True when this build links the CUDA runtime and kernels.
pub const CUDA: bool = cfg!(fta_cuda);

// Module layout follows ontology/cards/vocab.yaml parts; descriptors in parts/<part>.yaml.
// A1 — foundation: arena, stream/event, graph, guard, shared types
pub mod arena;
pub mod graph;
pub mod guard;
pub mod stream;
pub mod types;

// A2 — device parts: tile, reduce, scan, philox + injected rng
pub mod philox;
pub mod reduce;
pub mod scan;
pub mod tile;

// A3 — training parts: fused MLP, cuBLASLt gemm, fused AdamW/Muon, PPO loss + GAE
pub mod gemm;
pub mod loss;
pub mod mlp;
pub mod optim;

// A4 — runner template (fixed part of the generated skeleton): runner, verify harness, replay, async io
pub mod io;
pub mod replay;
pub mod runner;
pub mod verify_harness;
