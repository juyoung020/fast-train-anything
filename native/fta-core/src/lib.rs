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

// A1 — foundation: context/streams/events, arena, CUDA Graph, step guard, shared types
pub mod arena;
pub mod graph;
pub mod guard;
pub mod stream;
pub mod types;

// A2 — math: Philox + injected RNG, deterministic reduce + discounted scan, fused MLP, cuBLASLt GEMM
pub mod gemm;
pub mod mlp;
pub mod reduce;
pub mod rng;

// A3 — training: fused AdamW/Muon, PPO loss, rollout skeleton, async log/checkpoint + safetensors
pub mod io;
pub mod loss;
pub mod optim;
pub mod rollout;
