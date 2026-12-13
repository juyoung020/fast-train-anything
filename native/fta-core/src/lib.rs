//! Built with CUDA when `cfg(fta_cuda)` (toolkit found at build time); [`CUDA`] tells callers.
pub const CUDA: bool = cfg!(fta_cuda);

pub mod arena;
pub mod graph;
pub mod guard;
pub mod stream;
pub mod types;

pub mod philox;
pub mod reduce;
pub mod scan;
pub mod tile;

pub mod gemm;
pub mod loss;
pub mod mlp;
pub mod optim;

pub mod io;
pub mod replay;
pub mod runner;
pub mod probe;
pub mod verify_harness;
