//! fta-gen — the contract as code (generated project; template native/templates/rl_sim).
//! `contract_gen.rs` is regenerated from `native/contract.yaml` by `tfa native new --force`;
//! never edit it by hand. `l1.rs` runs one slot's L1 cases with sentinel-prefilled outputs.
use fta_core as _;
pub mod contract_gen;
pub mod cuda;
pub mod l1;
pub mod st;
pub use contract_gen::*;
