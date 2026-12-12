//! tfa library: every module of the harness. `main.rs` is only the CLI front end, so integration
//! tests (`harness/tests/*.rs`) can call module code directly (`tfa::contract_types::Contract`, ...).
//!
//! Native-rebuild modules (T0 scaffold; W1 lanes fill the command files — ownership in
//! `skills/training-fast-anything/interfaces.md`): frozen types `contract_types`, `spec_types`,
//! `status_types`, `audit_types`, `placement_types`, `result_types`, frozen CLI `native_cli`;
//! commands `baseline sol spec_ask contract_check native_new(+codegen) card_coverage card_audit
//! native_lint hook verify bisect train_eq native_report agent_native eval`.

pub mod agent;
pub mod aggregate;
pub mod benchx;
pub mod cardbuild;
pub mod cards;
pub mod jobs;
pub mod mcp;
pub mod model;
pub mod onto_search;
pub mod onto_place;
pub mod onto_update;
pub mod numerics;
pub mod selftest;
pub mod tools;
pub mod unit;
pub mod util;
pub mod validate;

// native rebuild: frozen types and CLI surface (T0)
pub mod audit_types;
pub mod contract_types;
pub mod placement_types;
pub mod native_cli;
pub mod result_types;
pub mod spec_types;
pub mod status_types;

// native rebuild: commands (one file per W1 task)
pub mod agent_native;
pub mod baseline;
pub mod native_rec;
pub mod bisect;
pub mod card_audit;
pub mod card_coverage;
pub mod codegen;
pub mod contract_check;
pub mod eval;
pub mod gap;
pub mod hook;
pub mod native_lint;
pub mod native_new;
pub mod native_report;
pub mod sol;
pub mod spec_ask;
pub mod train_eq;
pub mod verify;
