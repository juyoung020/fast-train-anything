//! tfa library: every module of the harness. `main.rs` is only the CLI front end, so integration
//! tests (`harness/tests/*.rs`) can call module code directly (`tfa::contract_types::Contract`, ...).
//!
//! Native-rebuild modules (T0 scaffold, filled by the W1 lanes — see
//! `skills/training-fast-anything/interfaces.md` for who owns which file):
//! frozen types `contract_types`, `card_types`, `facts_types`, `spec_types`, frozen CLI `native_cli`;
//! commands `baseline sol contract_check native_new facts card_record card_audit native_lint verify
//! bisect train_eq native_report agent_native`.

pub mod agent;
pub mod aggregate;
pub mod benchx;
pub mod cardbuild;
pub mod cards;
pub mod jobs;
pub mod mcp;
pub mod model;
pub mod numerics;
pub mod selftest;
pub mod tools;
pub mod unit;
pub mod util;
pub mod validate;

// native rebuild: frozen types and CLI surface (T0)
pub mod card_types;
pub mod contract_types;
pub mod facts_types;
pub mod native_cli;
pub mod spec_types;

// native rebuild: commands (one file per W1 task)
pub mod agent_native;
pub mod baseline;
pub mod bisect;
pub mod card_audit;
pub mod card_record;
pub mod contract_check;
pub mod facts;
pub mod native_lint;
pub mod native_new;
pub mod native_report;
pub mod sol;
pub mod spec_ask;
pub mod train_eq;
pub mod verify;
