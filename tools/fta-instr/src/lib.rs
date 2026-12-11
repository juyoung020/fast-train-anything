//! fta-instr: in-process instrumentation for fta-prof.
//! - [`zone`]: zone API (rdtsc + per-thread SPSC ring + collector thread), C ABI in include/fta_zone.h
//! - [`clock`]: TSC/host/GPU-globaltimer calibration
//! - [`region`]: reader for GPU kernel region files (include/fta_region.cuh)
pub mod clock;
pub mod region;
pub mod zone;
