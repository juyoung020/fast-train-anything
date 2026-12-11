//! Merge in-process instrumentation (fta-instr zones, fta_region.cuh kernel regions) into the
//! session, mapped onto the session clock (CUPTI ns = host ns + `clock.cupti_minus_host_ns`).
use crate::output::RunInfo;
use fta_prof_model::Session;
use std::path::Path;

pub const MAX_REGION_EVENTS: usize = 200_000;

/// Distributed rank from the usual launcher variables.
pub fn rank_from_env() -> (Option<u32>, Option<u32>) {
    let get = |ks: &[&str]| ks.iter().find_map(|k| std::env::var(k).ok().and_then(|v| v.parse().ok()));
    (get(&["FTA_RANK", "RANK", "OMPI_COMM_WORLD_RANK", "PMI_RANK", "SLURM_PROCID"]), get(&["FTA_WORLD_SIZE", "WORLD_SIZE", "OMPI_COMM_WORLD_SIZE", "PMI_SIZE", "SLURM_NTASKS"]))
}

pub fn merge(s: &mut Session, zones: &Path, regions: &Path, info: &mut RunInfo) {
    let shift = s.clock.cupti_minus_host_ns.unwrap_or(0.0);
    let to_session = |ns: u64| (ns as f64 + shift).max(0.0) as u64;
    if zones.exists() {
        match fta_instr::zone::read(zones) {
            Ok(z) => {
                let cal = z.calibration();
                let mut zs = z.zones(&cal);
                for x in zs.iter_mut() { x.start_ns = to_session(x.start_ns); x.end_ns = to_session(x.end_ns); }
                info.collectors.push(format!("zones ({} zones, {} dropped events, TSC {:.1} MHz resid {:.0} ns over {} pairs)", zs.len(), z.dropped, cal.tsc_hz() / 1e6, cal.resid_ns, z.cal.len()));
                s.clock.tsc_hz = cal.tsc_hz(); s.clock.tsc_resid_ns = cal.resid_ns; s.clock.tsc_pairs = z.cal.len() as u32; s.clock.calib_us = z.start_calib_us as f64;
                s.zones = zs;
            }
            Err(e) => info.notes.push(format!("zones: {e}")),
        }
    }
    if regions.exists() {
        match fta_instr::region::read(regions) {
            Ok(r) => {
                let mut ev = r.events(MAX_REGION_EVENTS);
                for x in ev.iter_mut() { x.start_ns = to_session(x.start_ns); x.end_ns = to_session(x.end_ns); }
                s.clock.gpu_offset_ns = r.cal.mean_offset().map(|o| o + shift);
                s.clock.gpu_uncert_ns = r.cal.best_uncert();
                s.clock.gpu_pairs = r.cal.samples.len() as u32;
                info.collectors.push(format!("gpu regions ({} records, {} dropped, {} clock samples, +-{:.0} ns)", r.recs.len(), r.dropped, r.cal.samples.len(), r.cal.best_uncert().unwrap_or(0.0)));
                s.regions = ev;
            }
            Err(e) => info.notes.push(format!("regions: {e}")),
        }
    }
}
