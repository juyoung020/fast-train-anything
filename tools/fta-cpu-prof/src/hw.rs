//! CPU feature probes (x86_64 CPUID): Intel Processor Trace availability.

/// Human-readable Intel PT status. PT needs an Intel CPU with CPUID.(EAX=7,ECX=0):EBX[25] and an
/// OS trace path (Linux `intel_pt` PMU, Windows `ipt.sys`); fta-cpu-prof does not drive PT yet.
pub fn intel_pt_status() -> String {
    #[cfg(target_arch = "x86_64")]
    {
        use std::arch::x86_64::{__cpuid, __cpuid_count};
        let v = __cpuid(0);
        let mut vendor = [0u8; 12];
        vendor[..4].copy_from_slice(&v.ebx.to_le_bytes());
        vendor[4..8].copy_from_slice(&v.edx.to_le_bytes());
        vendor[8..].copy_from_slice(&v.ecx.to_le_bytes());
        let vendor = String::from_utf8_lossy(&vendor).into_owned();
        let pt = v.eax >= 7 && __cpuid_count(7, 0).ebx & (1 << 25) != 0;
        if !pt { return format!("unsupported: CPU {vendor} has no Intel Processor Trace (CPUID.7.0:EBX[25] = 0)"); }
        format!("available on CPU {vendor} (CPUID.7.0:EBX[25] = 1) but not collected: short-window PT snapshots are not implemented")
    }
    #[cfg(not(target_arch = "x86_64"))]
    { "unsupported: not x86_64".into() }
}

pub fn cpu_vendor() -> String {
    #[cfg(target_arch = "x86_64")]
    {
        let v = std::arch::x86_64::__cpuid(0);
        let mut b = [0u8; 12];
        b[..4].copy_from_slice(&v.ebx.to_le_bytes());
        b[4..8].copy_from_slice(&v.edx.to_le_bytes());
        b[8..].copy_from_slice(&v.ecx.to_le_bytes());
        String::from_utf8_lossy(&b).into_owned()
    }
    #[cfg(not(target_arch = "x86_64"))]
    { String::new() }
}

/// Per-instruction metrics from whatever counters were read, plus top-down (TMA) when the PMU
/// exposes the slot events. `events` = names the OS offers (ETW profile sources / perf events).
pub fn fill_derived(p: &mut crate::PmuCounters, events: &[String]) {
    if let Some(ins) = p.instructions.filter(|&i| i > 0) {
        let k = 1000.0 / ins as f64;
        if let Some(b) = p.branch_misses { p.derived.insert("branch-mpki".into(), b as f64 * k); }
        if let Some(c) = p.cache_misses { p.derived.insert("cache-mpki".into(), c as f64 * k); }
    }
    if let Some(ipc) = p.ipc { p.derived.insert("cpi".into(), if ipc > 0.0 { 1.0 / ipc } else { 0.0 }); }
    p.intel_pt = intel_pt_status();
    if !p.topdown.is_empty() { return; }
    let has = |n: &str| events.iter().any(|e| e.eq_ignore_ascii_case(n));
    p.topdown_reason = if has("TopdownSlots") || has("slots") {
        "top-down slot events are offered but not collected on this path".into()
    } else {
        format!("top-down (TMA) needs slot events (Intel `slots`/`topdown-*`, AMD Zen4 PMCx1A0-family); this CPU ({}) / OS path offers none: {:?}", cpu_vendor(), events)
    };
}
