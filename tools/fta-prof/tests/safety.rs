//! CPU-only: TDR guard and machine-wide session lock (no GPU is touched).
use fta_prof::safety::*;
use std::collections::BTreeMap;

#[test]
fn tdr_registry_parse() {
    let out = "\r\nHKEY_LOCAL_MACHINE\\SYSTEM\\CurrentControlSet\\Control\\GraphicsDrivers\r\n    TdrDelay    REG_DWORD    0x3c\r\n";
    assert_eq!(parse_tdr_delay(out), Some(60.0));
    assert_eq!(parse_tdr_delay("ERROR: The system was unable to find the specified registry key or value."), None);
}

#[test]
fn long_launches_are_never_replayed() {
    let mut m = BTreeMap::new();
    m.insert("short".to_string(), 5_000_000u64); // 5 ms
    m.insert("kart_rollout".to_string(), 1_400_000_000u64); // 1.4 s cooperative megakernel
    let picks: Vec<String> = ["short", "kart_rollout", "unseen"].iter().map(|s| s.to_string()).collect();
    let (ok, no) = tdr_safe_kernels(&picks, &m, 2.0);
    assert_eq!(ok, vec!["short".to_string()]);
    assert_eq!(no.len(), 2);
    assert!(no[0].contains("TDR"));
}

// one test owns FTA_PROF_LOCK_DIR (env is process-wide)
#[test]
fn counter_lock_is_shared_safely() {
    use std::time::{Duration, Instant};
    let dir = std::env::temp_dir().join(format!("fta-lock-test-{}", std::process::id()));
    std::env::set_var("FTA_PROF_LOCK_DIR", &dir);

    // two holders: the second does not get counters (-> trace-only run), with a reason for the report
    let a = CounterLock::try_acquire().expect("first holder");
    let e = CounterLock::try_acquire().err().expect("second holder must not get counters");
    assert!(e.contains("held by another fta-prof session"), "{e}");
    assert!(skipped_note("pm-sampling", &e).contains("trace, NVML and CPU sampling ran normally"));

    // bounded wait that runs out -> still no counters, waited about the bound
    let t = Instant::now();
    let e = CounterLock::acquire_within(Duration::from_millis(300)).err().expect("busy for the whole wait");
    assert!(t.elapsed() >= Duration::from_millis(300) && t.elapsed() < Duration::from_secs(3), "{:?}", t.elapsed());
    assert!(e.contains("waited"), "{e}");

    // second holder waits and gets the lock once the first releases (drop)
    let h = std::thread::spawn(|| CounterLock::acquire_within(Duration::from_secs(10)).map(|_| ()));
    std::thread::sleep(Duration::from_millis(250));
    drop(a);
    h.join().unwrap().expect("waiter gets the lock after release");

    // released on drop
    let b = CounterLock::try_acquire().expect("lock released");
    drop(b);
    let _c = CounterLock::try_acquire().expect("released again");
    let _ = std::fs::remove_dir_all(&dir);
}
