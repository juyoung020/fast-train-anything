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

#[test]
fn second_session_is_refused_and_lock_frees_on_drop() {
    let dir = std::env::temp_dir().join(format!("fta-lock-test-{}", std::process::id()));
    std::env::set_var("FTA_PROF_LOCK_DIR", &dir);
    let a = SessionLock::acquire().expect("first session");
    let e = SessionLock::acquire().err().expect("overlap must be refused");
    assert!(e.contains("another GPU profiling session"), "{e}");
    drop(a);
    let _b = SessionLock::acquire().expect("lock released");
    let _ = std::fs::remove_dir_all(&dir);
}
