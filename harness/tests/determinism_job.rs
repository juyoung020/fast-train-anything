#[test]
fn region_timing_flag_is_not_an_output_difference() {
    let d = std::env::temp_dir().join(format!("tfa_det_job_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).unwrap();
    std::fs::write(d.join("outputs_0.txt"), "seed 0 steps 10 bytes 64 fnv1a 00000000000000aa regions true\nbuf obs 11\n").unwrap();
    std::fs::write(d.join("outputs_1.txt"), "seed 0 steps 10 bytes 64 fnv1a 00000000000000aa regions false\nbuf obs 11\n").unwrap();
    assert_eq!(tfa::determinism::from_job(&d).verdict, "pass");
    std::fs::write(d.join("outputs_1.txt"), "seed 0 steps 10 bytes 64 fnv1a 00000000000000ab regions false\nbuf obs 12\n").unwrap();
    let o = tfa::determinism::from_job(&d);
    assert_eq!(o.verdict, "fail");
    assert_eq!(o.data["differing_buffers"], serde_json::json!(["obs"]));
    let _ = std::fs::remove_dir_all(&d);
}
