use std::path::{Path, PathBuf};
use tfa::audit_types::PassFail;
use tfa::native_lint::lint;

fn tree(name: &str, files: &[(&str, &str)]) -> PathBuf {
    let d = std::env::temp_dir().join(format!("tfa-lint-{name}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    for (f, t) in files {
        let p = d.join(f);
        std::fs::create_dir_all(p.parent().unwrap()).unwrap();
        std::fs::write(p, t).unwrap();
    }
    d
}

fn rules(d: &Path, rr: Option<&Path>) -> Vec<String> {
    lint(d, &[], rr).hits.into_iter().map(|h| format!("{}:{}:{}", h.rule, h.file, h.line)).collect()
}

#[test]
fn flags_python_spawn() {
    let d = tree("py", &[("sim/src/lib.rs", "fn f() {\n    let _ = std::process::Command::new(\"python\").arg(\"ref.py\").status();\n}\n// Command::new(\"python\") in a comment is fine\n")]);
    assert_eq!(rules(&d, None), vec!["comment:sim/src/lib.rs:4", "spawns-python:sim/src/lib.rs:2"]);
}

#[test]
fn flags_torch_link_in_build_rs() {
    let d = tree(
        "torch",
        &[
            ("policy/build.rs", "fn main() {\n    println!(\"cargo:rustc-link-lib=torch_cuda\");\n    println!(\"cargo:rustc-link-lib=cudart\");\n}\n"),
            ("policy/Cargo.toml", "[package]\nname = \"policy\"\n[dependencies]\ntch = \"0.17\"\nfta-core = { path = \"../fta-core\" }\n"),
            ("policy/kernels/k.cu", "#include <torch/extension.h>\n#include \"common.cuh\"\n"),
        ],
    );
    let r = rules(&d, None);
    assert_eq!(r, vec!["links-framework:policy/Cargo.toml:4", "links-framework:policy/build.rs:2", "links-framework:policy/kernels/k.cu:1"], "{r:?}");
}

#[test]
fn flags_reference_path() {
    let reference = std::env::temp_dir().join(format!("tfa-lint-ref-{}", std::process::id()));
    std::fs::create_dir_all(&reference).unwrap();
    let src = format!("const A: &str = \"{}\";\nfn g() {{ let _ = std::env::var(\"FTA_REFERENCE_ROOT\"); }}\n", reference.join("train.py").display().to_string().replace('\\', "/"));
    let d = tree("ref", &[("obs/src/lib.rs", &src)]);
    assert_eq!(rules(&d, Some(&reference)), vec!["reads-reference:obs/src/lib.rs:1", "reads-reference:obs/src/lib.rs:2"]);
}

#[test]
fn flags_truth_read() {
    let d = tree("truth", &[("algo/src/lib.rs", "fn h() {\n    let _ = std::fs::read(\"../.tfa/baseline/truth/seed0.safetensors\");\n    let _ = load(\"heldout/seed1.safetensors\");\n    let truthy = 1;\n}\n")]);
    assert_eq!(rules(&d, None), vec!["reads-truth:algo/src/lib.rs:2", "reads-truth:algo/src/lib.rs:3"]);
}

#[test]
fn clean_on_fixture() {
    let native = Path::new(env!("CARGO_MANIFEST_DIR")).join("../native");
    let l = lint(&native, &[], None);
    assert_eq!(l.verdict, PassFail::Pass, "{:?}", l.hits);
    let d = tree("only", &[("sim/a.rs", "fn a() {}\n"), ("policy/b.rs", "use tch::Tensor;\n")]);
    assert!(lint(&d, &[PathBuf::from("sim")], None).hits.is_empty());
    assert_eq!(lint(&d, &[], None).hits.len(), 1);
}

#[test]
fn loop_kernel_reads_draws_through_fta_rng_at() {
    let bad = "__global__ void k(FtaRng r) {\n    for (long long it = 0; it < FTA_ROLL_LOOP; ++it) {\n        double u = r.injected[it * 8];\n    }\n}\n";
    let good = "__global__ void k(FtaRng r) {\n    for (long long it = 0; it < FTA_ROLL_LOOP; ++it) {\n        const FtaRng ri = fta_rng_at(r, FTA_ROLL_LOOP, it);\n        double u = ri.injected[0];\n    }\n}\n";
    assert_eq!(rules(&tree("loopbad", &[("sim/kernels/k.cu", bad)]), None), vec!["loop-rng-direct:sim/kernels/k.cu:3"]);
    assert!(rules(&tree("loopgood", &[("sim/kernels/k.cu", good)]), None).is_empty());
}
