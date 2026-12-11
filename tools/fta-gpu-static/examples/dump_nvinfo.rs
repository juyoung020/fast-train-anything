//! Debug helper: list .nv.info* attribute records of a cubin.
fn main() {
    let p = std::env::args().nth(1).expect("cubin");
    let b = std::fs::read(p).unwrap();
    let e = fta_gpu_static::elf::Elf::parse(&b).unwrap();
    for s in e.sections.iter().filter(|s| s.name.starts_with(".nv.info")) {
        println!("{}", s.name);
        for a in fta_gpu_static::nvinfo::parse(e.bytes(s)).unwrap() {
            let head: Vec<String> = a.data.iter().take(16).map(|x| format!("{x:02x}")).collect();
            println!("  fmt={} id={:#04x} val={:#x} len={} {}", a.fmt, a.id, a.val, a.data.len(), head.join(""));
        }
    }
}
