//! fta-app — the native training binary (generated project; template native/templates/rl_sim).
//! Fixed part: workers never edit it. The step structure comes from `fta_gen::ORDER` (contract),
//! the slot launches from `slots_gen::LAUNCH`, the loop/graph/verify machinery from fta-core's
//! runner template (A4).
mod slots_gen;

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let flags = match fta_gen::flags_from_env() {
        Ok(f) => f,
        Err(e) => {
            eprintln!("error: {e}");
            std::process::exit(2);
        }
    };
    let _ = (flags, slots_gen::LAUNCH, fta_gen::ORDER);
    eprintln!("fta-app: fta-core runner (A4) not wired into this template yet; args {args:?}");
    std::process::exit(2);
}
