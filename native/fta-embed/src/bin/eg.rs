//! Check tool: `eg tok <texts.json>` -> token ids; `eg embed cpu|gpu <texts.json>` -> embeddings.
//! texts.json = JSON array of already-prompted strings. Output JSON on stdout. GPU callers must
//! hold the repo .gpu-lock.
fn main() {
    let a: Vec<String> = std::env::args().collect();
    let dir = fta_embed::default_model_dir();
    let texts: Vec<String> = serde_json::from_str(&std::fs::read_to_string(a.last().unwrap()).unwrap()).unwrap();
    let t0 = std::time::Instant::now();
    let tk = fta_embed::tok::Tokenizer::from_file(&dir.join("tokenizer.json")).unwrap();
    eprintln!("tokenizer {:.2}s", t0.elapsed().as_secs_f32());
    match a[1].as_str() {
        "tok" => {
            let ids: Vec<Vec<u32>> = texts.iter().map(|t| tk.encode(t, usize::MAX / 2)).collect();
            println!("{}", serde_json::to_string(&ids).unwrap());
        }
        "embed" => {
            let t1 = std::time::Instant::now();
            let e = if a[2] == "cpu" {
                fta_embed::embed_cpu(&dir, &tk, &texts).unwrap()
            } else {
                #[cfg(fta_cuda)]
                {
                    let w = fta_embed::model::Weights::load(&dir).unwrap();
                    let mut g = fta_embed::gpu::GpuEncoder::new(&w).unwrap();
                    let ids: Vec<Vec<u32>> = texts.iter().map(|t| tk.encode(t, fta_embed::MAX_LEN)).collect();
                    let t2 = std::time::Instant::now();
                    let e = g.embed(&ids).unwrap();
                    eprintln!("gpu forward {:.3}s for {} texts", t2.elapsed().as_secs_f32(), ids.len());
                    e
                }
                #[cfg(not(fta_cuda))]
                panic!("no CUDA build")
            };
            eprintln!("embed {:.2}s", t1.elapsed().as_secs_f32());
            println!("{}", serde_json::to_string(&e).unwrap());
        }
        _ => panic!("usage"),
    }
}
