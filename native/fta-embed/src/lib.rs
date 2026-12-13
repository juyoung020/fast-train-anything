pub mod cpu;
pub mod gpu;
pub mod model;
pub mod tok;

pub const MAX_LEN: usize = 512;

pub fn l2norm(v: &mut [f32]) {
    let n = v.iter().map(|x| x * x).sum::<f32>().sqrt().max(1e-12);
    v.iter_mut().for_each(|x| *x /= n);
}
pub fn query_prompt(q: &str) -> String {
    format!("task: search result | query: {q}")
}
pub fn doc_prompt(title: &str, text: &str) -> String {
    format!("title: {} | text: {text}", if title.is_empty() { "none" } else { title })
}

pub fn default_model_dir() -> std::path::PathBuf {
    if let Some(p) = std::env::var_os("TFA_EMBED_MODEL") {
        return p.into();
    }
    let home = std::env::var_os("USERPROFILE").or_else(|| std::env::var_os("HOME")).unwrap_or_default();
    std::path::PathBuf::from(home).join("models").join("embeddinggemma-2")
}

pub fn embed_cpu(dir: &std::path::Path, tk: &tok::Tokenizer, texts: &[String]) -> Result<Vec<Vec<f32>>, String> {
    let w = model::Weights::load(dir)?;
    texts
        .iter()
        .map(|t| {
            let ids = tk.encode(t, MAX_LEN);
            let rows = w.st.bf16_rows(model::EMBED, &ids)?;
            Ok(cpu::embed_one(&w, &rows))
        })
        .collect()
}

pub fn cuda_available() -> bool {
    cfg!(fta_cuda) && fta_core::stream::Ctx::gpu_count() > 0
}

pub fn embed_gpu(w: &model::Weights, ids: &[Vec<u32>]) -> Result<(Vec<Vec<f32>>, String), String> {
    #[cfg(fta_cuda)]
    {
        let mut g = gpu::GpuEncoder::new(w)?;
        let name = g.device_name();
        return Ok((g.embed(ids)?, name));
    }
    #[allow(unreachable_code)]
    {
        let _ = (w, ids);
        Err("fta-embed built without CUDA".into())
    }
}
