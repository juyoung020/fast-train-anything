//! Config, safetensors reader and the text-tower weights (bf16 bits as stored).
use std::collections::HashMap;
use std::io::{Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};

#[derive(Clone, Debug)]
pub struct Config {
    pub hidden: usize,
    pub inter: usize,
    pub heads: usize,
    pub layers: usize,
    pub ple_dim: usize,
    pub out_dim: usize,
    pub vocab: usize,
    pub eps: f32,
    pub sliding_window: i32,
    /// per layer: (is_full, head_dim, kv_heads, rope_theta)
    pub layer: Vec<(bool, usize, usize, f32)>,
}

impl Config {
    pub fn from_dir(dir: &Path) -> Result<Config, String> {
        let t = std::fs::read_to_string(dir.join("config.json")).map_err(|e| format!("config.json: {e}"))?;
        let j: serde_json::Value = serde_json::from_str(&t).map_err(|e| e.to_string())?;
        let c = &j["text_config"];
        let u = |k: &str| c[k].as_u64().map(|v| v as usize).ok_or(format!("text_config.{k} missing"));
        let layers = u("num_hidden_layers")?;
        let (hd, kv) = (u("head_dim")?, u("num_key_value_heads")?);
        let types = c["layer_types"].as_array().ok_or("layer_types missing")?;
        let theta = |ty: &str| c["rope_parameters"][ty]["rope_theta"].as_f64().unwrap_or(10000.0) as f32;
        let mut layer = Vec::new();
        for i in 0..layers {
            let full = types[i] == "full_attention";
            let pl = &c["per_layer_config"][format!("{i:02}")];
            let lhd = pl["head_dim"].as_u64().map(|v| v as usize).unwrap_or(hd);
            let lkv = pl["num_key_value_heads"].as_u64().map(|v| v as usize).unwrap_or(kv);
            layer.push((full, lhd, lkv, theta(if full { "full_attention" } else { "sliding_attention" })));
        }
        Ok(Config {
            hidden: u("hidden_size")?,
            inter: u("intermediate_size")?,
            heads: u("num_attention_heads")?,
            layers,
            ple_dim: u("hidden_size_per_layer_input")?,
            out_dim: u("embedding_dim")?,
            vocab: u("vocab_size")?,
            eps: c["rms_norm_eps"].as_f64().unwrap_or(1e-6) as f32,
            sliding_window: c["sliding_window"].as_i64().unwrap_or(512) as i32,
            layer,
        })
    }
}

/// Minimal safetensors reader: header parsed once, tensors read by seeking.
pub struct SafeTensors {
    path: PathBuf,
    base: u64,
    pub meta: HashMap<String, (String, Vec<usize>, u64, u64)>,
}
impl SafeTensors {
    pub fn open(path: &Path) -> Result<SafeTensors, String> {
        let mut f = std::fs::File::open(path).map_err(|e| format!("{}: {e}", path.display()))?;
        let mut n8 = [0u8; 8];
        f.read_exact(&mut n8).map_err(|e| e.to_string())?;
        let n = u64::from_le_bytes(n8);
        let mut h = vec![0u8; n as usize];
        f.read_exact(&mut h).map_err(|e| e.to_string())?;
        let j: serde_json::Value = serde_json::from_slice(&h).map_err(|e| format!("safetensors header: {e}"))?;
        let mut meta = HashMap::new();
        for (k, v) in j.as_object().ok_or("bad header")? {
            if k == "__metadata__" {
                continue;
            }
            let dt = v["dtype"].as_str().unwrap_or("").to_string();
            let shape = v["shape"].as_array().map(|a| a.iter().map(|x| x.as_u64().unwrap_or(0) as usize).collect()).unwrap_or_default();
            let off = v["data_offsets"].as_array().ok_or("no offsets")?;
            meta.insert(k.clone(), (dt, shape, off[0].as_u64().unwrap_or(0), off[1].as_u64().unwrap_or(0)));
        }
        Ok(SafeTensors { path: path.to_path_buf(), base: 8 + n, meta })
    }
    fn file(&self) -> Result<std::fs::File, String> {
        std::fs::File::open(&self.path).map_err(|e| e.to_string())
    }
    /// Whole bf16 tensor as raw u16 bits, with its shape.
    pub fn bf16(&self, name: &str) -> Result<(Vec<u16>, Vec<usize>), String> {
        let (dt, shape, a, b) = self.meta.get(name).ok_or(format!("tensor {name} not in safetensors"))?;
        if dt != "BF16" {
            return Err(format!("{name}: dtype {dt}, expected BF16"));
        }
        let mut f = self.file()?;
        f.seek(SeekFrom::Start(self.base + a)).map_err(|e| e.to_string())?;
        let mut raw = vec![0u8; (b - a) as usize];
        f.read_exact(&mut raw).map_err(|e| e.to_string())?;
        Ok((raw.chunks_exact(2).map(|c| u16::from_le_bytes([c[0], c[1]])).collect(), shape.clone()))
    }
    /// Selected rows of a 2-D bf16 tensor.
    pub fn bf16_rows(&self, name: &str, rows: &[u32]) -> Result<Vec<u16>, String> {
        let (_, shape, a, _) = self.meta.get(name).ok_or(format!("tensor {name} missing"))?;
        let w = shape[1];
        let mut f = self.file()?;
        let mut out = Vec::with_capacity(rows.len() * w);
        let mut raw = vec![0u8; w * 2];
        for &r in rows {
            f.seek(SeekFrom::Start(self.base + a + (r as u64) * (w as u64) * 2)).map_err(|e| e.to_string())?;
            f.read_exact(&mut raw).map_err(|e| e.to_string())?;
            out.extend(raw.chunks_exact(2).map(|c| u16::from_le_bytes([c[0], c[1]])));
        }
        Ok(out)
    }
}

pub fn bf(x: u16) -> f32 {
    f32::from_bits((x as u32) << 16)
}

/// One encoder layer's weights (bf16 bits). Projections fused: qkv = [q; k; v], gu = [gate; up].
pub struct Layer {
    pub full: bool,
    pub hd: usize,
    pub kv: usize,
    pub theta: f32,
    pub wqkv: Vec<u16>,
    pub wo: Vec<u16>,
    pub wgu: Vec<u16>,
    pub wdown: Vec<u16>,
    pub wpg: Vec<u16>,
    pub wpp: Vec<u16>,
    pub n_in: Vec<u16>,
    pub n_post_attn: Vec<u16>,
    pub n_pre_ff: Vec<u16>,
    pub n_post_ff: Vec<u16>,
    pub n_post_ple: Vec<u16>,
    pub n_q: Vec<u16>,
    pub n_k: Vec<u16>,
    pub scalar: f32,
}

/// Text tower without the token table (read separately: whole on GPU, rows on CPU).
pub struct Weights {
    pub cfg: Config,
    pub layers: Vec<Layer>,
    pub ple_w: Vec<u16>,
    pub ple_norm: Vec<u16>,
    pub final_norm: Vec<u16>,
    pub proj: Vec<u16>,
    pub st: SafeTensors,
}

pub const EMBED: &str = "language_model.embed_tokens.weight";

impl Weights {
    pub fn load(dir: &Path) -> Result<Weights, String> {
        let cfg = Config::from_dir(dir)?;
        let st = SafeTensors::open(&dir.join("model.safetensors"))?;
        let p = "language_model.";
        let g = |n: &str| st.bf16(&format!("{p}{n}")).map(|x| x.0);
        let mut layers = Vec::new();
        for (i, &(full, hd, kv, theta)) in cfg.layer.iter().enumerate() {
            let l = |n: &str| g(&format!("layers.{i}.{n}"));
            let mut wqkv = l("self_attn.q_proj.weight")?;
            wqkv.extend(l("self_attn.k_proj.weight")?);
            wqkv.extend(l("self_attn.v_proj.weight")?);
            let mut wgu = l("mlp.gate_proj.weight")?;
            wgu.extend(l("mlp.up_proj.weight")?);
            let scalar = bf(l("layer_scalar")?[0]);
            layers.push(Layer {
                full,
                hd,
                kv,
                theta,
                wqkv,
                wo: l("self_attn.o_proj.weight")?,
                wgu,
                wdown: l("mlp.down_proj.weight")?,
                wpg: l("ple_block.per_layer_input_gate.weight")?,
                wpp: l("ple_block.per_layer_projection.weight")?,
                n_in: l("input_layernorm.weight")?,
                n_post_attn: l("post_attention_layernorm.weight")?,
                n_pre_ff: l("pre_feedforward_layernorm.weight")?,
                n_post_ff: l("post_feedforward_layernorm.weight")?,
                n_post_ple: l("ple_block.post_per_layer_input_norm.weight")?,
                n_q: l("self_attn.q_norm.weight")?,
                n_k: l("self_attn.k_norm.weight")?,
                scalar,
            });
        }
        Ok(Weights {
            ple_w: g("ple.per_layer_model_projection.weight")?,
            ple_norm: g("ple.per_layer_projection_norm.weight")?,
            final_norm: g("norm.weight")?,
            proj: g("embedding_projection.weight")?,
            layers,
            cfg,
            st,
        })
    }
}
