use crate::arena::Arena;
use crate::io::{self, Json, Tensor, Tensors};
use crate::replay;
use crate::runner::{sentinel_image, BufDesc, Opts, RngArg, Runner, Slots, Step};
use crate::stream::{Ctx, Stream};
use crate::types::*;
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

#[derive(Clone, Debug, Default)]
pub struct Case {
    pub name: String,
    pub layer: String,
    pub module: String,
    pub run: Vec<String>,
    pub inputs: BTreeMap<String, String>,
    pub outputs: Vec<String>,
    pub iters: u64,
    pub seed: u64,
        pub index: Option<i64>,
    pub rng_calls: Vec<(String, u64)>,
}

pub struct Staged {
    pub cases: Vec<Case>,
    pub replay: Vec<String>,
    pub rng_dir: String,
}

pub fn parse_cases(j: &Json) -> Res<Staged> {
    let mut cases = vec![];
    for c in j.get("cases").map(|c| c.as_arr()).unwrap_or(&[]) {
        let s = |k: &str| c.get(k).and_then(|v| v.as_str()).unwrap_or("").to_string();
        let n = |k: &str| c.get(k).and_then(|v| v.as_f64()).unwrap_or(0.0) as u64;
        let inputs = match c.get("inputs") {
            Some(Json::Obj(m)) => m.iter().map(|(k, v)| (k.clone(), v.as_str().unwrap_or("").to_string())).collect(),
            _ => BTreeMap::new(),
        };
        let rng_calls = match c.get("rng_calls") {
            Some(Json::Obj(m)) => m.iter().map(|(k, v)| (k.clone(), v.as_f64().unwrap_or(0.0) as u64)).collect(),
            _ => vec![],
        };
        cases.push(Case {
            name: s("name"),
            layer: s("layer"),
            module: s("module"),
            run: c.get("run").map(|r| r.str_list()).unwrap_or_default(),
            inputs,
            outputs: c.get("outputs").map(|r| r.str_list()).unwrap_or_default(),
            iters: n("iters").max(1),
            seed: n("seed"),
            index: c.get("index").and_then(|v| v.as_f64()).map(|v| v as i64),
            rng_calls,
        });
    }
    Ok(Staged { cases, replay: j.get("replay").map(|r| r.str_list()).unwrap_or_default(), rng_dir: j.get("rng_dir").and_then(|v| v.as_str()).unwrap_or("rng").to_string() })
}

pub struct VerifyHarness<'r, 'a, S: Slots> {
    pub r: &'r mut Runner<'a, S>,
    pub in_dir: PathBuf,
    pub replay: Vec<String>,
    pub rng_dir: String,
    files: BTreeMap<PathBuf, Tensors>,
}

impl<'r, 'a, S: Slots> VerifyHarness<'r, 'a, S> {
    pub fn new(r: &'r mut Runner<'a, S>, in_dir: &Path, replay: Vec<String>, rng_dir: &str) -> Self {
        VerifyHarness { r, in_dir: in_dir.to_path_buf(), replay, rng_dir: rng_dir.into(), files: BTreeMap::new() }
    }
    fn file(&mut self, rel: &Path) -> Res<&Tensors> {
        let p = self.in_dir.join(rel);
        if !self.files.contains_key(&p) {
            let t = io::st_read(&p)?;
            self.files.insert(p.clone(), t);
        }
        Ok(&self.files[&p])
    }
    fn tensor(&mut self, spec: &str) -> Res<Tensor> {
        let (f, t) = spec.split_once('#').ok_or(Error(format!("input {spec}: expected <file>#<tensor>")))?;
        self.file(Path::new(f))?.get(t).cloned().ok_or(Error(format!("input {spec}: tensor {t} missing")))
    }
    fn bufs(&self) -> &[BufDesc] {
        self.r.slots.buffers()
    }
    fn ctx(&self) -> &Ctx {
        &self.r.ctx
    }
    fn s(&self) -> &Stream {
        self.r.s()
    }

        pub fn input_image(&mut self, case: &Case) -> Res<Vec<u8>> {
        let mut img = sentinel_image(self.bufs(), self.r.slots.arena_bytes());
        for (k, spec) in case.inputs.clone() {
            let t = self.tensor(&spec)?;
            replay::put(&mut img, self.r.slots.buffers(), &k, &t)?;
        }
        Ok(img)
    }
    pub fn upload_image(&self, img: &[u8]) -> Res<()> {
        let d = self.r.arena.get(self.r.main).slice(0, img.len());
        self.ctx().upload(self.s(), d, img)?;
        self.ctx().memset(self.s(), self.r.ctl_dev(), 0)
    }
    pub fn download_image(&self) -> Res<Vec<u8>> {
        let n = self.r.slots.arena_bytes();
        self.ctx().download(self.s(), self.r.arena.get(self.r.main).slice(0, n))
    }

        fn injected(&mut self, seed: u64, kernel: usize, calls: &[(String, u64)], scratch: &mut Vec<Arena>) -> Res<Vec<RngArg>> {
        let sites = self.r.slots.kernels()[kernel].rng;
        let kd = &self.r.slots.kernels()[kernel];
        let once = kd.rng_once;
        let kernel_loop = kd.loop_n.max(1) as u64;
        let mut out = vec![];
        for site in sites {
            let loop_n = if once.contains(site) { 1 } else { kernel_loop };
            let mut a = RngArg { seed, call: 0, injected: std::ptr::null(), injected_n: 0, site: crate::philox::site_id(site), _pad: 0 };
            if let Some((_, c)) = calls.iter().find(|(s, _)| s == site) {
                a.call = *c;
                let rel = Path::new(&self.rng_dir).join(format!("seed{seed}.safetensors"));
                let f = self.file(&rel).ok();
                let draws = |i: u64| f.as_ref().and_then(|f| f.get(&format!("{site}@{}", c + i))).map(|t| t.f64s());
                let v = if loop_n > 1 && f.is_some() {
                    let mut table = vec![];
                    let mut data = vec![];
                    for i in 0..loop_n {
                        let d = draws(i);
                        table.push(data.len() as f64);
                        table.push(d.as_ref().map_or(-1.0, |d| d.len() as f64));
                        data.extend(d.unwrap_or_default());
                    }
                    table.extend(data);
                    Some(table)
                } else {
                    draws(0)
                };
                if let Some(v) = v {
                    let mut ar = Arena::new(self.ctx());
                    ar.set_redzones(false);
                    let b = ar.alloc::<f64>("rng", v.len().max(1))?;
                    ar.freeze(self.ctx(), self.s())?;
                    let d = ar.get(b);
                    self.ctx().upload(self.s(), d.slice(0, v.len()), &v)?;
                    a.injected = d.ptr as *const f64;
                    a.injected_n = v.len() as u64;
                    scratch.push(ar);
                }
            }
            out.push(a);
        }
        Ok(out)
    }

        pub fn run_l1(&mut self, case: &Case) -> Res<Tensors> {
        let base = case.name.split('~').next().unwrap_or(&case.name).to_string();
        let mut img = self.input_image(case)?;
        let replayed = self.replay.iter().any(|m| m == &case.module);
        if replayed {
            let rel = Path::new("replay").join(format!("{}.safetensors", case.name));
            replay::apply_l1(&mut img, self.r.slots.buffers(), &self.in_dir.join(rel))?;
            self.upload_image(&img)?;
        } else {
            self.upload_image(&img)?;
            let meta = self.r.slots.l1_meta(&base);
            let idx = case.index.unwrap_or(meta.index);
            let calls = if case.rng_calls.is_empty() { meta.rng_calls } else { case.rng_calls.clone() };
            let mut scratch = vec![];
            for kn in &case.run {
                let k = self.r.slots.kernel_index(kn).ok_or(Error(format!("case {}: unknown kernel {kn}", case.name)))?;
                let rng = self.injected(case.seed, k, &calls, &mut scratch)?;
                self.r.launch(k, idx, &rng, self.r.s())?;
            }
            self.s().sync()?;
        }
        let out = self.download_image()?;
        let mut ts = Tensors::new();
        for k in &case.outputs {
            ts.insert(k.clone(), replay::get(&out, self.r.slots.buffers(), k)?);
        }
        Ok(ts)
    }

            pub fn batch_independence(&mut self, case: &Case, e: usize) -> Res<Vec<String>> {
        let a = self.run_l1(case)?;
        let mut img = self.input_image(case)?;
        for (k, _) in case.inputs.clone() {
            let (b, row) = replay::parse_key(self.r.slots.buffers(), &k)?;
            let Some(ax) = b.env_axis.filter(|_| row.is_none()) else { continue };
            let (_, n, shape) = replay::key_span(b, row);
            let inner: usize = shape[ax + 1..].iter().product();
            let w = b.dtype.size();
            for i in 0..n {
                if (i / inner) % shape[ax] == e {
                    let p = b.offset + b.phys(i) * w;
                    img[p] ^= 0x01;
                }
            }
        }
        self.upload_image(&img)?;
        let mut scratch = vec![];
        let meta = self.r.slots.l1_meta(&case.name);
        for kn in &case.run {
            let k = self.r.slots.kernel_index(kn).ok_or(Error(format!("unknown kernel {kn}")))?;
            let rng = self.injected(case.seed, k, &meta.rng_calls, &mut scratch)?;
            self.r.launch(k, meta.index, &rng, self.r.s())?;
        }
        self.s().sync()?;
        let out = self.download_image()?;
        let mut bad = vec![];
        for k in &case.outputs {
            let (b, row) = replay::parse_key(self.r.slots.buffers(), k)?;
            let Some(ax) = b.env_axis.filter(|_| row.is_none()) else { continue };
            let t = replay::get(&out, self.r.slots.buffers(), k)?;
            let t0 = &a[k];
            let inner: usize = t.shape[ax + 1..].iter().product();
            let w = b.dtype.size();
            if (0..t.numel()).any(|i| (i / inner) % t.shape[ax] != e && t.data[i * w..(i + 1) * w] != t0.data[i * w..(i + 1) * w]) {
                bad.push(k.clone());
            }
        }
        Ok(bad)
    }

        pub fn run_l2(&mut self, case: &Case) -> Res<Tensors> {
        let img = sentinel_image(self.bufs(), self.r.slots.arena_bytes());
        self.upload_image(&img)?;
        self.r.init_buffers(case.seed)?;
        let mut site_calls: BTreeMap<String, u64> = BTreeMap::new();
        for &k in self.r.slots.setup() {
            let kd = self.r.slots.kernels()[k].clone();
            let mut sc = vec![];
            let cl: Vec<(String, u64)> = kd.rng.iter().map(|s| (s.to_string(), *site_calls.get(*s).unwrap_or(&0))).collect();
            let rng = self.injected(case.seed, k, &cl, &mut sc)?;
            self.r.launch(k, 0, &rng, self.r.s())?;
            self.s().sync()?;
            for s in kd.rng {
                *site_calls.entry(s.to_string()).or_default() += if kd.rng_once.contains(s) { 1 } else { kd.loop_n.max(1) as u64 };
            }
        }
        let mut img = self.download_image()?;
        for (k, spec) in case.inputs.clone() {
            let t = self.tensor(&spec)?;
            replay::put(&mut img, self.r.slots.buffers(), &k, &t)?;
        }
        self.upload_image(&img)?;
        let mut rtruth: Option<Tensors> = None;
        if !self.replay.is_empty() {
            for d in ["truth", "heldout"] {
                let rel = Path::new("replay").join(d).join(format!("seed{}.safetensors", case.seed));
                if self.in_dir.join(&rel).exists() {
                    rtruth = Some(self.file(&rel)?.clone());
                    break;
                }
            }
        }
        let want: std::collections::BTreeSet<&str> = case.outputs.iter().map(|s| s.as_str()).collect();
        let mut rec = Tensors::new();
        let mut calls: BTreeMap<String, u64> = BTreeMap::new();
        let order = self.r.slots.order().to_vec();
        for _ in 0..case.iters {
            self.walk_l2(case, &order, 0, &want, &mut rec, &mut calls, &mut site_calls, rtruth.as_ref())?;
            crate::runner::step_advance(&self.r.ctx, self.r.s(), self.r.ctl_dev())?;
        }
        self.s().sync()?;
        Ok(rec)
    }

    #[allow(clippy::too_many_arguments)]
    fn walk_l2(&mut self, case: &Case, steps: &[Step], idx: i64, want: &std::collections::BTreeSet<&str>, rec: &mut Tensors, calls: &mut BTreeMap<String, u64>, site_calls: &mut BTreeMap<String, u64>, rtruth: Option<&Tensors>) -> Res<()> {
        let mut cur = idx;
        for st in steps {
            match st {
                Step::Repeat { count, body, .. } => {
                    for i in 0..*count {
                        self.walk_l2(case, body, i as i64, want, rec, calls, site_calls, rtruth)?;
                    }
                    cur = *count as i64;
                }
                Step::Kernel(k) => {
                    let (k, idx) = (*k, cur);
                    let kd = self.r.slots.kernels()[k].clone();
                    let outs: Vec<(String, String)> = self.r.slots.l2_outputs(k).into_iter().map(|(n, key)| (n, key.replace("[idx]", &format!("[{idx}]")))).collect();
                    let recorded = |t: &Tensors| outs.iter().all(|(name, key)| {
                        let c = *calls.get(name).unwrap_or(&0);
                        let last = match (key.strip_suffix("[*]"), t.get(&format!("{name}@0"))) {
                            (Some(b), Some(first)) => replay::parse_key(self.r.slots.buffers(), b).map(|(bd, _)| {
                                let n = (bd.numel() / first.numel().max(1)) as u64;
                                c * n + n.max(1) - 1
                            }).unwrap_or(c),
                            _ => c,
                        };
                        t.contains_key(&format!("{name}@{last}"))
                    });
                    let replayed = !outs.is_empty() && self.replay.iter().any(|m| m == kd.module) && rtruth.is_none_or(recorded);
                    if replayed {
                        let t = rtruth.ok_or(Error(format!("replay {}: no verify_in/replay/truth|heldout/seed{}.safetensors", kd.module, case.seed)))?;
                        let mut img = self.download_image()?;
                        for (name, key) in &outs {
                            let c = *calls.get(name).unwrap_or(&0);
                            let rec = |i: u64| t.get(&format!("{name}@{i}")).ok_or(Error(format!("replay: no recorded {name}@{i}")));
                            match key.strip_suffix("[*]") {
                                Some(b) => {
                                    let (bd, _) = replay::parse_key(self.r.slots.buffers(), b)?;
                                    let first = rec(0)?;
                                    let n = (bd.numel() / first.numel().max(1)) as u64;
                                    let mut data = vec![];
                                    for j in 0..n {
                                        data.extend_from_slice(&rec(c * n + j)?.data);
                                    }
                                    let all = crate::io::Tensor { dtype: first.dtype, shape: vec![bd.numel()], data };
                                    replay::put(&mut img, self.r.slots.buffers(), b, &all)?;
                                }
                                None => replay::put(&mut img, self.r.slots.buffers(), key, rec(c)?)?,
                            }
                        }
                        let d = self.r.arena.get(self.r.main).slice(0, img.len());
                        self.ctx().upload(self.s(), d, &img)?;
                    } else {
                        let mut sc = vec![];
                        let cl: Vec<(String, u64)> = kd.rng.iter().map(|s| (s.to_string(), *site_calls.get(*s).unwrap_or(&0))).collect();
                        let rng = self.injected(case.seed, k, &cl, &mut sc)?;
                        self.r.launch(k, idx, &rng, self.r.s())?;
                        self.s().sync()?;
                        for s in kd.rng {
                            *site_calls.entry(s.to_string()).or_default() += if kd.rng_once.contains(s) { 1 } else { kd.loop_n.max(1) as u64 };
                        }
                    }
                    if !outs.is_empty() {
                        let img = self.download_image()?;
                        for (name, key) in &outs {
                            let c = calls.entry(name.clone()).or_default();
                            if let Some(b) = key.strip_suffix("[*]") {
                                let pre = format!("{name}@");
                                if want.iter().any(|w| w.starts_with(pre.as_str())) {
                                    rec.insert(format!("{name}/all@{c}"), replay::get(&img, self.r.slots.buffers(), b)?);
                                }
                            } else {
                                let tn = format!("{name}@{c}");
                                if want.contains(tn.as_str()) {
                                    rec.insert(tn, replay::get(&img, self.r.slots.buffers(), key)?);
                                }
                            }
                            *c += 1;
                        }
                    }
                }
            }
        }
        Ok(())
    }
}

fn done_json(cases_run: &[String], flags_off: &[String], replay: &[String], deterministic: bool, device: &str, errors: &BTreeMap<String, String>) -> String {
    let sl = |v: &[String]| Json::Arr(v.iter().map(|s| Json::Str(s.clone())).collect());
    Json::Obj(BTreeMap::from([
        ("cases_run".to_string(), sl(cases_run)),
        ("flags_off".to_string(), sl(flags_off)),
        ("replay".to_string(), sl(replay)),
        ("deterministic".to_string(), Json::Bool(deterministic)),
        ("device".to_string(), Json::Str(device.into())),
        ("errors".to_string(), Json::Obj(errors.iter().map(|(k, v)| (k.clone(), Json::Str(v.clone()))).collect())),
    ]))
    .dump()
}

pub fn run_verify<S: Slots>(ctx: Ctx, slots: &S, o: &Opts) -> Res<String> {
    let in_dir = PathBuf::from(std::env::var("FTA_VERIFY_IN").unwrap_or_else(|_| "verify_in".into()));
    let out_dir = PathBuf::from(std::env::var("FTA_VERIFY_OUT").unwrap_or_else(|_| "verify_out".into()));
    run_verify_dirs(ctx, slots, o, &in_dir, &out_dir)
}

pub fn run_verify_dirs<S: Slots>(ctx: Ctx, slots: &S, o: &Opts, in_dir: &Path, out_dir: &Path) -> Res<String> {
    io::restrict_reads(Some(in_dir));
    let r = (|| -> Res<String> {
        let staged = parse_cases(&Json::parse(&String::from_utf8_lossy(&io::read_file(&in_dir.join("cases.json"))?))?)?;
        let mut replay = o.replay.clone();
        for m in &staged.replay {
            if !replay.contains(m) {
                replay.push(m.clone());
            }
        }
        let device = ctx.describe();
        let mut r = Runner::new(ctx, slots, o.flags, 0)?;
        let flags_off: Vec<String> = std::env::var("FTA_OFF").unwrap_or_default().split(',').map(|s| s.trim().to_string()).filter(|s| !s.is_empty()).collect();
        std::fs::create_dir_all(out_dir)?;
        let _ = std::fs::remove_file(out_dir.join("DONE"));
        let mut errors = BTreeMap::new();
        let mut run = vec![];
        let mut det = true;
        let mut h = VerifyHarness::new(&mut r, in_dir, replay.clone(), &staged.rng_dir);
        for c in &staged.cases {
            h.r.seed = c.seed;
            let res: Res<Tensors> = match c.layer.as_str() {
                "L1" => h.run_l1(c).and_then(|a| {
                    let b = h.run_l1(c)?;
                    if a != b {
                        det = false;
                    }
                    Ok(a)
                }),
                "L2" => h.run_l2(c),
                "L3" => match slots.l3(h.r, c.iters) {
                    Some(x) => x,
                    None => Err(Error("the generated Slots provide no L3 invariants (Slots::l3)".into())),
                },
                l => Err(Error(format!("unknown layer {l}"))),
            };
            let rz = h.r.arena.check_redzones(&h.r.ctx, h.r.s()).unwrap_or_default();
            let res = res.and_then(|t| if rz.is_empty() { Ok(t) } else { Err(Error(format!("red zone overwritten after {}", rz.join(", ")))) });
            match res {
                Ok(t) => io::st_write(&out_dir.join(format!("{}.safetensors", c.name)), &t)?,
                Err(e) => {
                    errors.insert(c.name.clone(), e.0);
                }
            }
            run.push(c.name.clone());
        }
        io::write_atomic(&out_dir.join("DONE"), done_json(&run, &flags_off, &replay, det, &device, &errors).as_bytes())?;
        Ok(format!("fta-verify: {} cases, {} errors -> {}", run.len(), errors.len(), out_dir.display()))
    })();
    io::restrict_reads(None);
    r
}
