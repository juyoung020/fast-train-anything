//! Frame interning: every unique native address / Python (code, line) is resolved once and
//! referred to by a `u32` id in the sample ring.

use crate::classify::{frame_category, Category};
use fta_prof_model as model;
use std::collections::HashMap;

#[derive(Debug, Clone)]
pub struct FrameInfo {
    pub module: String,
    pub func: String,
    pub file: Option<String>,
    pub line: Option<u32>,
    pub lang: model::Lang,
    pub cat: Category,
    /// native frames: image on disk and the address relative to it (PE: RVA; ELF: link-time
    /// virtual address) — input for offline file:line symbolization (fta-prof `symbolize.rs`)
    pub module_path: Option<String>,
    pub rva: Option<u64>,
    label: String,
}

impl FrameInfo {
    pub fn new(module: String, func: String, file: Option<String>, line: Option<u32>, lang: model::Lang) -> Self {
        let cat = frame_category(&module, &func, lang);
        let label = match lang {
            model::Lang::Python => {
                let base = file.as_deref().map(|f| f.rsplit(['/', '\\']).next().unwrap_or(f)).unwrap_or("?");
                format!("py:{func} ({base})")
            }
            _ => format!("{module}!{func}"),
        };
        FrameInfo { module, func, file, line, lang, cat, module_path: None, rva: None, label }
    }
    pub fn with_image(mut self, path: String, rva: u64) -> Self { self.module_path = Some(path); self.rva = Some(rva); self }
}

#[derive(Default)]
pub struct FrameTable {
    infos: Vec<FrameInfo>,
    by_addr: HashMap<u64, u32>,
    by_py: HashMap<(u64, u32), u32>,
    pending: Vec<(u32, u64)>,
}

impl FrameTable {
    pub fn new() -> Self { Self::default() }
    #[inline]
    pub fn native_id(&mut self, addr: u64, resolve: impl FnOnce(u64) -> FrameInfo) -> u32 {
        if let Some(&id) = self.by_addr.get(&addr) { return id; }
        let id = self.infos.len() as u32;
        self.infos.push(resolve(addr));
        self.by_addr.insert(addr, id);
        id
    }
    /// Intern a native address now, name it later (`resolve_pending`) — keeps the sampler hot path cheap.
    #[inline]
    pub fn native_id_deferred(&mut self, addr: u64) -> u32 {
        if let Some(&id) = self.by_addr.get(&addr) { return id; }
        let id = self.infos.len() as u32;
        self.infos.push(FrameInfo::new(String::new(), format!("{addr:#x}"), None, None, model::Lang::Native));
        self.by_addr.insert(addr, id);
        self.pending.push((id, addr));
        id
    }
    pub fn resolve_pending(&mut self, mut f: impl FnMut(u64) -> FrameInfo) {
        for (id, addr) in std::mem::take(&mut self.pending) {
            self.infos[id as usize] = f(addr);
        }
    }
    #[inline]
    pub fn py_id(&mut self, code: u64, line: u32, resolve: impl FnOnce() -> FrameInfo) -> u32 {
        if let Some(&id) = self.by_py.get(&(code, line)) { return id; }
        let id = self.infos.len() as u32;
        self.infos.push(resolve());
        self.by_py.insert((code, line), id);
        id
    }
    pub fn info(&self, id: u32) -> &FrameInfo { &self.infos[id as usize] }
    pub fn label(&self, id: u32) -> String { self.infos[id as usize].label.clone() }
    pub fn label_ref(&self, id: u32) -> &str { &self.infos[id as usize].label }
    pub fn len(&self) -> usize { self.infos.len() }
    pub fn is_empty(&self) -> bool { self.infos.is_empty() }
    pub fn to_model(&self, id: u32) -> model::Frame {
        let i = &self.infos[id as usize];
        model::Frame { module: i.module.clone(), func: i.func.clone(), file: i.file.clone(), line: i.line, lang: i.lang }
    }
}
