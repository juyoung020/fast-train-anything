//! Itanium C++ ABI demangler (own implementation, no external crates), output formatted like
//! NVIDIA `cu++filt` (EDG style): `const float *`, template parameters as `T1`/`T2`, literals as
//! `(int)2`, lambdas as `[lambda(float) (instance 1)]`, anonymous namespaces as `<unnamed>`.
//!
//! Covers what CUDA kernel names use: nested/local names, templates, function params, builtin
//! types, pointers/refs/cv, substitutions, template params, packs, lambdas, ctor/dtor/operators,
//! function/array types. Anything unsupported returns `None` ([`demangle`] then returns the input).

/// Demangle `s`; returns the input unchanged if it is not a (supported) Itanium name.
pub fn demangle(s: &str) -> String { try_demangle(s).unwrap_or_else(|| s.to_string()) }

/// Demangle `s`, `None` on anything not understood.
pub fn try_demangle(s: &str) -> Option<String> {
    let b = s.as_bytes();
    if !s.starts_with("_Z") { return None; }
    let mut p = P { s: b, i: 2, subs: Vec::new(), depth: 0 };
    let out = p.encoding()?;
    if p.i != b.len() { return None; }
    Some(out)
}

#[derive(Clone, Debug)]
enum T {
    Raw(String),
    Ptr(Box<T>),
    Ref(Box<T>),
    RRef(Box<T>),
    Cv(u8, Box<T>),
    Func { ret: Box<T>, params: Vec<T>, cv: u8 },
    Array(String, Box<T>),
    Pack(Vec<T>),
}

const CONST: u8 = 1;
const VOLATILE: u8 = 2;
const RESTRICT: u8 = 4;

fn cv_str(cv: u8) -> String {
    let mut v = vec![];
    if cv & CONST != 0 { v.push("const"); }
    if cv & VOLATILE != 0 { v.push("volatile"); }
    if cv & RESTRICT != 0 { v.push("__restrict__"); }
    v.join(" ")
}

fn join(base: &str, decl: &str) -> String { if decl.is_empty() { base.to_string() } else { format!("{base} {decl}") } }
fn pre(p: &str, inner: &str) -> String { if inner.is_empty() { p.to_string() } else { format!("{p} {inner}") } }

/// C declarator printing: `combine(t, inner)` renders type `t` around declarator `inner`.
fn combine(t: &T, inner: &str) -> String {
    match t {
        T::Raw(s) => join(s, inner),
        T::Pack(v) => v.iter().map(|x| combine(x, inner)).collect::<Vec<_>>().join(", "),
        T::Ptr(x) => combine(x, &format!("*{inner}")),
        T::Ref(x) => combine(x, &format!("&{inner}")),
        T::RRef(x) => combine(x, &format!("&&{inner}")),
        T::Cv(cv, x) => match &**x {
            T::Ptr(p) => combine(p, &pre(&format!("*{}", cv_str(*cv)), inner)),
            T::Func { ret, params, cv: c2 } => combine(&T::Func { ret: ret.clone(), params: params.clone(), cv: c2 | cv }, inner),
            other => format!("{} {}", cv_str(*cv), combine(other, inner)),
        },
        T::Func { ret, params, cv } => {
            let d = if inner.is_empty() { String::new() } else { format!("({inner})") };
            let mut s = format!("{d}({})", params_str(params));
            if *cv != 0 { s.push(' '); s.push_str(&cv_str(*cv)); }
            combine(ret, &s)
        }
        T::Array(dim, e) => {
            let d = if inner.is_empty() { String::new() } else { format!("({inner})") };
            combine(e, &format!("{d}[{dim}]"))
        }
    }
}

fn show(t: &T) -> String { combine(t, "") }
fn params_str(p: &[T]) -> String { p.iter().map(show).collect::<Vec<_>>().join(", ") }

fn builtin(c: u8) -> Option<&'static str> {
    Some(match c {
        b'v' => "void", b'w' => "wchar_t", b'b' => "bool", b'c' => "char", b'a' => "signed char", b'h' => "unsigned char",
        b's' => "short", b't' => "unsigned short", b'i' => "int", b'j' => "unsigned int", b'l' => "long", b'm' => "unsigned long",
        b'x' => "long long", b'y' => "unsigned long long", b'n' => "__int128", b'o' => "unsigned __int128", b'f' => "float",
        b'd' => "double", b'e' => "long double", b'g' => "__float128", b'z' => "...",
        _ => return None,
    })
}

fn operator(a: u8, b: u8) -> Option<&'static str> {
    Some(match (a, b) {
        (b'n', b'w') => "operator new", (b'n', b'a') => "operator new[]", (b'd', b'l') => "operator delete", (b'd', b'a') => "operator delete[]",
        (b'p', b's') => "operator +", (b'n', b'g') => "operator -", (b'a', b'd') => "operator &", (b'd', b'e') => "operator *",
        (b'c', b'o') => "operator ~", (b'p', b'l') => "operator +", (b'm', b'i') => "operator -", (b'm', b'l') => "operator *",
        (b'd', b'v') => "operator /", (b'r', b'm') => "operator %", (b'a', b'n') => "operator &", (b'o', b'r') => "operator |",
        (b'e', b'o') => "operator ^", (b'a', b'S') => "operator =", (b'p', b'L') => "operator +=", (b'm', b'I') => "operator -=",
        (b'm', b'L') => "operator *=", (b'd', b'V') => "operator /=", (b'r', b'M') => "operator %=", (b'a', b'N') => "operator &=",
        (b'o', b'R') => "operator |=", (b'e', b'O') => "operator ^=", (b'l', b's') => "operator <<", (b'r', b's') => "operator >>",
        (b'l', b'S') => "operator <<=", (b'r', b'S') => "operator >>=", (b'e', b'q') => "operator ==", (b'n', b'e') => "operator !=",
        (b'l', b't') => "operator <", (b'g', b't') => "operator >", (b'l', b'e') => "operator <=", (b'g', b'e') => "operator >=",
        (b's', b's') => "operator <=>", (b'n', b't') => "operator !", (b'a', b'a') => "operator &&", (b'o', b'o') => "operator ||",
        (b'p', b'p') => "operator ++", (b'm', b'm') => "operator --", (b'c', b'm') => "operator ,", (b'p', b'm') => "operator ->*",
        (b'p', b't') => "operator ->", (b'c', b'l') => "operator ()", (b'i', b'x') => "operator []",
        _ => return None,
    })
}

struct Name { s: String, template: bool, cv: u8, ctor: bool }

struct P<'a> { s: &'a [u8], i: usize, subs: Vec<T>, depth: u32 }

impl<'a> P<'a> {
    fn peek(&self) -> Option<u8> { self.s.get(self.i).copied() }
    fn peek2(&self) -> Option<u8> { self.s.get(self.i + 1).copied() }
    fn eat(&mut self, c: u8) -> bool { if self.peek() == Some(c) { self.i += 1; true } else { false } }
    fn next(&mut self) -> Option<u8> { let c = self.peek()?; self.i += 1; Some(c) }

    fn number(&mut self) -> Option<u64> {
        let st = self.i;
        while matches!(self.peek(), Some(b'0'..=b'9')) { self.i += 1; }
        if st == self.i { return None; }
        std::str::from_utf8(&self.s[st..self.i]).ok()?.parse().ok()
    }

    /// `_` → 0, `<n>_` → n+1 (seq-id base 36 for substitutions, decimal for others).
    fn seq_id(&mut self, base36: bool) -> Option<usize> {
        if self.eat(b'_') { return Some(0); }
        let mut v: usize = 0;
        loop {
            let c = self.next()?;
            match c {
                b'_' => return Some(v + 1),
                b'0'..=b'9' => v = v.checked_mul(if base36 { 36 } else { 10 })? + (c - b'0') as usize,
                b'A'..=b'Z' if base36 => v = v.checked_mul(36)? + (c - b'A' + 10) as usize,
                _ => return None,
            }
        }
    }

    fn encoding(&mut self) -> Option<String> {
        self.depth += 1;
        if self.depth > 64 { return None; }
        let n = self.name()?;
        let r = if matches!(self.peek(), None | Some(b'E') | Some(b'.')) {
            n.s // data name
        } else {
            let ret = if n.template && !n.ctor { Some(self.ty()?) } else { None };
            let params = self.params_until_end()?;
            let mut s = String::new();
            if let Some(r) = ret { s.push_str(&show(&r)); s.push(' '); }
            s.push_str(&n.s);
            s.push('(');
            s.push_str(&params_str(&params));
            s.push(')');
            if n.cv != 0 { s.push(' '); s.push_str(&cv_str(n.cv)); }
            s
        };
        self.depth -= 1;
        Some(r)
    }

    /// Parameter types until end of input / 'E' / '.'; a lone `v` means no parameters.
    fn params_until_end(&mut self) -> Option<Vec<T>> {
        let mut v = vec![];
        while !matches!(self.peek(), None | Some(b'E') | Some(b'.')) { v.push(self.ty()?); }
        if v.len() == 1 && matches!(&v[0], T::Raw(s) if s == "void") { v.clear(); }
        Some(v)
    }

    fn name(&mut self) -> Option<Name> {
        match self.peek()? {
            b'N' => self.nested(),
            b'Z' => self.local(),
            b'S' if self.peek2() != Some(b't') => {
                let t = self.substitution()?;
                if self.peek() == Some(b'I') {
                    let args = self.template_args()?;
                    return Some(Name { s: format!("{}<{}>", show(&t), args), template: true, cv: 0, ctor: false });
                }
                Some(Name { s: show(&t), template: false, cv: 0, ctor: false })
            }
            _ => {
                let std = if self.peek() == Some(b'S') { self.i += 2; true } else { false };
                let (u, _) = self.unqualified(None)?;
                let u = if std { format!("std::{u}") } else { u };
                if self.peek() == Some(b'I') {
                    self.subs.push(T::Raw(u.clone()));
                    let args = self.template_args()?;
                    return Some(Name { s: format!("{u}<{args}>"), template: true, cv: 0, ctor: false });
                }
                Some(Name { s: u, template: false, cv: 0, ctor: false })
            }
        }
    }

    fn local(&mut self) -> Option<Name> {
        self.i += 1; // Z
        let enc = self.encoding()?;
        if !self.eat(b'E') { return None; }
        if self.eat(b's') {
            self.discriminator();
            return Some(Name { s: format!("{enc}::string literal"), template: false, cv: 0, ctor: false });
        }
        let n = self.name()?;
        self.discriminator();
        Some(Name { s: format!("{enc}::{}", n.s), template: n.template, cv: n.cv, ctor: n.ctor })
    }

    fn discriminator(&mut self) {
        if self.peek() == Some(b'_') {
            let save = self.i;
            self.i += 1;
            if self.eat(b'_') { if self.number().is_none() || !self.eat(b'_') { self.i = save; } }
            else if !matches!(self.peek(), Some(b'0'..=b'9')) { self.i = save; } else { self.i += 1; }
        }
    }

    fn nested(&mut self) -> Option<Name> {
        self.i += 1; // N
        let mut cv = 0;
        loop {
            match self.peek()? { b'r' => cv |= RESTRICT, b'V' => cv |= VOLATILE, b'K' => cv |= CONST, _ => break }
            self.i += 1;
        }
        let _ = self.eat(b'R') || self.eat(b'O');
        let mut cur: Option<String> = None;
        let mut last_simple: Option<String> = None;
        let mut template = false;
        let mut ctor = false;
        loop {
            let c = self.peek()?;
            if c == b'E' { self.i += 1; break; }
            match c {
                b'S' if self.peek2() == Some(b't') => { self.i += 2; cur = Some("std".into()); continue; }
                // a substitution is already in the table: not re-added
                b'S' => { let t = self.substitution()?; cur = Some(show(&t)); template = false; continue; }
                b'T' => { let t = self.template_param()?; cur = Some(show(&t)); template = false; }
                b'I' => {
                    let base = cur.take()?;
                    let args = self.template_args()?;
                    cur = Some(format!("{base}<{args}>"));
                    template = true;
                }
                b'M' => { self.i += 1; continue; } // data-member-prefix marker
                _ => {
                    let (u, is_ctor) = self.unqualified(last_simple.as_deref())?;
                    if !is_ctor { last_simple = Some(u.clone()); }
                    ctor = is_ctor;
                    cur = Some(match cur { Some(p) => format!("{p}::{u}"), None => u });
                    template = false;
                }
            }
            if self.peek() != Some(b'E') { self.subs.push(T::Raw(cur.clone()?)); }
        }
        Some(Name { s: cur?, template, cv, ctor })
    }

    /// Returns (name, is_ctor_or_dtor).
    fn unqualified(&mut self, enclosing: Option<&str>) -> Option<(String, bool)> {
        let c = self.peek()?;
        let r = match c {
            b'0'..=b'9' => (self.source_name()?, false),
            b'L' => { self.i += 1; return self.unqualified(enclosing); }
            b'C' => {
                self.i += 1;
                let _ = self.eat(b'I');
                if !matches!(self.next()?, b'1'..=b'5') { return None; }
                (base_name(enclosing?), true)
            }
            b'D' if matches!(self.peek2(), Some(b'0'..=b'5')) => { self.i += 2; (format!("~{}", base_name(enclosing?)), true) }
            b'U' => {
                self.i += 1;
                match self.next()? {
                    b'l' => {
                        let mut ps = vec![];
                        while self.peek()? != b'E' { ps.push(self.ty()?); }
                        self.i += 1;
                        if ps.len() == 1 && matches!(&ps[0], T::Raw(s) if s == "void") { ps.clear(); }
                        let n = self.seq_id(false)?;
                        (format!("[lambda({}) (instance {})]", params_str(&ps), n + 1), false)
                    }
                    b't' => { let n = self.seq_id(false)?; (format!("[unnamed type (instance {})]", n + 1), false) }
                    _ => return None,
                }
            }
            b'c' if self.peek2() == Some(b'v') => { self.i += 2; let t = self.ty()?; (format!("operator {}", show(&t)), false) }
            b'a'..=b'z' => {
                let op = operator(c, self.peek2()?)?;
                self.i += 2;
                (op.to_string(), false)
            }
            _ => return None,
        };
        // ABI tags
        let mut s = r.0;
        while self.peek() == Some(b'B') { self.i += 1; let t = self.source_name()?; s = format!("{s}[abi:{t}]"); }
        Some((s, r.1))
    }

    fn source_name(&mut self) -> Option<String> {
        let n = self.number()? as usize;
        let end = self.i.checked_add(n)?;
        if end > self.s.len() { return None; }
        let id = std::str::from_utf8(&self.s[self.i..end]).ok()?;
        self.i = end;
        Some(if id.starts_with("_GLOBAL__N") { "<unnamed>".into() } else { id.to_string() })
    }

    fn substitution(&mut self) -> Option<T> {
        self.i += 1; // S
        let std = |s: &str| Some(T::Raw(s.into()));
        let r = match self.peek()? {
            b'a' => std("std::allocator"),
            b'b' => std("std::basic_string"),
            b's' => std("std::string"),
            b'i' => std("std::istream"),
            b'o' => std("std::ostream"),
            b'd' => std("std::iostream"),
            _ => None,
        };
        if r.is_some() { self.i += 1; return r; }
        let id = self.seq_id(true)?;
        self.subs.get(id).cloned()
    }

    fn template_param(&mut self) -> Option<T> {
        self.i += 1; // T
        let n = self.seq_id(false)?;
        Some(T::Raw(format!("T{}", n + 1)))
    }

    fn template_args(&mut self) -> Option<String> {
        self.i += 1; // I
        let mut out: Vec<String> = vec![];
        while self.peek()? != b'E' {
            match self.template_arg()? {
                T::Pack(v) => out.extend(v.iter().map(show)),
                t => out.push(show(&t)),
            }
        }
        self.i += 1;
        Some(out.join(", "))
    }

    fn template_arg(&mut self) -> Option<T> {
        match self.peek()? {
            b'L' => self.literal(),
            b'J' => {
                self.i += 1;
                let mut v = vec![];
                while self.peek()? != b'E' { v.push(self.template_arg()?); }
                self.i += 1;
                Some(T::Pack(v))
            }
            b'X' => None, // expressions: unsupported → fall back
            _ => self.ty(),
        }
    }

    fn literal(&mut self) -> Option<T> {
        self.i += 1; // L
        if self.peek() == Some(b'_') && self.peek2() == Some(b'Z') {
            self.i += 2;
            let e = self.encoding()?;
            if !self.eat(b'E') { return None; }
            return Some(T::Raw(e));
        }
        let t = self.ty()?;
        let st = self.i;
        while self.peek()? != b'E' { self.i += 1; }
        let mut v = std::str::from_utf8(&self.s[st..self.i]).ok()?.to_string();
        self.i += 1;
        if let Some(rest) = v.strip_prefix('n') { v = format!("-{rest}"); }
        if v.is_empty() { return None; }
        Some(T::Raw(format!("({}){v}", show(&t))))
    }

    fn ty(&mut self) -> Option<T> {
        self.depth += 1;
        if self.depth > 128 { return None; }
        let r = self.ty_inner();
        self.depth -= 1;
        r
    }

    fn ty_inner(&mut self) -> Option<T> {
        let c = self.peek()?;
        if let Some(b) = builtin(c) { self.i += 1; return Some(T::Raw(b.into())); }
        let t = match c {
            b'P' => { self.i += 1; T::Ptr(Box::new(self.ty()?)) }
            b'R' => { self.i += 1; T::Ref(Box::new(self.ty()?)) }
            b'O' => { self.i += 1; T::RRef(Box::new(self.ty()?)) }
            b'r' | b'V' | b'K' => {
                let mut cv = 0;
                loop {
                    match self.peek()? { b'r' => cv |= RESTRICT, b'V' => cv |= VOLATILE, b'K' => cv |= CONST, _ => break }
                    self.i += 1;
                }
                T::Cv(cv, Box::new(self.ty()?))
            }
            b'F' => {
                self.i += 1;
                let _ = self.eat(b'Y');
                let ret = self.ty()?;
                let mut ps = vec![];
                while self.peek()? != b'E' {
                    if (self.peek() == Some(b'R') || self.peek() == Some(b'O')) && self.peek2() == Some(b'E') { self.i += 1; continue; }
                    ps.push(self.ty()?);
                }
                self.i += 1;
                if ps.len() == 1 && matches!(&ps[0], T::Raw(s) if s == "void") { ps.clear(); }
                T::Func { ret: Box::new(ret), params: ps, cv: 0 }
            }
            b'A' => {
                self.i += 1;
                let dim = if self.peek()? == b'_' { String::new() } else { self.number()?.to_string() };
                if !self.eat(b'_') { return None; }
                T::Array(dim, Box::new(self.ty()?))
            }
            b'M' => {
                self.i += 1;
                let cls = self.ty()?;
                let mem = self.ty()?;
                T::Raw(combine(&mem, &format!("{}::*", show(&cls))))
            }
            b'T' => {
                let t = self.template_param()?;
                if self.peek() == Some(b'I') {
                    self.subs.push(t.clone());
                    let args = self.template_args()?;
                    T::Raw(format!("{}<{args}>", show(&t)))
                } else { t }
            }
            b'S' if self.peek2() != Some(b't') => {
                let t = self.substitution()?;
                if self.peek() == Some(b'I') {
                    let args = self.template_args()?;
                    T::Raw(format!("{}<{args}>", show(&t)))
                } else {
                    return Some(t); // substitutions are not re-added
                }
            }
            b'D' => {
                self.i += 1;
                match self.next()? {
                    b'n' => T::Raw("std::nullptr_t".into()),
                    b's' => T::Raw("char16_t".into()),
                    b'i' => T::Raw("char32_t".into()),
                    b'u' => T::Raw("char8_t".into()),
                    b'a' => T::Raw("auto".into()),
                    b'c' => T::Raw("decltype(auto)".into()),
                    b'h' => T::Raw("__fp16".into()),
                    b'F' => {
                        let n = self.number()?;
                        let _ = self.eat(b'b');
                        if !self.eat(b'_') { return None; }
                        T::Raw(format!("_Float{n}"))
                    }
                    b'p' => {
                        let t = self.ty()?;
                        T::Raw(format!("{}...", show(&t)))
                    }
                    _ => return None,
                }
            }
            b'u' => { self.i += 1; T::Raw(self.source_name()?) }
            b'N' | b'Z' | b'0'..=b'9' | b'S' => T::Raw(self.name()?.s),
            _ => return None,
        };
        self.subs.push(t.clone());
        Some(t)
    }
}

fn base_name(s: &str) -> String {
    // last component without template args: "ns::Foo<int>" -> "Foo"
    let mut depth = 0;
    let mut start = 0;
    let b = s.as_bytes();
    let mut i = 0;
    let mut end = s.len();
    while i < b.len() {
        match b[i] {
            b'<' => { if depth == 0 { end = i; } depth += 1; }
            b'>' => depth -= 1,
            b':' if depth == 0 && i + 1 < b.len() && b[i + 1] == b':' => { start = i + 2; end = s.len(); i += 1; }
            _ => {}
        }
        i += 1;
    }
    s[start..end.max(start)].to_string()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Expected strings produced by NVIDIA cu++filt (CUDA 13.4) for names emitted by nvcc
    /// (sm_120 cubins of fta-gpu-trace/fta-gpu-static fixtures + a template/lambda stress file).
    const CASES: &[(&str, &str)] = &[
        ("_Z11copy_scalarPKfPfi", "copy_scalar(const float *, float *, int)"),
        ("_Z11nested_tmplIiN2ns5inner3VecIcLi2EEEEvNS2_INS2_IT_Li2EEELi3EEET0_PNS2_IS7_Li1EEE", "void nested_tmpl<int, ns::inner::Vec<char, (int)2>>(ns::inner::Vec<ns::inner::Vec<T1, (int)2>, (int)3>, T2, ns::inner::Vec<T2, (int)1> *)"),
        ("_Z11smem_reducePKfPfi", "smem_reduce(const float *, float *, int)"),
        ("_Z11spill_heavyPKfPfii", "spill_heavy(const float *, float *, int, int)"),
        ("_Z12calls_helperIiEvPT_", "void calls_helper<int>(T1 *)"),
        ("_Z4busyPfii", "busy(float *, int, int)"),
        ("_Z4warmPfii", "warm(float *, int, int)"),
        ("_Z5applyI7FunctorEvT_Pfshldbatxj", "void apply<Functor>(T1, float *, short, unsigned char, long, double, bool, signed char, unsigned short, long long, unsigned int)"),
        ("_Z5applyIZ4hostvEUlfE_EvT_Pfshldbatxj", "void apply<host()::[lambda(float) (instance 1)]>(T1, float *, short, unsigned char, long, double, bool, signed char, unsigned short, long long, unsigned int)"),
        ("_Z5applyIZZ4hostvENKUlvE_clEvEUlfE_EvT_Pfshldbatxj", "void apply<host()::[lambda() (instance 1)]::operator ()() const::[lambda(float) (instance 1)]>(T1, float *, short, unsigned char, long, double, bool, signed char, unsigned short, long long, unsigned int)"),
        ("_Z6deep_kIiEvPN5Outer5Inner4DeepIT_EES3_", "void deep_k<int>(Outer::Inner::Deep<T1> *, T1)"),
        ("_Z6fp16_kI13__nv_bfloat16EvPT_7__half2", "void fp16_k<__nv_bfloat16>(T1 *, __half2)"),
        ("_Z6fp16_kI6__halfEvPT_7__half2", "void fp16_k<__half>(T1 *, __half2)"),
        ("_Z6half_kP6float24int45uint3", "half_k(float2 *, int4, uint3)"),
        ("_Z6pack_kIJLi1ELi2ELi3EEEvi", "void pack_k<(int)1, (int)2, (int)3>(int)"),
        ("_Z6pair_kIffEvPT_PT0_PS1_RKS2_", "void pair_k<float, float>(T1 *, T2 *, T1 **, const T2 &)"),
        ("_Z6pair_kIifEvPT_PT0_PS1_RKS2_", "void pair_k<int, float>(T1 *, T2 *, T1 **, const T2 &)"),
        ("_Z6vecAddPKfS0_Pfi", "vecAdd(const float *, const float *, float *, int)"),
        ("_Z7fnptr_kPFiifEPiRA4_i", "fnptr_k(int (*)(int, float), int *, int (&)[4])"),
        ("_Z8dyn_smemPf", "dyn_smem(float *)"),
        ("_Z9copy_vec4PK6float4PS_i", "copy_vec4(const float4 *, float4 *, int)"),
        ("_Z9use_constPf", "use_const(float *)"),
        ("_ZN2ns5inner4tmplIdLi128ELb0EEEvPKT_PS2_NS0_3VecIS2_Li4EEEy", "void ns::inner::tmpl<double, (int)128, (bool)0>(const T1 *, T1 *, ns::inner::Vec<T1, (int)4>, unsigned long long)"),
        ("_ZN2ns5inner4tmplIfLi256ELb1EEEvPKT_PS2_NS0_3VecIS2_Li4EEEy", "void ns::inner::tmpl<float, (int)256, (bool)1>(const T1 *, T1 *, ns::inner::Vec<T1, (int)4>, unsigned long long)"),
        ("_ZN38_GLOBAL__N__47f63dbf_8_names_cu__Z2h2v11anon_kernelEPViPKPKc", "<unnamed>::anon_kernel(volatile int *, const char *const *)"),
    ];

    /// Additional cu++filt-verified cases.
    const EXTRA: &[(&str, &str)] = &[
        ("_ZN3FooC1Ev", "Foo::Foo()"),
        ("_ZN3FooD1Ev", "Foo::~Foo()"),
        ("_ZNSt6vectorIiSaIiEE9push_backERKi", "std::vector<int, std::allocator<int>>::push_back(const int &)"),
    ];

    #[test]
    fn matches_cu_filt() {
        let mut bad = vec![];
        for (m, want) in CASES.iter().chain(EXTRA) {
            let got = demangle(m);
            if &got != want { bad.push(format!("{m}\n  want {want}\n  got  {got}")); }
        }
        assert!(bad.is_empty(), "{}", bad.join("\n"));
    }

    #[test]
    fn falls_back() {
        for s in ["foo", "_Z", "_Z3fo", "_ZN3fooE.", "_Z1fv.clone", "_Z99x"] { assert_eq!(demangle(s), s); }
        assert_eq!(demangle("_ZN3FooC1Ev"), "Foo::Foo()");
        assert_eq!(demangle("_ZN3FooD1Ev"), "Foo::~Foo()");
        assert_eq!(demangle("_ZNSt6vectorIiSaIiEE9push_backERKi"), "std::vector<int, std::allocator<int>>::push_back(const int &)");
        assert!(demangle("_ZN3FooplERKS_").starts_with("Foo::operator +(const Foo"));
    }
}
