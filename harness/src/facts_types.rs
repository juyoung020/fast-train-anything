//! `native/facts.json` — machine + problem facts that decide card applicability (T0, frozen).
//!
//! Written by `tfa facts` (E2) from `tfa doctor`, spec.yaml and the contract. Read by
//! `tfa card check` to evaluate the `predicate` of an `na` condition
//! (`ontology/cards/conditions.yaml`, E1). The predicate language is defined and evaluated
//! here so E1 and E2 agree on it:
//!
//! ```text
//! expr := or ; or := and ('||' and)* ; and := not ('&&' not)* ; not := '!' not | cmp
//! cmp  := atom (('=='|'!='|'<='|'>='|'<'|'>') atom)?
//! atom := <fact key> | number | 'string' | "string" | true | false | '(' expr ')'
//! ```
//! A bare key is truthy when it is `true`, a non-zero number or a non-empty string.
use crate::util::Res;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value as J};
use std::path::Path;

#[derive(Serialize, Deserialize, Debug, Clone, PartialEq, Default)]
#[serde(deny_unknown_fields)]
pub struct Facts {
    // machine (tfa doctor / nvidia-smi / OS)
    /// e.g. "NVIDIA GeForce RTX 5070 Ti"; "" without a GPU
    pub gpu_name: String,
    /// compute capability as an integer: 120 for sm_120, 89 for sm_89; 0 without a GPU
    pub sm: u32,
    pub sm_count: u32,
    pub vram_gb: f64,
    pub numa_nodes: u32,
    /// logical cores
    pub cpu_cores: u32,
    /// windows | linux | macos
    pub os: String,
    pub has_nvcc: bool,
    pub has_gpu: bool,
    pub multi_gpu: bool,
    // problem (spec.yaml dims/hyperparameters + contract)
    pub n_env: u64,
    pub obs_dim: u64,
    /// discrete: number of actions; continuous: action vector length
    pub act_dim: u64,
    /// discrete | continuous | multi_discrete
    pub act_kind: String,
    /// widest hidden layer of the policy/value networks
    pub net_hidden_max: u64,
    pub has_conv: bool,
    pub has_rnn: bool,
    pub has_contacts: bool,
    pub has_images: bool,
    pub uses_dataloader: bool,
    /// ppo | sac | dqn | a2c | impala | ... (lower case)
    pub algo: String,
    /// dtype of the native simulator state buffers per the contract: f32 | f64
    pub state_dtype: String,
}

/// Every key a predicate may use, in declaration order.
pub const FACT_KEYS: &[&str] = &[
    "gpu_name", "sm", "sm_count", "vram_gb", "numa_nodes", "cpu_cores", "os", "has_nvcc", "has_gpu", "multi_gpu", "n_env", "obs_dim", "act_dim", "act_kind", "net_hidden_max", "has_conv", "has_rnn",
    "has_contacts", "has_images", "uses_dataloader", "algo", "state_dtype",
];

impl Facts {
    pub fn load(path: &Path) -> Res<Facts> {
        let t = std::fs::read_to_string(path).map_err(|e| format!("{}: {e}", path.display()))?;
        serde_json::from_str(&t).map_err(|e| format!("{}: {e}", path.display()))
    }
    pub fn save(&self, path: &Path) -> Res {
        if let Some(d) = path.parent() {
            std::fs::create_dir_all(d).map_err(|e| e.to_string())?;
        }
        std::fs::write(path, serde_json::to_string_pretty(self).unwrap() + "\n").map_err(|e| format!("{}: {e}", path.display()))
    }
    /// Value of one key (None for unknown keys).
    pub fn value(&self, key: &str) -> Option<J> {
        let v = serde_json::to_value(self).ok()?;
        v.get(key).cloned()
    }
    /// Evaluate a predicate (grammar in the module doc).
    pub fn eval(&self, predicate: &str) -> Res<bool> {
        let toks = lex(predicate)?;
        let mut p = Parser { t: &toks, i: 0, facts: Some(self), keys: vec![] };
        let v = p.or()?;
        if p.i != toks.len() {
            return Err(format!("predicate `{predicate}`: unexpected `{}`", toks[p.i]));
        }
        Ok(truthy(&v))
    }
}

/// Keys a predicate references; Err on syntax errors or unknown keys.
pub fn predicate_keys(predicate: &str) -> Res<Vec<String>> {
    let toks = lex(predicate)?;
    let mut p = Parser { t: &toks, i: 0, facts: None, keys: vec![] };
    p.or()?;
    if p.i != toks.len() {
        return Err(format!("predicate `{predicate}`: unexpected `{}`", toks[p.i]));
    }
    Ok(p.keys)
}

fn truthy(v: &J) -> bool {
    match v {
        J::Bool(b) => *b,
        J::Number(n) => n.as_f64().map(|x| x != 0.0).unwrap_or(false),
        J::String(s) => !s.is_empty(),
        _ => false,
    }
}

fn lex(s: &str) -> Res<Vec<String>> {
    let c: Vec<char> = s.chars().collect();
    let mut out = vec![];
    let mut i = 0;
    while i < c.len() {
        let ch = c[i];
        if ch.is_whitespace() {
            i += 1;
        } else if ch == '\'' || ch == '"' {
            let mut j = i + 1;
            while j < c.len() && c[j] != ch {
                j += 1;
            }
            if j >= c.len() {
                return Err(format!("predicate `{s}`: unterminated string"));
            }
            out.push(c[i..=j].iter().collect());
            i = j + 1;
        } else if i + 1 < c.len() && ["&&", "||", "==", "!=", "<=", ">="].contains(&format!("{ch}{}", c[i + 1]).as_str()) {
            out.push(format!("{ch}{}", c[i + 1]));
            i += 2;
        } else if "!<>()".contains(ch) {
            out.push(ch.to_string());
            i += 1;
        } else if ch.is_ascii_alphanumeric() || ch == '_' || ch == '.' || ch == '-' {
            let mut j = i;
            while j < c.len() && (c[j].is_ascii_alphanumeric() || c[j] == '_' || c[j] == '.' || (c[j] == '-' && j == i)) {
                j += 1;
            }
            out.push(c[i..j].iter().collect());
            i = j;
        } else {
            return Err(format!("predicate `{s}`: bad character `{ch}`"));
        }
    }
    Ok(out)
}

struct Parser<'a> {
    t: &'a [String],
    i: usize,
    facts: Option<&'a Facts>,
    keys: Vec<String>,
}

impl Parser<'_> {
    fn peek(&self) -> Option<&str> {
        self.t.get(self.i).map(String::as_str)
    }
    fn or(&mut self) -> Res<J> {
        let mut v = self.and()?;
        while self.peek() == Some("||") {
            self.i += 1;
            let r = self.and()?;
            v = json!(truthy(&v) || truthy(&r));
        }
        Ok(v)
    }
    fn and(&mut self) -> Res<J> {
        let mut v = self.not()?;
        while self.peek() == Some("&&") {
            self.i += 1;
            let r = self.not()?;
            v = json!(truthy(&v) && truthy(&r));
        }
        Ok(v)
    }
    fn not(&mut self) -> Res<J> {
        if self.peek() == Some("!") {
            self.i += 1;
            let v = self.not()?;
            return Ok(json!(!truthy(&v)));
        }
        self.cmp()
    }
    fn cmp(&mut self) -> Res<J> {
        let a = self.atom()?;
        let op = match self.peek() {
            Some(o @ ("==" | "!=" | "<=" | ">=" | "<" | ">")) => o.to_string(),
            _ => return Ok(a),
        };
        self.i += 1;
        let b = self.atom()?;
        let r = match (a.as_f64(), b.as_f64()) {
            (Some(x), Some(y)) => match op.as_str() {
                "==" => x == y,
                "!=" => x != y,
                "<=" => x <= y,
                ">=" => x >= y,
                "<" => x < y,
                _ => x > y,
            },
            _ => match op.as_str() {
                "==" => a == b,
                "!=" => a != b,
                _ => return Err(format!("`{op}` needs numbers, got {a} and {b}")),
            },
        };
        Ok(json!(r))
    }
    fn atom(&mut self) -> Res<J> {
        let tok = self.t.get(self.i).ok_or("predicate: unexpected end")?.clone();
        self.i += 1;
        if tok == "(" {
            let v = self.or()?;
            if self.peek() != Some(")") {
                return Err("predicate: missing )".into());
            }
            self.i += 1;
            return Ok(v);
        }
        if (tok.starts_with('\'') || tok.starts_with('"')) && tok.len() >= 2 {
            return Ok(json!(tok[1..tok.len() - 1]));
        }
        if tok == "true" || tok == "false" {
            return Ok(json!(tok == "true"));
        }
        if let Ok(x) = tok.parse::<f64>() {
            return Ok(json!(x));
        }
        if !FACT_KEYS.contains(&tok.as_str()) {
            return Err(format!("predicate: unknown fact key `{tok}` (keys: {})", FACT_KEYS.join(", ")));
        }
        if !self.keys.contains(&tok) {
            self.keys.push(tok.clone());
        }
        Ok(self.facts.and_then(|f| f.value(&tok)).unwrap_or(J::Null))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn predicates() {
        let f = Facts { has_gpu: true, numa_nodes: 1, net_hidden_max: 64, act_kind: "discrete".into(), sm: 120, ..Default::default() };
        assert!(f.eval("has_gpu").unwrap());
        assert!(f.eval("!multi_gpu").unwrap());
        assert!(f.eval("numa_nodes == 1 && net_hidden_max <= 256").unwrap());
        assert!(f.eval("act_kind == 'discrete' || has_rnn").unwrap());
        assert!(!f.eval("sm < 90").unwrap());
        assert!(f.eval("!(has_conv || has_images)").unwrap());
        assert!(f.eval("bogus").is_err());
        assert_eq!(predicate_keys("!multi_gpu && sm >= 90").unwrap(), vec!["multi_gpu", "sm"]);
        let keys: Vec<String> = serde_json::to_value(Facts::default()).unwrap().as_object().unwrap().keys().cloned().collect();
        let mut want: Vec<String> = FACT_KEYS.iter().map(|s| s.to_string()).collect();
        want.sort();
        let mut got = keys;
        got.sort();
        assert_eq!(got, want, "FACT_KEYS must list exactly the struct fields");
    }
}
