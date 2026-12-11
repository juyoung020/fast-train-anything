//! Statistics for run comparison: Mann-Whitney U (normal approximation with tie correction)
//! and a percentile bootstrap CI of the median ratio. Deterministic (fixed-seed xorshift).

/// Two-sided Mann-Whitney U test. Returns (U of `a`, z, p). p = 1 when either side is empty.
pub fn mann_whitney(a: &[f64], b: &[f64]) -> (f64, f64, f64) {
    let (n1, n2) = (a.len(), b.len());
    if n1 == 0 || n2 == 0 { return (0.0, 0.0, 1.0); }
    let mut all: Vec<(f64, bool)> = a.iter().map(|&x| (x, true)).chain(b.iter().map(|&x| (x, false))).collect();
    all.sort_by(|x, y| x.0.partial_cmp(&y.0).unwrap_or(std::cmp::Ordering::Equal));
    let n = all.len();
    let (mut r1, mut ties) = (0.0, 0.0);
    let mut i = 0;
    while i < n {
        let mut j = i;
        while j + 1 < n && all[j + 1].0 == all[i].0 { j += 1; }
        let rank = (i + j) as f64 / 2.0 + 1.0;
        let t = (j - i + 1) as f64;
        ties += t * t * t - t;
        for x in &all[i..=j] { if x.1 { r1 += rank; } }
        i = j + 1;
    }
    let (f1, f2, nf) = (n1 as f64, n2 as f64, n as f64);
    let u1 = r1 - f1 * (f1 + 1.0) / 2.0;
    let mu = f1 * f2 / 2.0;
    let var = f1 * f2 / 12.0 * ((nf + 1.0) - ties / (nf * (nf - 1.0)).max(1.0));
    if var <= 0.0 { return (u1, 0.0, 1.0); }
    // continuity correction
    let d = u1 - mu;
    let z = (d.abs() - 0.5).max(0.0) / var.sqrt() * d.signum();
    (u1, z, 2.0 * (1.0 - phi(z.abs())))
}

/// Standard normal CDF (Abramowitz-Stegun 7.1.26 erf, |err| < 1.5e-7).
pub fn phi(x: f64) -> f64 {
    let t = 1.0 / (1.0 + 0.3275911 * x.abs() / std::f64::consts::SQRT_2);
    let y = 1.0 - (((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t * (-(x * x) / 2.0).exp();
    if x >= 0.0 { 0.5 * (1.0 + y) } else { 0.5 * (1.0 - y) }
}

pub fn median(v: &[f64]) -> f64 {
    if v.is_empty() { return 0.0; }
    let mut s = v.to_vec();
    s.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let n = s.len();
    if n % 2 == 1 { s[n / 2] } else { (s[n / 2 - 1] + s[n / 2]) / 2.0 }
}

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 { self.0 ^= self.0 << 13; self.0 ^= self.0 >> 7; self.0 ^= self.0 << 17; self.0 }
    fn idx(&mut self, n: usize) -> usize { (self.next() % n as u64) as usize }
}

/// 95 % percentile-bootstrap CI of median(b) / median(a) (`iters` resamples, capped at 2000 per side).
pub fn bootstrap_ratio_ci(a: &[f64], b: &[f64], iters: usize) -> Option<(f64, f64, f64)> {
    if a.len() < 2 || b.len() < 2 { return None; }
    let cap = |v: &[f64]| -> Vec<f64> { if v.len() <= 2000 { v.to_vec() } else { let st = v.len() as f64 / 2000.0; (0..2000).map(|i| v[(i as f64 * st) as usize]).collect() } };
    let (a, b) = (cap(a), cap(b));
    let point = median(&b) / median(&a).max(1e-12);
    let mut rng = Rng(0x9E3779B97F4A7C15);
    let (mut ra, mut rb) = (vec![0.0; a.len()], vec![0.0; b.len()]);
    let mut out: Vec<f64> = (0..iters.max(100)).map(|_| {
        for x in ra.iter_mut() { *x = a[rng.idx(a.len())]; }
        for x in rb.iter_mut() { *x = b[rng.idx(b.len())]; }
        median(&rb) / median(&ra).max(1e-12)
    }).collect();
    out.sort_by(|x, y| x.partial_cmp(y).unwrap());
    let q = |p: f64| out[((out.len() - 1) as f64 * p).round() as usize];
    Some((point, q(0.025), q(0.975)))
}

/// Verdict for "b vs a" on a time metric (lower is better): significant (p < alpha and the CI
/// excludes 1) and larger than `min_effect` (fractional change).
pub fn verdict(p: f64, ci: Option<(f64, f64, f64)>, alpha: f64, min_effect: f64) -> &'static str {
    match ci {
        Some((r, _, hi)) if p < alpha && hi < 1.0 && 1.0 - r >= min_effect => "faster",
        Some((r, lo, _)) if p < alpha && lo > 1.0 && r - 1.0 >= min_effect => "slower",
        Some(_) => "indistinguishable",
        None => "insufficient-data",
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn mw_known_values() {
        // identical distributions -> p ~ 1
        let a: Vec<f64> = (0..50).map(|i| i as f64).collect();
        let (_, _, p) = mann_whitney(&a, &a);
        assert!(p > 0.9, "{p}");
        // completely separated -> tiny p; U of a = 0 when all a < b
        let b: Vec<f64> = (100..150).map(|i| i as f64).collect();
        let (u, z, p) = mann_whitney(&a, &b);
        assert_eq!(u, 0.0);
        assert!(z < -8.0 && p < 1e-10, "{z} {p}");
        // small textbook case: a={1,2,3}, b={4,5,6}: U=0, exact p=0.1; normal approx with continuity ~0.081
        let (u, _, p) = mann_whitney(&[1.0, 2.0, 3.0], &[4.0, 5.0, 6.0]);
        assert_eq!(u, 0.0);
        assert!((p - 0.081).abs() < 0.01, "{p}");
        assert!((phi(1.959964) - 0.975).abs() < 1e-6);
    }
    #[test]
    fn bootstrap_and_verdict() {
        let a: Vec<f64> = (0..200).map(|i| 100.0 + (i % 7) as f64).collect();
        let b: Vec<f64> = a.iter().map(|x| x * 0.8).collect();
        let ci = bootstrap_ratio_ci(&a, &b, 500).unwrap();
        assert!((ci.0 - 0.8).abs() < 0.01 && ci.1 <= ci.0 && ci.2 >= ci.0 && ci.2 < 0.85, "{ci:?}");
        let (_, _, p) = mann_whitney(&a, &b);
        assert_eq!(verdict(p, Some(ci), 0.01, 0.01), "faster");
        let ci = bootstrap_ratio_ci(&a, &a, 500).unwrap();
        let (_, _, p) = mann_whitney(&a, &a);
        assert_eq!(verdict(p, Some(ci), 0.01, 0.01), "indistinguishable");
        assert_eq!(verdict(1.0, bootstrap_ratio_ci(&a[..1], &b, 100), 0.01, 0.01), "insufficient-data");
    }
}
