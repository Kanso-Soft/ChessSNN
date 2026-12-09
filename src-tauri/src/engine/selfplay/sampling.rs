use rand::Rng;

/// Standard normal via Box-Muller.
#[inline]
fn standard_normal<R: Rng + ?Sized>(rng: &mut R) -> f32 {
    // u1 must be strictly positive for the logarithm.
    let u1: f32 = rng.gen_range(f32::MIN_POSITIVE..1.0);
    let u2: f32 = rng.gen_range(0.0..1.0);
    (-2.0 * u1.ln()).sqrt() * (std::f32::consts::TAU * u2).cos()
}

/// `Gamma(shape, 1)` by Marsaglia-Tsang, with the standard boost for
/// `shape < 1`.
///
/// Written out here rather than pulling in `rand_distr` for one distribution:
/// the Dirichlet root noise needs `shape = 0.3`, which is exactly the
/// sub-unit case.
pub fn sample_gamma<R: Rng + ?Sized>(shape: f32, rng: &mut R) -> f32 {
    debug_assert!(shape > 0.0);

    if shape < 1.0 {
        let u: f32 = rng.gen_range(f32::MIN_POSITIVE..1.0);
        return sample_gamma(shape + 1.0, rng) * u.powf(1.0 / shape);
    }

    let d = shape - 1.0 / 3.0;
    let c = 1.0 / (9.0 * d).sqrt();

    loop {
        let x = standard_normal(rng);
        let t = 1.0 + c * x;
        if t <= 0.0 {
            continue;
        }
        let v = t * t * t;
        let u: f32 = rng.gen_range(0.0..1.0);

        if u < 1.0 - 0.0331 * x * x * x * x {
            return d * v;
        }
        if u.ln() < 0.5 * x * x + d * (1.0 - v + v.ln()) {
            return d * v;
        }
    }
}

/// Symmetric `Dirichlet(alpha)` sample of length `n`, written into `out`.
pub fn dirichlet_into<R: Rng + ?Sized>(alpha: f32, n: usize, rng: &mut R, out: &mut Vec<f32>) {
    out.clear();
    if n == 0 {
        return;
    }
    let mut sum = 0.0f32;
    for _ in 0..n {
        let g = sample_gamma(alpha, rng).max(f32::MIN_POSITIVE);
        out.push(g);
        sum += g;
    }
    if sum > 0.0 && sum.is_finite() {
        let inv = 1.0 / sum;
        for v in out.iter_mut() {
            *v *= inv;
        }
    } else {
        // Degenerate draw: fall back to uniform rather than emitting NaNs.
        let u = 1.0 / n as f32;
        for v in out.iter_mut() {
            *v = u;
        }
    }
}

/// Sample an index from visit counts raised to `1/temperature`.
///
/// `temperature <= 0` means greedy: return the argmax, breaking ties toward the
/// first index so the choice stays deterministic.
pub fn sample_by_visits<R: Rng + ?Sized>(visits: &[u32], temperature: f32, rng: &mut R) -> usize {
    debug_assert!(!visits.is_empty());

    if temperature <= 1e-3 {
        let mut best = 0usize;
        for (i, &n) in visits.iter().enumerate() {
            if n > visits[best] {
                best = i;
            }
        }
        return best;
    }

    let inv_t = 1.0 / temperature;
    let mut weights = Vec::with_capacity(visits.len());
    let mut sum = 0.0f64;
    for &n in visits {
        let w = (n as f64).powf(inv_t as f64);
        weights.push(w);
        sum += w;
    }

    if !(sum > 0.0) || !sum.is_finite() {
        // Every edge unvisited (can happen with a tiny simulation budget):
        // fall back to uniform.
        return rng.gen_range(0..visits.len());
    }

    let mut r = rng.gen_range(0.0..1.0) as f64 * sum;
    for (i, w) in weights.iter().enumerate() {
        r -= w;
        if r <= 0.0 {
            return i;
        }
    }
    visits.len() - 1
}

/// Shannon entropy of a visit distribution, in nats.
///
/// Zero means the search put every visit on one move. Watching this collapse is
/// how a self-play run announces that it has stopped exploring.
pub fn visit_entropy(visits: &[u32]) -> f32 {
    let total: u64 = visits.iter().map(|&n| n as u64).sum();
    if total == 0 {
        return 0.0;
    }
    let inv = 1.0 / total as f32;
    let mut h = 0.0f32;
    for &n in visits {
        if n == 0 {
            continue;
        }
        let p = n as f32 * inv;
        h -= p * p.ln();
    }
    h
}

#[cfg(test)]
mod tests {
    use super::*;
    use rand::rngs::StdRng;
    use rand::SeedableRng;

    #[test]
    fn gamma_mean_is_close_to_shape() {
        let mut rng = StdRng::seed_from_u64(7);
        for &shape in &[0.3f32, 1.0, 2.5] {
            let n = 20_000;
            let mean: f64 = (0..n)
                .map(|_| sample_gamma(shape, &mut rng) as f64)
                .sum::<f64>()
                / n as f64;
            assert!(
                (mean - shape as f64).abs() < 0.08 * shape as f64 + 0.02,
                "shape {} gave mean {}",
                shape,
                mean
            );
        }
    }

    #[test]
    fn dirichlet_sums_to_one_and_is_finite() {
        let mut rng = StdRng::seed_from_u64(11);
        let mut out = Vec::new();
        for n in [1usize, 2, 20, 218] {
            dirichlet_into(0.3, n, &mut rng, &mut out);
            assert_eq!(out.len(), n);
            let sum: f32 = out.iter().sum();
            assert!((sum - 1.0).abs() < 1e-3, "n = {} sum = {}", n, sum);
            assert!(out.iter().all(|v| v.is_finite() && *v >= 0.0));
        }
    }

    #[test]
    fn greedy_temperature_picks_argmax() {
        let mut rng = StdRng::seed_from_u64(3);
        let visits = [3u32, 17, 5];
        for _ in 0..50 {
            assert_eq!(sample_by_visits(&visits, 0.0, &mut rng), 1);
        }
    }

    #[test]
    fn temperature_one_follows_visit_proportions() {
        let mut rng = StdRng::seed_from_u64(5);
        let visits = [10u32, 90];
        let mut hits = [0u32; 2];
        for _ in 0..10_000 {
            hits[sample_by_visits(&visits, 1.0, &mut rng)] += 1;
        }
        let p1 = hits[1] as f32 / 10_000.0;
        assert!((p1 - 0.9).abs() < 0.02, "p(index 1) = {}", p1);
    }

    #[test]
    fn unvisited_root_does_not_panic() {
        let mut rng = StdRng::seed_from_u64(13);
        let visits = [0u32, 0, 0];
        let i = sample_by_visits(&visits, 1.0, &mut rng);
        assert!(i < 3);
    }

    #[test]
    fn entropy_bounds() {
        assert_eq!(visit_entropy(&[0, 0, 0]), 0.0);
        assert_eq!(visit_entropy(&[10, 0, 0]), 0.0);
        let uniform = visit_entropy(&[5, 5, 5, 5]);
        assert!((uniform - 4f32.ln()).abs() < 1e-5, "{}", uniform);
    }
}
