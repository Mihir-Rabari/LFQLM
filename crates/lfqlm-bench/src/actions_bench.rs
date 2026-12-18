//! Parse-speed and size comparison of the action formats (no model needed).

use lfqlm_actions::{samples, Action, Format};
use serde::Serialize;
use std::hint::black_box;
use std::time::Instant;

#[derive(Debug, Serialize)]
pub struct FormatResult {
    pub format: &'static str,
    /// Mean encoded size over the sample set.
    pub mean_bytes: f64,
    /// Mean size relative to verbose JSON.
    pub bytes_vs_verbose: f64,
    pub decode_ns_per_action: f64,
    pub encode_ns_per_action: f64,
}

/// Time `iters` passes over the sample set for every format.
pub fn run(iters: u32) -> Vec<FormatResult> {
    let acts = samples();
    let verbose_mean = mean_bytes(&acts, Format::VerboseJson);
    Format::ALL
        .iter()
        .map(|&f| {
            let encoded: Vec<String> = acts
                .iter()
                .map(|a| a.encode(f).expect("valid sample"))
                .collect();
            let n = (iters as usize * acts.len()) as f64;

            let t = Instant::now();
            for _ in 0..iters {
                for s in &encoded {
                    black_box(Action::decode(f, black_box(s)).expect("valid sample"));
                }
            }
            let dec = t.elapsed().as_nanos() as f64 / n;

            let t = Instant::now();
            for _ in 0..iters {
                for a in &acts {
                    black_box(black_box(a).encode(f).expect("valid sample"));
                }
            }
            let enc = t.elapsed().as_nanos() as f64 / n;

            let mean = mean_bytes(&acts, f);
            FormatResult {
                format: f.name(),
                mean_bytes: mean,
                bytes_vs_verbose: mean / verbose_mean,
                decode_ns_per_action: dec,
                encode_ns_per_action: enc,
            }
        })
        .collect()
}

fn mean_bytes(acts: &[Action], f: Format) -> f64 {
    acts.iter()
        .map(|a| a.encode(f).expect("valid sample").len() as f64)
        .sum::<f64>()
        / acts.len() as f64
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sizes_ordered() {
        let r = run(2);
        assert_eq!(r.len(), 3);
        assert!((r[0].bytes_vs_verbose - 1.0).abs() < 1e-12);
        assert!(r[1].mean_bytes < r[0].mean_bytes);
        assert!(r[2].mean_bytes < r[1].mean_bytes);
    }
}
