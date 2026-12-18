//! Latency statistics. All times are milliseconds unless stated.

use serde::Serialize;

/// Raw timings of one streamed request.
#[derive(Debug, Clone, Serialize, PartialEq)]
pub struct RunMetrics {
    /// Time from request start to first content chunk.
    pub ttft_ms: f64,
    /// Time from request start to end of stream.
    pub total_ms: f64,
    /// Generated tokens (server-reported if available, else content chunks).
    pub completion_tokens: u64,
    /// True if `completion_tokens` came from the server `usage` field.
    pub tokens_from_usage: bool,
    /// Whether the output parsed as a valid action (action mode only).
    pub action_ok: Option<bool>,
}

impl RunMetrics {
    /// Decode speed after the first token: (tokens - 1) / (total - ttft).
    /// None when there is no decode interval to measure.
    pub fn decode_tps(&self) -> Option<f64> {
        let dt = self.total_ms - self.ttft_ms;
        if self.completion_tokens < 2 || dt <= 0.0 {
            return None;
        }
        Some((self.completion_tokens - 1) as f64 / (dt / 1000.0))
    }
}

/// Linear-interpolation percentile (the "R-7" method used by numpy default).
/// `p` is in [0, 100]. Returns None for empty input.
pub fn percentile(values: &[f64], p: f64) -> Option<f64> {
    if values.is_empty() {
        return None;
    }
    let mut v = values.to_vec();
    v.sort_by(|a, b| a.partial_cmp(b).expect("no NaN"));
    let rank = p.clamp(0.0, 100.0) / 100.0 * (v.len() - 1) as f64;
    let lo = rank.floor() as usize;
    let hi = rank.ceil() as usize;
    Some(v[lo] + (v[hi] - v[lo]) * (rank - lo as f64))
}

#[derive(Debug, Clone, Serialize, PartialEq)]
pub struct Stat {
    pub n: usize,
    pub mean: f64,
    pub min: f64,
    pub p50: f64,
    pub p95: f64,
    pub max: f64,
}

pub fn stat(values: &[f64]) -> Option<Stat> {
    if values.is_empty() {
        return None;
    }
    let sum: f64 = values.iter().sum();
    Some(Stat {
        n: values.len(),
        mean: sum / values.len() as f64,
        min: values.iter().cloned().fold(f64::INFINITY, f64::min),
        p50: percentile(values, 50.0)?,
        p95: percentile(values, 95.0)?,
        max: values.iter().cloned().fold(f64::NEG_INFINITY, f64::max),
    })
}

#[derive(Debug, Clone, Serialize)]
pub struct Summary {
    pub runs: usize,
    pub ttft_ms: Option<Stat>,
    pub total_ms: Option<Stat>,
    pub decode_tps: Option<Stat>,
    pub completion_tokens: Option<Stat>,
    /// Action mode only: fraction of runs whose output parsed.
    pub action_ok_rate: Option<f64>,
}

pub fn summarize(runs: &[RunMetrics]) -> Summary {
    let col =
        |f: fn(&RunMetrics) -> Option<f64>| -> Vec<f64> { runs.iter().filter_map(f).collect() };
    let checked: Vec<bool> = runs.iter().filter_map(|r| r.action_ok).collect();
    Summary {
        runs: runs.len(),
        ttft_ms: stat(&col(|r| Some(r.ttft_ms))),
        total_ms: stat(&col(|r| Some(r.total_ms))),
        decode_tps: stat(&col(|r| r.decode_tps())),
        completion_tokens: stat(&col(|r| Some(r.completion_tokens as f64))),
        action_ok_rate: if checked.is_empty() {
            None
        } else {
            Some(checked.iter().filter(|b| **b).count() as f64 / checked.len() as f64)
        },
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn close(a: f64, b: f64) -> bool {
        (a - b).abs() < 1e-9
    }

    #[test]
    fn percentile_basics() {
        let v = [10.0, 20.0, 30.0, 40.0, 50.0];
        assert!(close(percentile(&v, 0.0).unwrap(), 10.0));
        assert!(close(percentile(&v, 50.0).unwrap(), 30.0));
        assert!(close(percentile(&v, 100.0).unwrap(), 50.0));
        assert!(close(percentile(&v, 95.0).unwrap(), 48.0));
        assert!(close(percentile(&[5.0], 95.0).unwrap(), 5.0));
        assert!(percentile(&[], 50.0).is_none());
    }

    #[test]
    fn percentile_is_order_independent() {
        let a = percentile(&[3.0, 1.0, 2.0, 4.0], 50.0).unwrap();
        assert!(close(a, 2.5));
    }

    #[test]
    fn decode_tps_math() {
        let r = RunMetrics {
            ttft_ms: 100.0,
            total_ms: 1100.0,
            completion_tokens: 51,
            tokens_from_usage: true,
            action_ok: None,
        };
        // 50 inter-token intervals over 1.0 s
        assert!(close(r.decode_tps().unwrap(), 50.0));
        let single = RunMetrics {
            completion_tokens: 1,
            ..r.clone()
        };
        assert!(single.decode_tps().is_none());
        let zero = RunMetrics {
            total_ms: 100.0,
            ..r
        };
        assert!(zero.decode_tps().is_none());
    }

    #[test]
    fn summary_math() {
        let mk = |ttft: f64, total: f64, tok: u64, ok: Option<bool>| RunMetrics {
            ttft_ms: ttft,
            total_ms: total,
            completion_tokens: tok,
            tokens_from_usage: false,
            action_ok: ok,
        };
        let runs = vec![
            mk(10.0, 110.0, 11, Some(true)),
            mk(20.0, 220.0, 21, Some(false)),
            mk(30.0, 330.0, 31, Some(true)),
        ];
        let s = summarize(&runs);
        assert_eq!(s.runs, 3);
        let t = s.ttft_ms.unwrap();
        assert!(
            close(t.mean, 20.0) && close(t.p50, 20.0) && close(t.min, 10.0) && close(t.max, 30.0)
        );
        // every run decodes at 10 / 0.1 s = 100 tok/s
        assert!(close(s.decode_tps.unwrap().mean, 100.0));
        assert!(close(s.action_ok_rate.unwrap(), 2.0 / 3.0));
        assert!(summarize(&[]).ttft_ms.is_none());
    }
}
