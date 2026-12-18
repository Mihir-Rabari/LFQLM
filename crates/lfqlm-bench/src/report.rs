//! JSON and markdown rendering of a benchmark summary.

use crate::metrics::{Stat, Summary};
use serde::Serialize;

#[derive(Debug, Serialize)]
pub struct Report {
    pub target: String,
    pub model: String,
    pub prompt: String,
    pub max_tokens: u32,
    pub warmup: usize,
    pub summary: Summary,
    pub errors: usize,
}

fn row(name: &str, unit: &str, s: &Option<Stat>) -> String {
    match s {
        Some(s) => format!(
            "| {name} | {unit} | {:.1} | {:.1} | {:.1} | {:.1} | {:.1} |\n",
            s.mean, s.min, s.p50, s.p95, s.max
        ),
        None => format!("| {name} | {unit} | n/a | n/a | n/a | n/a | n/a |\n"),
    }
}

pub fn to_markdown(r: &Report) -> String {
    let mut out = format!(
        "Target `{}`, model `{}`, {} measured runs ({} warmup, {} errors), max_tokens {}.\n\n",
        r.target, r.model, r.summary.runs, r.warmup, r.errors, r.max_tokens
    );
    out.push_str(
        "| Metric | Unit | mean | min | p50 | p95 | max |\n|---|---|---|---|---|---|---|\n",
    );
    out.push_str(&row("TTFT", "ms", &r.summary.ttft_ms));
    out.push_str(&row("Total latency", "ms", &r.summary.total_ms));
    out.push_str(&row("Decode speed", "tok/s", &r.summary.decode_tps));
    out.push_str(&row(
        "Completion tokens",
        "tokens",
        &r.summary.completion_tokens,
    ));
    if let Some(rate) = r.summary.action_ok_rate {
        out.push_str(&format!("\nAction parse success: {:.1}%\n", rate * 100.0));
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::metrics::{summarize, RunMetrics};

    #[test]
    fn markdown_has_rows() {
        let runs = vec![RunMetrics {
            ttft_ms: 10.0,
            total_ms: 110.0,
            completion_tokens: 11,
            tokens_from_usage: true,
            action_ok: Some(true),
        }];
        let r = Report {
            target: "t".into(),
            model: "m".into(),
            prompt: "p".into(),
            max_tokens: 8,
            warmup: 0,
            summary: summarize(&runs),
            errors: 0,
        };
        let md = to_markdown(&r);
        assert!(md.contains("| TTFT | ms | 10.0 |"));
        assert!(md.contains("| Decode speed | tok/s | 100.0 |"));
        assert!(md.contains("100.0%"));
        let js = serde_json::to_string(&r).unwrap();
        assert!(js.contains("\"p95\""));
    }
}
