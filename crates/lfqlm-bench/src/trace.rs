//! Multi-turn trace replay (E5): measure time to first token per turn with and
//! without the server prompt cache.
//!
//! A trace is a system prompt plus a list of user turns. The conversation
//! grows turn by turn: each request carries the system prompt, all earlier
//! user turns with the assistant replies, and the new user turn, so every
//! request starts with the previous request as its prefix.
//!
//! The replay runs two passes over the same conversation. The warm pass sends
//! `cache_prompt: true` and records the assistant replies. The cold pass sends
//! `cache_prompt: false` and reuses those replies as history, so both passes
//! send identical prompts.

use crate::client::{run_once, RequestConfig};
use crate::metrics::{stat, Stat};
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Deserialize)]
pub struct Trace {
    pub system: String,
    pub turns: Vec<String>,
}

pub fn parse_trace(s: &str) -> Result<Trace, String> {
    let t: Trace = serde_json::from_str(s).map_err(|e| format!("bad trace JSON: {e}"))?;
    if t.turns.is_empty() {
        return Err("trace has no turns".into());
    }
    Ok(t)
}

/// Messages for turn `idx` (0-based): system, then `(user, reply)` pairs for
/// earlier turns, then the user message of turn `idx`.
pub fn build_messages(trace: &Trace, replies: &[String], idx: usize) -> Vec<(String, String)> {
    let mut m = vec![("system".to_string(), trace.system.clone())];
    for (user, reply) in trace.turns.iter().zip(replies).take(idx) {
        m.push(("user".into(), user.clone()));
        m.push(("assistant".into(), reply.clone()));
    }
    m.push(("user".into(), trace.turns[idx].clone()));
    m
}

#[derive(Debug, Clone, Serialize)]
pub struct TurnResult {
    pub turn: usize,
    pub prompt_tokens: Option<u64>,
    pub cached_tokens: Option<u64>,
    pub ttft_ms: f64,
    pub total_ms: f64,
    pub completion_tokens: u64,
}

/// Run one pass. With `replies = None` the generated text becomes history
/// (warm pass); with `Some` the given replies are used as history.
pub fn run_pass(
    base: &RequestConfig,
    trace: &Trace,
    cache_prompt: bool,
    replies: Option<&[String]>,
) -> Result<(Vec<TurnResult>, Vec<String>), String> {
    let mut results = Vec::new();
    let mut generated: Vec<String> = Vec::new();
    for idx in 0..trace.turns.len() {
        let hist: &[String] = replies.unwrap_or(&generated);
        let mut cfg = base.clone();
        cfg.messages = Some(build_messages(trace, hist, idx));
        cfg.cache_prompt = Some(cache_prompt);
        let out = run_once(&cfg).map_err(|e| format!("turn {}: {e}", idx + 1))?;
        results.push(TurnResult {
            turn: idx + 1,
            prompt_tokens: out.prompt_tokens,
            cached_tokens: out.cached_tokens,
            ttft_ms: out.metrics.ttft_ms,
            total_ms: out.metrics.total_ms,
            completion_tokens: out.metrics.completion_tokens,
        });
        generated.push(out.text.trim().to_string());
    }
    Ok((results, generated))
}

#[derive(Debug, Serialize)]
pub struct TraceReport {
    pub target: String,
    pub turns: usize,
    pub max_tokens: u32,
    pub warm: Vec<TurnResult>,
    pub cold: Vec<TurnResult>,
    /// TTFT over turns 2..N (turn 1 has no earlier prefix to reuse).
    pub warm_ttft_ms_turns_2_plus: Option<Stat>,
    pub cold_ttft_ms_turns_2_plus: Option<Stat>,
    /// cold mean / warm mean over turns 2..N.
    pub ttft_speedup_mean: Option<f64>,
}

pub fn make_report(
    target: &str,
    max_tokens: u32,
    warm: Vec<TurnResult>,
    cold: Vec<TurnResult>,
) -> TraceReport {
    let tail = |v: &[TurnResult]| -> Option<Stat> {
        let xs: Vec<f64> = v.iter().skip(1).map(|r| r.ttft_ms).collect();
        stat(&xs)
    };
    let w = tail(&warm);
    let c = tail(&cold);
    let speed = match (&w, &c) {
        (Some(w), Some(c)) if w.mean > 0.0 => Some(c.mean / w.mean),
        _ => None,
    };
    TraceReport {
        target: target.into(),
        turns: warm.len(),
        max_tokens,
        warm,
        cold,
        warm_ttft_ms_turns_2_plus: w,
        cold_ttft_ms_turns_2_plus: c,
        ttft_speedup_mean: speed,
    }
}

pub fn to_markdown(r: &TraceReport) -> String {
    let mut out = format!(
        "Target `{}`, {} turns, max_tokens {}.\n\n| Turn | Prompt tokens | Cached (warm) | TTFT warm ms | TTFT cold ms |\n|---|---|---|---|---|\n",
        r.target, r.turns, r.max_tokens
    );
    let opt = |v: Option<u64>| v.map_or("n/a".to_string(), |x| x.to_string());
    for (w, c) in r.warm.iter().zip(&r.cold) {
        out.push_str(&format!(
            "| {} | {} | {} | {:.1} | {:.1} |\n",
            w.turn,
            opt(w.prompt_tokens),
            opt(w.cached_tokens),
            w.ttft_ms,
            c.ttft_ms
        ));
    }
    if let (Some(w), Some(c), Some(s)) = (
        &r.warm_ttft_ms_turns_2_plus,
        &r.cold_ttft_ms_turns_2_plus,
        r.ttft_speedup_mean,
    ) {
        out.push_str(&format!(
            "\nTurns 2+: warm TTFT mean {:.1} ms (p95 {:.1}), cold mean {:.1} ms (p95 {:.1}), speedup {:.2}x.\n",
            w.mean, w.p95, c.mean, c.p95, s
        ));
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn trace() -> Trace {
        parse_trace(r#"{"system":"S","turns":["a","b","c"]}"#).unwrap()
    }

    #[test]
    fn shipped_trace_has_20_turns_and_long_prefix() {
        let t = parse_trace(include_str!("../../../traces/browser-20turn.json")).unwrap();
        assert_eq!(t.turns.len(), 20);
        assert!(t.system.split_whitespace().count() > 500);
    }

    #[test]
    fn parse_rejects_bad_input() {
        assert!(parse_trace("{").is_err());
        assert!(parse_trace(r#"{"system":"s","turns":[]}"#).is_err());
    }

    #[test]
    fn messages_grow_and_keep_prefix() {
        let t = trace();
        let r = vec!["ra".to_string(), "rb".to_string()];
        let m0 = build_messages(&t, &r, 0);
        let m1 = build_messages(&t, &r, 1);
        let m2 = build_messages(&t, &r, 2);
        assert_eq!(m0.len(), 2);
        assert_eq!(m1.len(), 4);
        assert_eq!(m2.len(), 6);
        assert_eq!(m2[1], ("user".to_string(), "a".to_string()));
        assert_eq!(m2[2], ("assistant".to_string(), "ra".to_string()));
        assert_eq!(m2[5], ("user".to_string(), "c".to_string()));
        // each request extends the previous one (stable prefix), except that
        // the last user message of the earlier request is followed by its reply
        assert_eq!(m1[..m0.len()], m0[..]);
        assert_eq!(m2[..m1.len()], m1[..]);
    }

    fn tr(turn: usize, ttft: f64) -> TurnResult {
        TurnResult {
            turn,
            prompt_tokens: Some(10),
            cached_tokens: None,
            ttft_ms: ttft,
            total_ms: ttft + 1.0,
            completion_tokens: 1,
        }
    }

    #[test]
    fn report_ignores_first_turn_and_computes_speedup() {
        let warm = vec![tr(1, 1000.0), tr(2, 100.0), tr(3, 100.0)];
        let cold = vec![tr(1, 1000.0), tr(2, 400.0), tr(3, 600.0)];
        let r = make_report("t", 8, warm, cold);
        assert_eq!(r.warm_ttft_ms_turns_2_plus.as_ref().unwrap().mean, 100.0);
        assert_eq!(r.cold_ttft_ms_turns_2_plus.as_ref().unwrap().mean, 500.0);
        assert_eq!(r.ttft_speedup_mean, Some(5.0));
        let md = to_markdown(&r);
        assert!(md.contains("speedup 5.00x"), "{md}");
    }
}
