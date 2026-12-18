//! Blocking streaming client. One request = one measured run.

use crate::metrics::RunMetrics;
use crate::sse::{parse_line, Event};
use lfqlm_actions::{Action, Format};
use serde_json::json;
use std::io::{BufRead, BufReader};
use std::time::{Duration, Instant};

#[derive(Debug, Clone)]
pub struct RequestConfig {
    /// Base URL such as `http://127.0.0.1:8080`.
    pub base_url: String,
    /// Model name sent in the request (llama.cpp ignores it).
    pub model: String,
    pub prompt: String,
    pub max_tokens: u32,
    pub temperature: f64,
    /// If set, the output must parse as an action in this format.
    pub action_format: Option<Format>,
    pub timeout: Duration,
}

/// Result of one run plus the generated text.
pub struct RunOutput {
    pub metrics: RunMetrics,
    pub text: String,
}

pub fn run_once(cfg: &RequestConfig) -> Result<RunOutput, String> {
    let url = format!("{}/v1/chat/completions", cfg.base_url.trim_end_matches('/'));
    let body = json!({
        "model": cfg.model,
        "messages": [{"role": "user", "content": cfg.prompt}],
        "max_tokens": cfg.max_tokens,
        "temperature": cfg.temperature,
        "stream": true,
        "stream_options": {"include_usage": true},
    });
    let agent = ureq::AgentBuilder::new().timeout(cfg.timeout).build();
    let start = Instant::now();
    let resp = agent
        .post(&url)
        .set("Content-Type", "application/json")
        .send_string(&body.to_string())
        .map_err(|e| format!("request failed: {e}"))?;
    let reader = BufReader::new(resp.into_reader());

    let mut ttft: Option<f64> = None;
    let mut chunks: u64 = 0;
    let mut usage: Option<u64> = None;
    let mut text = String::new();
    let mut finished = false;
    for line in reader.lines() {
        let line = line.map_err(|e| format!("read failed: {e}"))?;
        let mut done = false;
        for ev in parse_line(&line) {
            match ev {
                Event::Content(t) => {
                    if ttft.is_none() {
                        ttft = Some(start.elapsed().as_secs_f64() * 1000.0);
                    }
                    chunks += 1;
                    text.push_str(&t);
                }
                Event::Usage { completion_tokens } => usage = Some(completion_tokens),
                Event::Done => done = true,
                Event::Ignore => {}
            }
        }
        if done {
            finished = true;
            break;
        }
    }
    if !finished {
        return Err("stream ended before [DONE]".into());
    }
    let total_ms = start.elapsed().as_secs_f64() * 1000.0;
    let ttft_ms = ttft.ok_or("no content received")?;
    let action_ok = cfg
        .action_format
        .map(|f| Action::decode(f, text.trim()).is_ok());
    Ok(RunOutput {
        metrics: RunMetrics {
            ttft_ms,
            total_ms,
            completion_tokens: usage.unwrap_or(chunks),
            tokens_from_usage: usage.is_some(),
            action_ok,
        },
        text,
    })
}
