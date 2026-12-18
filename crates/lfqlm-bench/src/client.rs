//! Blocking streaming client. One request = one measured run.

use crate::metrics::RunMetrics;
use crate::sse::{parse_line, parse_prompt_info, Event};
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
    /// If set, sent instead of `prompt` as `(role, content)` chat messages.
    pub messages: Option<Vec<(String, String)>>,
    /// GBNF grammar text, sent as the llama.cpp `grammar` request field.
    pub grammar: Option<String>,
    /// llama.cpp `cache_prompt` request field (None leaves the server default).
    pub cache_prompt: Option<bool>,
}

impl RequestConfig {
    /// Config with defaults for the optional fields.
    pub fn new(base_url: &str, prompt: &str, max_tokens: u32) -> Self {
        RequestConfig {
            base_url: base_url.into(),
            model: "default".into(),
            prompt: prompt.into(),
            max_tokens,
            temperature: 0.0,
            action_format: None,
            timeout: Duration::from_secs(120),
            messages: None,
            grammar: None,
            cache_prompt: None,
        }
    }

    /// The JSON request body.
    pub fn body(&self) -> serde_json::Value {
        let messages: Vec<serde_json::Value> = match &self.messages {
            Some(m) => m
                .iter()
                .map(|(r, c)| json!({"role": r, "content": c}))
                .collect(),
            None => vec![json!({"role": "user", "content": self.prompt})],
        };
        let mut body = json!({
            "model": self.model,
            "messages": messages,
            "max_tokens": self.max_tokens,
            "temperature": self.temperature,
            "stream": true,
            "stream_options": {"include_usage": true},
        });
        if let Some(g) = &self.grammar {
            body["grammar"] = json!(g);
        }
        if let Some(c) = self.cache_prompt {
            body["cache_prompt"] = json!(c);
        }
        body
    }
}

/// Result of one run plus the generated text.
pub struct RunOutput {
    pub metrics: RunMetrics,
    pub text: String,
    /// Server-reported prompt tokens, if present.
    pub prompt_tokens: Option<u64>,
    /// Prompt tokens served from the cache (llama.cpp `timings.cache_n`), if present.
    pub cached_tokens: Option<u64>,
}

pub fn run_once(cfg: &RequestConfig) -> Result<RunOutput, String> {
    let url = format!("{}/v1/chat/completions", cfg.base_url.trim_end_matches('/'));
    let body = cfg.body();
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
    let (mut prompt_tokens, mut cached_tokens) = (None, None);
    for line in reader.lines() {
        let line = line.map_err(|e| format!("read failed: {e}"))?;
        let (p, c) = parse_prompt_info(&line);
        prompt_tokens = p.or(prompt_tokens);
        cached_tokens = c.or(cached_tokens);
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
        prompt_tokens,
        cached_tokens,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn body_defaults_to_single_user_message() {
        let b = RequestConfig::new("http://x", "hi", 8).body();
        assert_eq!(b["messages"][0]["role"], "user");
        assert_eq!(b["messages"][0]["content"], "hi");
        assert!(b.get("grammar").is_none());
        assert!(b.get("cache_prompt").is_none());
    }

    #[test]
    fn body_carries_messages_grammar_and_cache_flag() {
        let mut c = RequestConfig::new("http://x", "ignored", 8);
        c.messages = Some(vec![
            ("system".into(), "s".into()),
            ("user".into(), "u".into()),
        ]);
        c.grammar = Some("root ::= \"a\"".into());
        c.cache_prompt = Some(false);
        let b = c.body();
        assert_eq!(b["messages"].as_array().unwrap().len(), 2);
        assert_eq!(b["messages"][0]["role"], "system");
        assert_eq!(b["grammar"], "root ::= \"a\"");
        assert_eq!(b["cache_prompt"], false);
    }
}
