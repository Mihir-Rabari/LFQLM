//! Parsing of OpenAI-style streaming (`text/event-stream`) chat chunks.

use serde_json::Value;

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Event {
    /// A chunk with non-empty generated text.
    Content(String),
    /// A chunk carrying server-side token usage.
    Usage { completion_tokens: u64 },
    /// `data: [DONE]`
    Done,
    /// Comment, blank line, role-only chunk, or finish chunk without text.
    Ignore,
}

/// Parse one line of the SSE stream. Returns events found on that line
/// (a chunk can carry both content and usage).
pub fn parse_line(line: &str) -> Vec<Event> {
    let line = line.trim_end_matches(['\r', '\n']);
    let Some(data) = line.strip_prefix("data:") else {
        return vec![Event::Ignore];
    };
    let data = data.trim();
    if data == "[DONE]" {
        return vec![Event::Done];
    }
    let Ok(v) = serde_json::from_str::<Value>(data) else {
        return vec![Event::Ignore];
    };
    let mut out = Vec::new();
    let delta = v.pointer("/choices/0/delta");
    let text = delta
        .and_then(|d| d.get("content"))
        .and_then(Value::as_str)
        .or_else(|| v.pointer("/choices/0/text").and_then(Value::as_str));
    if let Some(t) = text.filter(|t| !t.is_empty()) {
        out.push(Event::Content(t.to_owned()));
    }
    if let Some(n) = v
        .pointer("/usage/completion_tokens")
        .and_then(Value::as_u64)
    {
        out.push(Event::Usage {
            completion_tokens: n,
        });
    }
    if out.is_empty() {
        out.push(Event::Ignore);
    }
    out
}

/// Prompt-side numbers from a chunk: `(prompt_tokens, cached_tokens)`.
/// `prompt_tokens` is the OpenAI `usage.prompt_tokens`; `cached_tokens` is
/// llama.cpp's `timings.cache_n` (prompt tokens reused from the slot cache).
pub fn parse_prompt_info(line: &str) -> (Option<u64>, Option<u64>) {
    let Some(data) = line.trim_end_matches(['\r', '\n']).strip_prefix("data:") else {
        return (None, None);
    };
    let Ok(v) = serde_json::from_str::<Value>(data.trim()) else {
        return (None, None);
    };
    (
        v.pointer("/usage/prompt_tokens").and_then(Value::as_u64),
        v.pointer("/timings/cache_n").and_then(Value::as_u64),
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn content_chunk() {
        let l = r#"data: {"choices":[{"delta":{"content":"hi"}}]}"#;
        assert_eq!(parse_line(l), vec![Event::Content("hi".into())]);
    }

    #[test]
    fn completion_style_text() {
        let l = r#"data: {"choices":[{"text":"yo"}]}"#;
        assert_eq!(parse_line(l), vec![Event::Content("yo".into())]);
    }

    #[test]
    fn usage_chunk() {
        let l = r#"data: {"choices":[],"usage":{"completion_tokens":17,"prompt_tokens":3}}"#;
        assert_eq!(
            parse_line(l),
            vec![Event::Usage {
                completion_tokens: 17
            }]
        );
    }

    #[test]
    fn done_and_noise() {
        assert_eq!(parse_line("data: [DONE]\r\n"), vec![Event::Done]);
        assert_eq!(parse_line(""), vec![Event::Ignore]);
        assert_eq!(parse_line(": keep-alive"), vec![Event::Ignore]);
        assert_eq!(parse_line("data: {bad"), vec![Event::Ignore]);
        let role = r#"data: {"choices":[{"delta":{"role":"assistant"}}]}"#;
        assert_eq!(parse_line(role), vec![Event::Ignore]);
        let empty = r#"data: {"choices":[{"delta":{"content":""}}]}"#;
        assert_eq!(parse_line(empty), vec![Event::Ignore]);
    }

    #[test]
    fn prompt_info() {
        let l = r#"data: {"choices":[],"usage":{"completion_tokens":2,"prompt_tokens":90},"timings":{"cache_n":64,"prompt_n":26}}"#;
        assert_eq!(parse_prompt_info(l), (Some(90), Some(64)));
        assert_eq!(parse_prompt_info("data: [DONE]"), (None, None));
        assert_eq!(parse_prompt_info(": x"), (None, None));
        let no_timings = r#"data: {"usage":{"prompt_tokens":5}}"#;
        assert_eq!(parse_prompt_info(no_timings), (Some(5), None));
    }
}
