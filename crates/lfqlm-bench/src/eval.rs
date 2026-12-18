//! Action accuracy eval (E3, E6): the same tasks and few-shot examples for
//! every action format, scored by exact match against the expected action.
//!
//! The eval file is JSON Lines, one task per line:
//! `{"page": "[1] button Go", "task": "Press go.", "expected": "click 1 left"}`.
//! `expected` is written in the line format and decoded with
//! `Action::from_line`, so the comparison is on parsed actions, not strings.

use crate::client::{run_once, RequestConfig};
use crate::metrics::{stat, Stat};
use lfqlm_actions::{Action, Format};
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Deserialize)]
pub struct EvalTask {
    pub page: String,
    pub task: String,
    pub expected: String,
}

pub fn parse_tasks(s: &str) -> Result<Vec<(EvalTask, Action)>, String> {
    let mut out = Vec::new();
    for (i, line) in s.lines().enumerate() {
        if line.trim().is_empty() {
            continue;
        }
        let t: EvalTask =
            serde_json::from_str(line).map_err(|e| format!("line {}: bad JSON: {e}", i + 1))?;
        let a = Action::from_line(&t.expected)
            .map_err(|e| format!("line {}: bad expected action: {e}", i + 1))?;
        out.push((t, a));
    }
    if out.is_empty() {
        return Err("eval file has no tasks".into());
    }
    Ok(out)
}

fn user_message(page: &str, task: &str) -> String {
    format!("Page elements:\n{page}\nTask: {task}")
}

/// Few-shot examples. None of these appear in `eval/actions.jsonl`.
fn few_shot() -> Vec<(&'static str, &'static str, Action)> {
    vec![
        (
            "[1] link About\n[2] button Subscribe\n[3] input Name",
            "Subscribe to the newsletter.",
            Action::Click {
                id: 2,
                button: "left".into(),
            },
        ),
        (
            "[7] input Username\n[8] input Password\n[9] button Enter",
            "Type the username bob99.",
            Action::Type {
                id: 7,
                text: "bob99".into(),
            },
        ),
        (
            "[1] input Address bar\n[2] button Go",
            "Open https://www.rust-lang.org/learn.",
            Action::Navigate {
                url: "https://www.rust-lang.org/learn".into(),
            },
        ),
        (
            "[5] article Long story\n[6] link Comments",
            "Scroll down by 7.",
            Action::Scroll {
                direction: "down".into(),
                amount: 7,
            },
        ),
        (
            "[4] dialog Cookie notice\n[5] button Accept",
            "Press the Space key.",
            Action::Key {
                name: "Space".into(),
            },
        ),
        (
            "[11] image Banner\n[12] link Shop",
            "Open the Shop link with the right mouse button.",
            Action::Click {
                id: 12,
                button: "right".into(),
            },
        ),
    ]
}

fn system_prompt(f: Format) -> String {
    let spec = match f {
        Format::Line => "click <id> <button>   (button: left, right or middle)\ntype <id> <text>\nnavigate <url>\nscroll <direction> <amount>   (direction: up, down, left or right)\nkey <name>",
        Format::CompactJson => "{\"a\":\"click\",\"id\":<id>,\"b\":\"<button>\"}   (button: left, right or middle)\n{\"a\":\"type\",\"id\":<id>,\"t\":\"<text>\"}\n{\"a\":\"navigate\",\"u\":\"<url>\"}\n{\"a\":\"scroll\",\"d\":\"<direction>\",\"n\":<amount>}   (direction: up, down, left or right)\n{\"a\":\"key\",\"k\":\"<name>\"}",
        Format::VerboseJson => "{\"action\":\"click\",\"arguments\":{\"id\":<id>,\"button\":\"<button>\"}}   (button: left, right or middle)\n{\"action\":\"type\",\"arguments\":{\"id\":<id>,\"text\":\"<text>\"}}\n{\"action\":\"navigate\",\"arguments\":{\"url\":\"<url>\"}}\n{\"action\":\"scroll\",\"arguments\":{\"direction\":\"<direction>\",\"amount\":<amount>}}   (direction: up, down, left or right)\n{\"action\":\"key\",\"arguments\":{\"name\":\"<name>\"}}",
    };
    format!(
        "You control a web browser. Given the page elements and a task, reply with exactly one action and nothing else. The available actions are:\n{spec}"
    )
}

/// Chat messages for one task: system prompt, few-shot turns, then the task.
pub fn build_messages(f: Format, page: &str, task: &str) -> Vec<(String, String)> {
    let mut m = vec![("system".to_string(), system_prompt(f))];
    for (p, t, a) in few_shot() {
        m.push(("user".into(), user_message(p, t)));
        m.push((
            "assistant".into(),
            a.encode(f)
                .expect("few-shot examples are line-representable"),
        ));
    }
    m.push(("user".into(), user_message(page, task)));
    m
}

#[derive(Debug, Clone, Serialize)]
pub struct TaskResult {
    pub task: String,
    pub expected: String,
    pub output: String,
    pub valid: bool,
    pub exact: bool,
    pub completion_tokens: u64,
    pub ttft_ms: f64,
    pub total_ms: f64,
}

/// A request failure counts as an invalid, inexact output with empty text.
#[derive(Debug, Serialize)]
pub struct EvalReport {
    pub target: String,
    pub format: &'static str,
    pub grammar: bool,
    pub tasks: usize,
    pub request_errors: usize,
    pub valid_rate: f64,
    pub exact_rate: f64,
    pub completion_tokens: Option<Stat>,
    pub total_ms: Option<Stat>,
    pub ttft_ms: Option<Stat>,
    /// Exact matches per verb: verb -> (correct, total).
    pub by_verb: std::collections::BTreeMap<String, (usize, usize)>,
    pub results: Vec<TaskResult>,
}

/// Score decoded output against the expected action.
pub fn score(f: Format, output: &str, expected: &Action) -> (bool, bool) {
    match Action::decode(f, output.trim()) {
        Ok(a) => (true, &a == expected),
        Err(_) => (false, false),
    }
}

pub fn run_eval(
    base: &RequestConfig,
    f: Format,
    tasks: &[(EvalTask, Action)],
    warmup: bool,
) -> EvalReport {
    let mut results = Vec::new();
    let mut errors = 0;
    let mut by_verb = std::collections::BTreeMap::new();
    for (i, (t, exp)) in tasks.iter().enumerate() {
        let mut cfg = base.clone();
        cfg.messages = Some(build_messages(f, &t.page, &t.task));
        if warmup && i == 0 {
            // First request loads the few-shot prefix; not measured.
            let _ = run_once(&cfg);
        }
        let e = by_verb.entry(exp.verb().to_string()).or_insert((0, 0));
        e.1 += 1;
        match run_once(&cfg) {
            Ok(o) => {
                let (valid, exact) = score(f, &o.text, exp);
                if exact {
                    e.0 += 1;
                }
                results.push(TaskResult {
                    task: t.task.clone(),
                    expected: exp.encode(f).unwrap_or_default(),
                    output: o.text.trim().to_string(),
                    valid,
                    exact,
                    completion_tokens: o.metrics.completion_tokens,
                    ttft_ms: o.metrics.ttft_ms,
                    total_ms: o.metrics.total_ms,
                });
            }
            Err(err) => {
                eprintln!("task {i} failed: {err}");
                errors += 1;
            }
        }
    }
    let n = tasks.len() as f64;
    let valid = results.iter().filter(|r| r.valid).count() as f64;
    let exact = results.iter().filter(|r| r.exact).count() as f64;
    let col = |g: fn(&TaskResult) -> f64| -> Vec<f64> { results.iter().map(g).collect() };
    EvalReport {
        target: base.base_url.clone(),
        format: f.name(),
        grammar: base.grammar.is_some(),
        tasks: tasks.len(),
        request_errors: errors,
        valid_rate: valid / n,
        exact_rate: exact / n,
        completion_tokens: stat(&col(|r| r.completion_tokens as f64)),
        total_ms: stat(&col(|r| r.total_ms)),
        ttft_ms: stat(&col(|r| r.ttft_ms)),
        by_verb,
        results,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const FILE: &str = include_str!("../../../eval/actions.jsonl");

    #[test]
    fn shipped_eval_set_parses_and_is_varied() {
        let tasks = parse_tasks(FILE).unwrap();
        assert!(tasks.len() >= 30, "{}", tasks.len());
        for verb in ["click", "type", "navigate", "scroll", "key"] {
            assert!(tasks.iter().any(|(_, a)| a.verb() == verb), "{verb}");
        }
        // no task text duplicated, and no few-shot overlap
        let mut seen = std::collections::HashSet::new();
        for (t, _) in &tasks {
            assert!(seen.insert((t.page.clone(), t.task.clone())));
            for (p, ft, _) in few_shot() {
                assert!(!(t.page == p && t.task == ft));
            }
        }
    }

    #[test]
    fn shipped_grammar_covers_every_verb() {
        let g = include_str!("../../../grammars/line.gbnf");
        for verb in ["click ", "type ", "navigate ", "scroll ", "key "] {
            assert!(g.contains(&format!("\"{verb}\"")), "{verb}");
        }
        assert!(g.lines().any(|l| l.starts_with("root")));
    }

    #[test]
    fn parse_rejects_bad_lines() {
        assert!(parse_tasks("").is_err());
        assert!(parse_tasks("not json").is_err());
        assert!(parse_tasks(r#"{"page":"p","task":"t","expected":"bogus 1"}"#).is_err());
    }

    #[test]
    fn messages_have_same_examples_in_every_format() {
        for f in Format::ALL {
            let m = build_messages(f, "[1] x", "do it");
            assert_eq!(m.len(), 1 + 2 * few_shot().len() + 1);
            assert_eq!(m[0].0, "system");
            assert!(m.last().unwrap().1.contains("Task: do it"));
            // every assistant example decodes in its own format
            for (role, text) in &m {
                if role == "assistant" {
                    assert!(Action::decode(f, text).is_ok(), "{} {text}", f.name());
                }
            }
        }
    }

    #[test]
    fn scoring_is_on_parsed_actions() {
        let exp = Action::Click {
            id: 3,
            button: "left".into(),
        };
        // different whitespace and key order in JSON still match
        let out = r#" {"a":"click","b":"left","id":3} "#;
        assert_eq!(score(Format::CompactJson, out, &exp), (true, true));
        assert_eq!(score(Format::Line, "click 4 left", &exp), (true, false));
        assert_eq!(score(Format::Line, "I will click 3", &exp), (false, false));
    }
}
