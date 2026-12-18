use lfqlm_actions::Format;
use lfqlm_bench::client::{run_once, RequestConfig};
use lfqlm_bench::mock::{spawn, MockConfig};
use std::time::Duration;

fn cfg(url: String, fmt: Option<Format>) -> RequestConfig {
    RequestConfig {
        model: "m".into(),
        temperature: 0.0,
        action_format: fmt,
        timeout: Duration::from_secs(10),
        ..RequestConfig::new(&url, "p", 16)
    }
}

#[test]
fn measures_against_mock() {
    let srv = spawn("127.0.0.1:0", MockConfig::default()).unwrap();
    let out = run_once(&cfg(srv.base_url(), Some(Format::Line))).unwrap();
    assert_eq!(out.text, "click 42 left");
    let m = out.metrics;
    assert_eq!(m.completion_tokens, 5);
    assert!(m.tokens_from_usage);
    assert_eq!(m.action_ok, Some(true));
    // Mock waits 20 ms before the first token and 4 x 5 ms between the rest.
    assert!(m.ttft_ms >= 20.0, "ttft {}", m.ttft_ms);
    assert!(m.total_ms >= m.ttft_ms + 20.0, "total {}", m.total_ms);
    assert!(m.decode_tps().unwrap() > 0.0);
}

#[test]
fn falls_back_to_chunk_count_without_usage() {
    let srv = spawn(
        "127.0.0.1:0",
        MockConfig {
            send_usage: false,
            ..MockConfig::default()
        },
    )
    .unwrap();
    let out = run_once(&cfg(srv.base_url(), Some(Format::VerboseJson))).unwrap();
    assert_eq!(out.metrics.completion_tokens, 5);
    assert!(!out.metrics.tokens_from_usage);
    assert_eq!(out.metrics.action_ok, Some(false));
}

#[test]
fn connection_error_is_reported() {
    assert!(run_once(&cfg("http://127.0.0.1:1".into(), None)).is_err());
}

#[test]
fn http_error_status_is_reported() {
    let srv = spawn(
        "127.0.0.1:0",
        MockConfig {
            error_status: Some(503),
            ..MockConfig::default()
        },
    )
    .unwrap();
    let err = run_once(&cfg(srv.base_url(), None)).err().unwrap();
    assert!(err.contains("503"), "{err}");
}

#[test]
fn truncated_stream_is_an_error() {
    let srv = spawn(
        "127.0.0.1:0",
        MockConfig {
            truncate: true,
            ..MockConfig::default()
        },
    )
    .unwrap();
    let err = run_once(&cfg(srv.base_url(), None)).err().unwrap();
    assert!(err.contains("[DONE]"), "{err}");
}

#[test]
fn timeout_is_reported() {
    let srv = spawn(
        "127.0.0.1:0",
        MockConfig {
            first_token_delay: Duration::from_millis(1500),
            ..MockConfig::default()
        },
    )
    .unwrap();
    let mut c = cfg(srv.base_url(), None);
    c.timeout = Duration::from_millis(200);
    assert!(run_once(&c).is_err());
}

#[test]
fn usage_in_content_chunk_is_counted() {
    let srv = spawn(
        "127.0.0.1:0",
        MockConfig {
            usage_in_last_chunk: true,
            tokens: ["a", "b", "c"].map(String::from).to_vec(),
            ..MockConfig::default()
        },
    )
    .unwrap();
    let out = run_once(&cfg(srv.base_url(), None)).unwrap();
    assert_eq!(out.text, "abc");
    assert_eq!(out.metrics.completion_tokens, 3);
    assert!(out.metrics.tokens_from_usage);
}

#[test]
fn trace_replay_runs_both_passes_against_mock() {
    use lfqlm_bench::trace::{make_report, parse_trace, run_pass};
    let srv = spawn("127.0.0.1:0", MockConfig::default()).unwrap();
    let tr = parse_trace(r#"{"system":"s","turns":["a","b","c"]}"#).unwrap();
    let base = cfg(srv.base_url(), None);
    let (warm, replies) = run_pass(&base, &tr, true, None).unwrap();
    assert_eq!(warm.len(), 3);
    assert_eq!(replies, vec!["click 42 left"; 3]);
    let (cold, _) = run_pass(&base, &tr, false, Some(&replies)).unwrap();
    assert_eq!(cold.len(), 3);
    let r = make_report("mock", 16, warm, cold);
    assert!(r.ttft_speedup_mean.is_some());
}

#[test]
fn eval_runs_against_mock() {
    use lfqlm_bench::eval::{parse_tasks, run_eval};
    let srv = spawn("127.0.0.1:0", MockConfig::default()).unwrap();
    // the mock always answers `click 42 left`
    let tasks = parse_tasks(
        "{\"page\":\"[42] button\",\"task\":\"t\",\"expected\":\"click 42 left\"}\n\
         {\"page\":\"[1] button\",\"task\":\"u\",\"expected\":\"click 1 left\"}\n",
    )
    .unwrap();
    let r = run_eval(&cfg(srv.base_url(), None), Format::Line, &tasks, false);
    assert_eq!(r.tasks, 2);
    assert_eq!(r.valid_rate, 1.0);
    assert_eq!(r.exact_rate, 0.5);
    assert_eq!(r.by_verb["click"], (1, 2));
}
