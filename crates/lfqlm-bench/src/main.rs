use clap::{Parser, Subcommand, ValueEnum};
use lfqlm_actions::Format;
use lfqlm_bench::actions_bench;
use lfqlm_bench::client::{run_once, RequestConfig};
use lfqlm_bench::metrics::summarize;
use lfqlm_bench::mock::{self, MockConfig};
use lfqlm_bench::report::{to_markdown, Report};
use std::time::Duration;

#[derive(Parser)]
#[command(
    name = "lfqlm-bench",
    version,
    about = "Benchmark OpenAI-compatible streaming servers (llama.cpp, vLLM) and action formats"
)]
struct Cli {
    #[command(subcommand)]
    cmd: Cmd,
}

#[derive(Clone, Copy, ValueEnum)]
enum Out {
    Markdown,
    Json,
}

#[derive(Clone, Copy, ValueEnum)]
enum ActionFmt {
    VerboseJson,
    CompactJson,
    Line,
}

impl From<ActionFmt> for Format {
    fn from(a: ActionFmt) -> Format {
        match a {
            ActionFmt::VerboseJson => Format::VerboseJson,
            ActionFmt::CompactJson => Format::CompactJson,
            ActionFmt::Line => Format::Line,
        }
    }
}

#[derive(Subcommand)]
enum Cmd {
    /// Stream chat completions from a server and report TTFT, tokens/s and latency percentiles.
    Run {
        /// Server base URL, e.g. http://127.0.0.1:8080. Plain http only (no TLS support).
        #[arg(long, default_value = "http://127.0.0.1:8080")]
        url: String,
        #[arg(long, default_value = "default")]
        model: String,
        #[arg(long, default_value = "Write a short paragraph about fast inference.")]
        prompt: String,
        #[arg(long, default_value_t = 128)]
        max_tokens: u32,
        #[arg(long, default_value_t = 0.0)]
        temperature: f64,
        /// Measured runs.
        #[arg(short = 'n', long, default_value_t = 10)]
        runs: usize,
        /// Unmeasured warmup runs.
        #[arg(long, default_value_t = 1)]
        warmup: usize,
        /// Action mode: prompt asks for one action and the output must parse in this format.
        #[arg(long, value_enum)]
        action_format: Option<ActionFmt>,
        #[arg(long, default_value_t = 120)]
        timeout_s: u64,
        #[arg(long, value_enum, default_value_t = Out::Markdown)]
        output: Out,
    },
    /// Compare byte size and parse speed of verbose JSON, compact JSON and line formats.
    Actions {
        #[arg(long, default_value_t = 200_000)]
        iters: u32,
        #[arg(long, value_enum, default_value_t = Out::Markdown)]
        output: Out,
    },
    /// Serve a fake streaming server for testing the benchmark without a model.
    Mock {
        #[arg(long, default_value = "127.0.0.1:8099")]
        listen: String,
        #[arg(long, default_value_t = 20)]
        first_token_ms: u64,
        #[arg(long, default_value_t = 5)]
        token_ms: u64,
    },
}

fn action_prompt(f: Format) -> String {
    let shape = match f {
        Format::VerboseJson => r#"{"action":"click","arguments":{"id":42,"button":"left"}}"#,
        Format::CompactJson => r#"{"a":"click","id":42,"b":"left"}"#,
        Format::Line => "click 42 left",
    };
    format!(
        "You control a browser. Reply with exactly one action and nothing else, in this exact format, for example: {shape}\nTask: click element 17 with the left mouse button."
    )
}

fn main() {
    let cli = Cli::parse();
    match cli.cmd {
        Cmd::Run {
            url,
            model,
            prompt,
            max_tokens,
            temperature,
            runs,
            warmup,
            action_format,
            timeout_s,
            output,
        } => {
            let fmt: Option<Format> = action_format.map(Into::into);
            let prompt = fmt.map(action_prompt).unwrap_or(prompt);
            let cfg = RequestConfig {
                base_url: url.clone(),
                model: model.clone(),
                prompt: prompt.clone(),
                max_tokens,
                temperature,
                action_format: fmt,
                timeout: Duration::from_secs(timeout_s),
            };
            for _ in 0..warmup {
                if let Err(e) = run_once(&cfg) {
                    eprintln!("warmup failed: {e}");
                }
            }
            let mut ok = Vec::new();
            let mut errors = 0;
            for i in 0..runs {
                match run_once(&cfg) {
                    Ok(r) => {
                        if i == 0 {
                            eprintln!("sample output: {:?}", r.text);
                        }
                        ok.push(r.metrics)
                    }
                    Err(e) => {
                        errors += 1;
                        eprintln!("run {i} failed: {e}");
                    }
                }
            }
            let report = Report {
                target: url,
                model,
                prompt,
                max_tokens,
                warmup,
                summary: summarize(&ok),
                errors,
            };
            match output {
                Out::Markdown => print!("{}", to_markdown(&report)),
                Out::Json => println!(
                    "{}",
                    serde_json::to_string_pretty(&report).expect("serialize")
                ),
            }
            if ok.is_empty() {
                std::process::exit(1);
            }
        }
        Cmd::Actions { iters, output } => {
            let res = actions_bench::run(iters);
            match output {
                Out::Json => println!("{}", serde_json::to_string_pretty(&res).expect("serialize")),
                Out::Markdown => {
                    println!("| Format | mean bytes | vs verbose | decode ns/action | encode ns/action |\n|---|---|---|---|---|");
                    for r in res {
                        println!(
                            "| {} | {:.1} | {:.2}x | {:.0} | {:.0} |",
                            r.format,
                            r.mean_bytes,
                            r.bytes_vs_verbose,
                            r.decode_ns_per_action,
                            r.encode_ns_per_action
                        );
                    }
                }
            }
        }
        Cmd::Mock {
            listen,
            first_token_ms,
            token_ms,
        } => {
            let cfg = MockConfig {
                first_token_delay: Duration::from_millis(first_token_ms),
                token_delay: Duration::from_millis(token_ms),
                ..MockConfig::default()
            };
            let server = mock::spawn(&listen, cfg).expect("bind");
            eprintln!("mock server on {}", server.base_url());
            loop {
                std::thread::sleep(Duration::from_secs(3600));
            }
        }
    }
}
