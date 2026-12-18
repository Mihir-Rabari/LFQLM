//! Minimal OpenAI-compatible mock streaming server on std TcpListener.
//! Used by tests and `lfqlm-bench mock` so the CLI can be exercised with no model.

use std::io::{BufRead, BufReader, Read, Write};
use std::net::{SocketAddr, TcpListener, TcpStream};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::thread;
use std::time::Duration;

#[derive(Debug, Clone)]
pub struct MockConfig {
    /// Delay before the first token (simulated prefill).
    pub first_token_delay: Duration,
    /// Delay between tokens (simulated decode).
    pub token_delay: Duration,
    /// Token pieces to stream, in order.
    pub tokens: Vec<String>,
    /// Send a final usage chunk.
    pub send_usage: bool,
    /// Answer with this HTTP status (and no stream) instead of 200.
    pub error_status: Option<u16>,
    /// Close the connection after the tokens, without usage or `[DONE]`.
    pub truncate: bool,
    /// Put the usage object in the last content chunk instead of its own chunk.
    pub usage_in_last_chunk: bool,
}

impl Default for MockConfig {
    fn default() -> Self {
        MockConfig {
            first_token_delay: Duration::from_millis(20),
            token_delay: Duration::from_millis(5),
            tokens: ["click", " ", "42", " ", "left"].map(String::from).to_vec(),
            send_usage: true,
            error_status: None,
            truncate: false,
            usage_in_last_chunk: false,
        }
    }
}

pub struct MockServer {
    pub addr: SocketAddr,
    stop: Arc<AtomicBool>,
}

impl MockServer {
    pub fn base_url(&self) -> String {
        format!("http://{}", self.addr)
    }
}

impl Drop for MockServer {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::SeqCst);
        // Wake the accept loop.
        let _ = TcpStream::connect(self.addr);
    }
}

/// Bind `addr` (use port 0 for an ephemeral port) and serve in a background thread.
pub fn spawn(addr: &str, cfg: MockConfig) -> std::io::Result<MockServer> {
    let listener = TcpListener::bind(addr)?;
    let addr = listener.local_addr()?;
    let stop = Arc::new(AtomicBool::new(false));
    let stop2 = stop.clone();
    thread::spawn(move || {
        for conn in listener.incoming() {
            if stop2.load(Ordering::SeqCst) {
                break;
            }
            if let Ok(conn) = conn {
                let cfg = cfg.clone();
                thread::spawn(move || {
                    let _ = handle(conn, &cfg);
                });
            }
        }
    });
    Ok(MockServer { addr, stop })
}

fn handle(mut conn: TcpStream, cfg: &MockConfig) -> std::io::Result<()> {
    let mut reader = BufReader::new(conn.try_clone()?);
    let mut len = 0usize;
    let mut first = String::new();
    reader.read_line(&mut first)?;
    loop {
        let mut h = String::new();
        reader.read_line(&mut h)?;
        if h.trim().is_empty() {
            break;
        }
        if let Some(v) = h.to_ascii_lowercase().strip_prefix("content-length:") {
            len = v.trim().parse().unwrap_or(0);
        }
    }
    let mut body = vec![0u8; len];
    reader.read_exact(&mut body)?;
    if !first.starts_with("POST /v1/chat/completions") {
        conn.write_all(
            b"HTTP/1.1 404 Not Found\r\nContent-Length: 0\r\nConnection: close\r\n\r\n",
        )?;
        return Ok(());
    }
    if let Some(code) = cfg.error_status {
        write!(
            conn,
            "HTTP/1.1 {code} Error\r\nContent-Length: 0\r\nConnection: close\r\n\r\n"
        )?;
        return Ok(());
    }
    conn.write_all(
        b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nConnection: close\r\n\r\n",
    )?;
    thread::sleep(cfg.first_token_delay);
    for (i, t) in cfg.tokens.iter().enumerate() {
        if i > 0 {
            thread::sleep(cfg.token_delay);
        }
        let mut chunk = serde_json::json!({"choices": [{"delta": {"content": t}}]});
        if cfg.usage_in_last_chunk && i + 1 == cfg.tokens.len() {
            chunk["usage"] = serde_json::json!({"completion_tokens": cfg.tokens.len()});
        }
        write!(conn, "data: {chunk}\n\n")?;
        conn.flush()?;
    }
    if cfg.truncate {
        return Ok(());
    }
    if cfg.send_usage && !cfg.usage_in_last_chunk {
        let u =
            serde_json::json!({"choices": [], "usage": {"completion_tokens": cfg.tokens.len()}});
        write!(conn, "data: {u}\n\n")?;
    }
    write!(conn, "data: [DONE]\n\n")?;
    conn.flush()
}
