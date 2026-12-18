//! Agent action types and three codecs: verbose JSON (OpenAI-style baseline),
//! compact JSON (short keys) and the line format (`click 42 left`).
//!
//! See `docs/research/action-format.md` for the measured token counts that
//! motivate the line format.

use serde_json::{json, Map, Value};
use std::fmt;

/// A single agent action.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Action {
    Click { id: u32, button: String },
    Type { id: u32, text: String },
    Navigate { url: String },
    Scroll { direction: String, amount: u32 },
    Key { name: String },
}

/// Parse failure with a short reason.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ParseError(pub String);

impl fmt::Display for ParseError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "parse error: {}", self.0)
    }
}

impl std::error::Error for ParseError {}

fn err<T>(msg: impl Into<String>) -> Result<T, ParseError> {
    Err(ParseError(msg.into()))
}

/// The three supported wire formats.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Format {
    VerboseJson,
    CompactJson,
    Line,
}

impl Format {
    pub const ALL: [Format; 3] = [Format::VerboseJson, Format::CompactJson, Format::Line];

    pub fn name(self) -> &'static str {
        match self {
            Format::VerboseJson => "verbose_json",
            Format::CompactJson => "compact_json",
            Format::Line => "line",
        }
    }
}

impl Action {
    pub fn verb(&self) -> &'static str {
        match self {
            Action::Click { .. } => "click",
            Action::Type { .. } => "type",
            Action::Navigate { .. } => "navigate",
            Action::Scroll { .. } => "scroll",
            Action::Key { .. } => "key",
        }
    }

    /// Encode in `format`. Only the line format can fail: it rejects values
    /// it cannot represent (see [`Action::to_line`]).
    pub fn encode(&self, format: Format) -> Result<String, ParseError> {
        match format {
            Format::VerboseJson => Ok(self.to_verbose_json()),
            Format::CompactJson => Ok(self.to_compact_json()),
            Format::Line => self.to_line(),
        }
    }

    pub fn decode(format: Format, s: &str) -> Result<Action, ParseError> {
        match format {
            Format::VerboseJson => Action::from_verbose_json(s),
            Format::CompactJson => Action::from_compact_json(s),
            Format::Line => Action::from_line(s),
        }
    }

    /// `{"action":"click","arguments":{"id":42,"button":"left"}}`
    pub fn to_verbose_json(&self) -> String {
        let args = match self {
            Action::Click { id, button } => json!({"id": id, "button": button}),
            Action::Type { id, text } => json!({"id": id, "text": text}),
            Action::Navigate { url } => json!({"url": url}),
            Action::Scroll { direction, amount } => {
                json!({"direction": direction, "amount": amount})
            }
            Action::Key { name } => json!({"name": name}),
        };
        json!({"action": self.verb(), "arguments": args}).to_string()
    }

    /// `{"a":"click","id":42,"b":"left"}`
    pub fn to_compact_json(&self) -> String {
        let mut m = Map::new();
        m.insert("a".into(), json!(self.verb()));
        match self {
            Action::Click { id, button } => {
                m.insert("id".into(), json!(id));
                m.insert("b".into(), json!(button));
            }
            Action::Type { id, text } => {
                m.insert("id".into(), json!(id));
                m.insert("t".into(), json!(text));
            }
            Action::Navigate { url } => {
                m.insert("u".into(), json!(url));
            }
            Action::Scroll { direction, amount } => {
                m.insert("d".into(), json!(direction));
                m.insert("n".into(), json!(amount));
            }
            Action::Key { name } => {
                m.insert("k".into(), json!(name));
            }
        }
        Value::Object(m).to_string()
    }

    /// `click 42 left`. Free text (type text, url) is last on the line, with
    /// backslash escapes for `\`, newline and carriage return so an action is
    /// always exactly one line.
    ///
    /// Single-word fields (button, direction, key name) are written as-is, so
    /// they must be non-empty and free of whitespace and control characters.
    /// A url must be non-empty. Values that break these rules return an error
    /// instead of producing a line that `from_line` would reject.
    pub fn to_line(&self) -> Result<String, ParseError> {
        Ok(match self {
            Action::Click { id, button } => format!("click {id} {}", check_word("button", button)?),
            Action::Type { id, text } => format!("type {id} {}", escape(text)),
            Action::Navigate { url } => {
                if url.is_empty() {
                    return err("navigate url must not be empty");
                }
                format!("navigate {}", escape(url))
            }
            Action::Scroll { direction, amount } => {
                format!("scroll {} {amount}", check_word("direction", direction)?)
            }
            Action::Key { name } => format!("key {}", check_word("key name", name)?),
        })
    }

    pub fn from_verbose_json(s: &str) -> Result<Action, ParseError> {
        let v: Value = serde_json::from_str(s).map_err(|e| ParseError(e.to_string()))?;
        let verb = v.get("action").and_then(Value::as_str);
        let args = v.get("arguments");
        match (verb, args) {
            (Some(verb), Some(args)) => Self::from_fields(
                verb,
                |k| args.get(k),
                ["id", "button", "text", "url", "direction", "amount", "name"],
            ),
            _ => err("missing action or arguments"),
        }
    }

    pub fn from_compact_json(s: &str) -> Result<Action, ParseError> {
        let v: Value = serde_json::from_str(s).map_err(|e| ParseError(e.to_string()))?;
        let verb = v.get("a").and_then(Value::as_str);
        match verb {
            Some(verb) => {
                Self::from_fields(verb, |k| v.get(k), ["id", "b", "t", "u", "d", "n", "k"])
            }
            None => err("missing a"),
        }
    }

    /// `keys` order: id, button, text, url, direction, amount, name.
    fn from_fields<'a>(
        verb: &str,
        get: impl Fn(&str) -> Option<&'a Value>,
        keys: [&str; 7],
    ) -> Result<Action, ParseError> {
        let num = |k: &str| -> Result<u32, ParseError> {
            get(k)
                .and_then(Value::as_u64)
                .and_then(|n| u32::try_from(n).ok())
                .ok_or_else(|| ParseError(format!("missing or invalid number {k}")))
        };
        let text = |k: &str| -> Result<String, ParseError> {
            get(k)
                .and_then(Value::as_str)
                .map(str::to_owned)
                .ok_or_else(|| ParseError(format!("missing or invalid string {k}")))
        };
        let [id, button, txt, url, direction, amount, name] = keys;
        match verb {
            "click" => Ok(Action::Click {
                id: num(id)?,
                button: text(button)?,
            }),
            "type" => Ok(Action::Type {
                id: num(id)?,
                text: text(txt)?,
            }),
            "navigate" => Ok(Action::Navigate { url: text(url)? }),
            "scroll" => Ok(Action::Scroll {
                direction: text(direction)?,
                amount: num(amount)?,
            }),
            "key" => Ok(Action::Key { name: text(name)? }),
            other => err(format!("unknown verb {other}")),
        }
    }

    pub fn from_line(s: &str) -> Result<Action, ParseError> {
        let s = s.strip_suffix('\n').unwrap_or(s);
        let s = s.strip_suffix('\r').unwrap_or(s);
        let (verb, rest) = s.split_once(' ').unwrap_or((s, ""));
        let word = |r: &str| -> Result<String, ParseError> {
            if r.is_empty() || r.contains(' ') {
                err(format!("expected one word, got {r:?}"))
            } else {
                Ok(r.to_owned())
            }
        };
        let uint = |r: &str| -> Result<u32, ParseError> {
            r.parse::<u32>()
                .map_err(|_| ParseError(format!("invalid number {r:?}")))
        };
        match verb {
            "click" => {
                let (id, button) = rest
                    .split_once(' ')
                    .ok_or_else(|| ParseError("click needs id and button".into()))?;
                Ok(Action::Click {
                    id: uint(id)?,
                    button: word(button)?,
                })
            }
            "type" => {
                let (id, text) = rest
                    .split_once(' ')
                    .ok_or_else(|| ParseError("type needs id and text".into()))?;
                Ok(Action::Type {
                    id: uint(id)?,
                    text: unescape(text)?,
                })
            }
            "navigate" => {
                if rest.is_empty() {
                    return err("navigate needs url");
                }
                Ok(Action::Navigate {
                    url: unescape(rest)?,
                })
            }
            "scroll" => {
                let (d, n) = rest
                    .split_once(' ')
                    .ok_or_else(|| ParseError("scroll needs direction and amount".into()))?;
                Ok(Action::Scroll {
                    direction: word(d)?,
                    amount: uint(n)?,
                })
            }
            "key" => Ok(Action::Key { name: word(rest)? }),
            other => err(format!("unknown verb {other:?}")),
        }
    }
}

fn check_word<'a>(field: &str, v: &'a str) -> Result<&'a str, ParseError> {
    if v.is_empty() || v.chars().any(|c| c.is_whitespace() || c.is_control()) {
        err(format!(
            "line format needs {field} to be one non-empty word without whitespace, got {v:?}"
        ))
    } else {
        Ok(v)
    }
}

fn escape(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for c in s.chars() {
        match c {
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            c => out.push(c),
        }
    }
    out
}

fn unescape(s: &str) -> Result<String, ParseError> {
    let mut out = String::with_capacity(s.len());
    let mut it = s.chars();
    while let Some(c) = it.next() {
        if c != '\\' {
            out.push(c);
            continue;
        }
        match it.next() {
            Some('\\') => out.push('\\'),
            Some('n') => out.push('\n'),
            Some('r') => out.push('\r'),
            other => return err(format!("bad escape {other:?}")),
        }
    }
    Ok(out)
}

/// Representative sample set used by tests and the `actions` benchmark.
pub fn samples() -> Vec<Action> {
    vec![
        Action::Click {
            id: 42,
            button: "left".into(),
        },
        Action::Type {
            id: 7,
            text: "hello world".into(),
        },
        Action::Navigate {
            url: "https://example.com/search?q=lightning+fast".into(),
        },
        Action::Scroll {
            direction: "down".into(),
            amount: 3,
        },
        Action::Key {
            name: "Enter".into(),
        },
    ]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn round_trip_all_formats() {
        for a in samples() {
            for f in Format::ALL {
                let s = a.encode(f).unwrap();
                assert_eq!(Action::decode(f, &s).unwrap(), a, "{} {s}", f.name());
            }
        }
    }

    #[test]
    fn line_matches_documented_examples() {
        assert_eq!(
            Action::Click {
                id: 42,
                button: "left".into()
            }
            .to_line()
            .unwrap(),
            "click 42 left"
        );
        assert_eq!(
            Action::Type {
                id: 7,
                text: "hello world".into()
            }
            .to_line()
            .unwrap(),
            "type 7 hello world"
        );
    }

    #[test]
    fn json_shapes() {
        let a = Action::Click {
            id: 42,
            button: "left".into(),
        };
        assert_eq!(
            a.to_verbose_json(),
            r#"{"action":"click","arguments":{"id":42,"button":"left"}}"#
        );
        assert_eq!(a.to_compact_json(), r#"{"a":"click","id":42,"b":"left"}"#);
    }

    #[test]
    fn special_characters_stay_on_one_line() {
        let a = Action::Type {
            id: 1,
            text: "a\\b\nc\r\n d  e".into(),
        };
        let line = a.to_line().unwrap();
        assert!(!line.contains('\n') && !line.contains('\r'));
        assert_eq!(Action::from_line(&line).unwrap(), a);
        let b = Action::Type {
            id: 1,
            text: "quote \" and unicode \u{e9}\u{1f600}".into(),
        };
        for f in Format::ALL {
            assert_eq!(Action::decode(f, &b.encode(f).unwrap()).unwrap(), b);
        }
    }

    #[test]
    fn line_rejects_unrepresentable_values_and_json_keeps_them() {
        let bad = [
            Action::Click {
                id: 1,
                button: "".into(),
            },
            Action::Key {
                name: "Page Down".into(),
            },
            Action::Scroll {
                direction: "up\n".into(),
                amount: 1,
            },
            Action::Navigate { url: "".into() },
        ];
        for a in bad {
            assert!(a.to_line().is_err(), "{a:?}");
            for f in [Format::VerboseJson, Format::CompactJson] {
                assert_eq!(Action::decode(f, &a.encode(f).unwrap()).unwrap(), a);
            }
        }
    }

    #[test]
    fn line_accepts_empty_type_text_and_round_trips() {
        let a = Action::Type {
            id: 3,
            text: "".into(),
        };
        assert_eq!(Action::from_line(&a.to_line().unwrap()).unwrap(), a);
    }

    #[test]
    fn line_tolerates_trailing_newline() {
        assert_eq!(
            Action::from_line("key Enter\n").unwrap(),
            Action::Key {
                name: "Enter".into()
            }
        );
    }

    #[test]
    fn rejects_bad_input() {
        for bad in [
            "",
            "dance 1",
            "click",
            "click x left",
            "click 1",
            "click 1 a b",
            "type 1",
            "scroll up",
            "scroll up x",
            "key",
            "navigate",
            "type 1 bad\\q",
            "type 1 trailing\\",
        ] {
            assert!(Action::from_line(bad).is_err(), "{bad:?}");
        }
        assert!(Action::from_verbose_json("{}").is_err());
        assert!(Action::from_verbose_json("not json").is_err());
        assert!(Action::from_compact_json(r#"{"a":"click","id":-1,"b":"left"}"#).is_err());
        assert!(Action::from_compact_json(r#"{"a":"zap"}"#).is_err());
    }

    #[test]
    fn line_is_smaller_than_json() {
        for a in samples() {
            assert!(a.to_line().unwrap().len() < a.to_compact_json().len());
            assert!(a.to_compact_json().len() < a.to_verbose_json().len());
        }
    }
}
