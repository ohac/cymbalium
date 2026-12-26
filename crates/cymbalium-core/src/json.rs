//! Minimal, strict RFC 8259 JSON parser for manifests, presets, configs, and event files.
//!
//! Zero external crate dependencies, zero `unsafe`, bounded input size, bounded recursion depth,
//! strict duplicate-key rejection, and finite numeric validation.

use std::collections::BTreeMap;

use crate::error::{CymbaliumError, Result};

/// Maximum JSON nesting depth allowed before rejecting input.
pub const MAX_DEPTH: usize = 64;
/// Maximum JSON input length in bytes (16 MiB safety cap).
pub const MAX_JSON_INPUT_BYTES: usize = 16 * 1024 * 1024;

/// Parsed JSON value.
#[derive(Debug, Clone, PartialEq)]
pub enum JsonValue {
    Null,
    Bool(bool),
    Number(f64),
    String(String),
    Array(Vec<JsonValue>),
    Object(BTreeMap<String, JsonValue>),
}

impl JsonValue {
    pub fn as_object(&self) -> Option<&BTreeMap<String, JsonValue>> {
        match self {
            Self::Object(map) => Some(map),
            _ => None,
        }
    }

    pub fn as_array(&self) -> Option<&[JsonValue]> {
        match self {
            Self::Array(arr) => Some(arr),
            _ => None,
        }
    }

    pub fn as_str(&self) -> Option<&str> {
        match self {
            Self::String(s) => Some(s.as_str()),
            _ => None,
        }
    }

    pub fn as_f64(&self) -> Option<f64> {
        match self {
            Self::Number(x) if x.is_finite() => Some(*x),
            _ => None,
        }
    }

    pub fn as_u64(&self) -> Option<u64> {
        match self {
            Self::Number(x)
                if x.is_finite() && *x >= 0.0 && *x <= (u64::MAX as f64) && x.fract() == 0.0 =>
            {
                Some(*x as u64)
            }
            _ => None,
        }
    }

    pub fn as_bool(&self) -> Option<bool> {
        match self {
            Self::Bool(b) => Some(*b),
            _ => None,
        }
    }

    pub fn get(&self, key: &str) -> Option<&JsonValue> {
        self.as_object()?.get(key)
    }

    pub fn req_str(&self, key: &str) -> Result<String> {
        self.get(key)
            .and_then(Self::as_str)
            .map(ToOwned::to_owned)
            .ok_or_else(|| CymbaliumError::Json(format!("missing or invalid string field '{key}'")))
    }

    pub fn req_f64(&self, key: &str) -> Result<f64> {
        self.get(key)
            .and_then(Self::as_f64)
            .ok_or_else(|| CymbaliumError::Json(format!("missing or invalid number field '{key}'")))
    }

    pub fn req_u64(&self, key: &str) -> Result<u64> {
        self.get(key).and_then(Self::as_u64).ok_or_else(|| {
            CymbaliumError::Json(format!("missing or invalid unsigned integer field '{key}'"))
        })
    }

    pub fn req_obj(&self, key: &str) -> Result<&JsonValue> {
        let v = self
            .get(key)
            .ok_or_else(|| CymbaliumError::Json(format!("missing object field '{key}'")))?;
        if v.as_object().is_some() {
            Ok(v)
        } else {
            Err(CymbaliumError::Json(format!(
                "field '{key}' is not an object"
            )))
        }
    }

    pub fn opt_f64(&self, key: &str) -> Result<Option<f64>> {
        match self.get(key) {
            None | Some(Self::Null) => Ok(None),
            Some(v) => v.as_f64().map(Some).ok_or_else(|| {
                CymbaliumError::Json(format!("field '{key}' must be a finite number"))
            }),
        }
    }

    pub fn opt_u64(&self, key: &str) -> Result<Option<u64>> {
        match self.get(key) {
            None | Some(Self::Null) => Ok(None),
            Some(v) => v.as_u64().map(Some).ok_or_else(|| {
                CymbaliumError::Json(format!("field '{key}' must be an unsigned integer"))
            }),
        }
    }

    pub fn opt_bool(&self, key: &str) -> Result<Option<bool>> {
        match self.get(key) {
            None | Some(Self::Null) => Ok(None),
            Some(v) => v
                .as_bool()
                .map(Some)
                .ok_or_else(|| CymbaliumError::Json(format!("field '{key}' must be a boolean"))),
        }
    }

    pub fn opt_str(&self, key: &str) -> Result<Option<&str>> {
        match self.get(key) {
            None | Some(Self::Null) => Ok(None),
            Some(v) => v
                .as_str()
                .map(Some)
                .ok_or_else(|| CymbaliumError::Json(format!("field '{key}' must be a string"))),
        }
    }
}

/// Parse a JSON document from a UTF-8 string with strict size, depth, and duplicate-key checks.
pub fn parse_json(input: &str) -> Result<JsonValue> {
    parse_json_with_max_bytes(input, MAX_JSON_INPUT_BYTES)
}

/// Parse a JSON document with a caller-specified maximum input size in bytes.
pub fn parse_json_with_max_bytes(input: &str, max_bytes: usize) -> Result<JsonValue> {
    if input.len() > max_bytes {
        return Err(CymbaliumError::Json(format!(
            "JSON input size {} bytes exceeds safety limit {} bytes",
            input.len(),
            max_bytes
        )));
    }
    let mut parser = Parser::new(input);
    let val = parser.parse_value(0)?;
    parser.skip_ws();
    if !parser.is_eof() {
        return Err(CymbaliumError::Json(format!(
            "unexpected trailing token at byte {}",
            parser.pos
        )));
    }
    Ok(val)
}

struct Parser<'a> {
    bytes: &'a [u8],
    src: &'a str,
    pos: usize,
}

impl<'a> Parser<'a> {
    fn new(src: &'a str) -> Self {
        Self {
            bytes: src.as_bytes(),
            src,
            pos: 0,
        }
    }

    fn is_eof(&self) -> bool {
        self.pos >= self.bytes.len()
    }

    fn peek(&self) -> Option<u8> {
        self.bytes.get(self.pos).copied()
    }

    fn skip_ws(&mut self) {
        while let Some(b) = self.peek() {
            if matches!(b, b' ' | b'\t' | b'\r' | b'\n') {
                self.pos += 1;
            } else {
                break;
            }
        }
    }

    fn parse_value(&mut self, depth: usize) -> Result<JsonValue> {
        if depth > MAX_DEPTH {
            return Err(CymbaliumError::Json(
                "maximum JSON nesting depth exceeded".into(),
            ));
        }
        self.skip_ws();
        let b = self
            .peek()
            .ok_or_else(|| CymbaliumError::Json("unexpected end of JSON input".into()))?;
        match b {
            b'{' => self.parse_object(depth + 1),
            b'[' => self.parse_array(depth + 1),
            b'"' => self.parse_string().map(JsonValue::String),
            b't' => self.parse_literal(b"true", JsonValue::Bool(true)),
            b'f' => self.parse_literal(b"false", JsonValue::Bool(false)),
            b'n' => self.parse_literal(b"null", JsonValue::Null),
            b'-' | b'0'..=b'9' => self.parse_number(),
            _ => Err(CymbaliumError::Json(format!(
                "unexpected byte '{}' at offset {}",
                b as char, self.pos
            ))),
        }
    }

    fn parse_literal(&mut self, lit: &[u8], val: JsonValue) -> Result<JsonValue> {
        if self.bytes.get(self.pos..self.pos + lit.len()) == Some(lit) {
            self.pos += lit.len();
            Ok(val)
        } else {
            Err(CymbaliumError::Json(format!(
                "invalid literal at byte {}",
                self.pos
            )))
        }
    }

    fn parse_object(&mut self, depth: usize) -> Result<JsonValue> {
        self.pos += 1; // '{'
        let mut map = BTreeMap::new();
        self.skip_ws();
        if self.peek() == Some(b'}') {
            self.pos += 1;
            return Ok(JsonValue::Object(map));
        }
        loop {
            self.skip_ws();
            if self.peek() != Some(b'"') {
                return Err(CymbaliumError::Json(format!(
                    "expected object key string at byte {}",
                    self.pos
                )));
            }
            let key = self.parse_string()?;
            if map.contains_key(&key) {
                return Err(CymbaliumError::Json(format!(
                    "duplicate object key '{key}'"
                )));
            }
            self.skip_ws();
            if self.peek() != Some(b':') {
                return Err(CymbaliumError::Json(format!(
                    "expected ':' after key at byte {}",
                    self.pos
                )));
            }
            self.pos += 1;
            let val = self.parse_value(depth)?;
            map.insert(key, val);
            self.skip_ws();
            match self.peek() {
                Some(b',') => self.pos += 1,
                Some(b'}') => {
                    self.pos += 1;
                    break;
                }
                _ => {
                    return Err(CymbaliumError::Json(format!(
                        "expected ',' or '}}' at byte {}",
                        self.pos
                    )));
                }
            }
        }
        Ok(JsonValue::Object(map))
    }

    fn parse_array(&mut self, depth: usize) -> Result<JsonValue> {
        self.pos += 1; // '['
        let mut arr = Vec::new();
        self.skip_ws();
        if self.peek() == Some(b']') {
            self.pos += 1;
            return Ok(JsonValue::Array(arr));
        }
        loop {
            arr.push(self.parse_value(depth)?);
            self.skip_ws();
            match self.peek() {
                Some(b',') => self.pos += 1,
                Some(b']') => {
                    self.pos += 1;
                    break;
                }
                _ => {
                    return Err(CymbaliumError::Json(format!(
                        "expected ',' or ']' at byte {}",
                        self.pos
                    )));
                }
            }
        }
        Ok(JsonValue::Array(arr))
    }

    fn parse_string(&mut self) -> Result<String> {
        self.pos += 1; // opening '"'
        let mut out = String::new();
        while self.pos < self.bytes.len() {
            let b = self.bytes[self.pos];
            if b == b'"' {
                self.pos += 1;
                return Ok(out);
            }
            if b == b'\\' {
                self.pos += 1;
                let esc = self.peek().ok_or_else(|| {
                    CymbaliumError::Json("unterminated escape sequence in string".into())
                })?;
                self.pos += 1;
                match esc {
                    b'"' => out.push('"'),
                    b'\\' => out.push('\\'),
                    b'/' => out.push('/'),
                    b'b' => out.push('\u{0008}'),
                    b'f' => out.push('\u{000C}'),
                    b'n' => out.push('\n'),
                    b'r' => out.push('\r'),
                    b't' => out.push('\t'),
                    b'u' => {
                        let code = self.parse_hex4()?;
                        if (0xD800..=0xDBFF).contains(&code) {
                            if self.bytes.get(self.pos..self.pos + 2) != Some(b"\\u") {
                                return Err(CymbaliumError::Json(
                                    "unpaired UTF-16 high surrogate".into(),
                                ));
                            }
                            self.pos += 2;
                            let low = self.parse_hex4()?;
                            if !(0xDC00..=0xDFFF).contains(&low) {
                                return Err(CymbaliumError::Json(
                                    "invalid UTF-16 low surrogate".into(),
                                ));
                            }
                            let combined =
                                0x10000 + (((code as u32 - 0xD800) << 10) | (low as u32 - 0xDC00));
                            let ch = char::from_u32(combined).ok_or_else(|| {
                                CymbaliumError::Json("invalid Unicode scalar".into())
                            })?;
                            out.push(ch);
                        } else {
                            let ch = char::from_u32(code as u32).ok_or_else(|| {
                                CymbaliumError::Json("invalid Unicode code point".into())
                            })?;
                            out.push(ch);
                        }
                    }
                    _ => {
                        return Err(CymbaliumError::Json(format!(
                            "invalid escape '\\{}' at byte {}",
                            esc as char, self.pos
                        )));
                    }
                }
            } else if b < 0x20 {
                return Err(CymbaliumError::Json(format!(
                    "unescaped control character in string at byte {}",
                    self.pos
                )));
            } else {
                let rest = &self.src[self.pos..];
                let ch = rest
                    .chars()
                    .next()
                    .ok_or_else(|| CymbaliumError::Json("unexpected EOF in string".into()))?;
                out.push(ch);
                self.pos += ch.len_utf8();
            }
        }
        Err(CymbaliumError::Json("unterminated string".into()))
    }

    fn parse_hex4(&mut self) -> Result<u16> {
        let slice = self
            .src
            .get(self.pos..self.pos + 4)
            .ok_or_else(|| CymbaliumError::Json("truncated \\uXXXX escape".into()))?;
        self.pos += 4;
        u16::from_str_radix(slice, 16)
            .map_err(|_| CymbaliumError::Json(format!("invalid hex escape '\\u{slice}'")))
    }

    fn parse_number(&mut self) -> Result<JsonValue> {
        let start = self.pos;
        if self.peek() == Some(b'-') {
            self.pos += 1;
        }
        match self.peek() {
            Some(b'0') => self.pos += 1,
            Some(b'1'..=b'9') => {
                while matches!(self.peek(), Some(b'0'..=b'9')) {
                    self.pos += 1;
                }
            }
            _ => {
                return Err(CymbaliumError::Json(format!(
                    "invalid number at byte {start}"
                )));
            }
        }
        if self.peek() == Some(b'.') {
            self.pos += 1;
            if !matches!(self.peek(), Some(b'0'..=b'9')) {
                return Err(CymbaliumError::Json(format!(
                    "expected digit after decimal point at byte {}",
                    self.pos
                )));
            }
            while matches!(self.peek(), Some(b'0'..=b'9')) {
                self.pos += 1;
            }
        }
        if matches!(self.peek(), Some(b'e' | b'E')) {
            self.pos += 1;
            if matches!(self.peek(), Some(b'+' | b'-')) {
                self.pos += 1;
            }
            if !matches!(self.peek(), Some(b'0'..=b'9')) {
                return Err(CymbaliumError::Json(format!(
                    "expected digit in exponent at byte {}",
                    self.pos
                )));
            }
            while matches!(self.peek(), Some(b'0'..=b'9')) {
                self.pos += 1;
            }
        }
        let num_str = &self.src[start..self.pos];
        let val: f64 = num_str
            .parse()
            .map_err(|_| CymbaliumError::Json(format!("invalid float '{num_str}'")))?;
        if !val.is_finite() {
            return Err(CymbaliumError::Json(format!(
                "non-finite float '{num_str}'"
            )));
        }
        Ok(JsonValue::Number(val))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_nested_json_with_unicode() {
        let v = parse_json(r#"{"a": 1.5e-2, "b": [true, false, null, "日本語\n\u0041"]}"#)
            .expect("valid json");
        assert!((v.req_f64("a").unwrap() - 0.015).abs() < 1e-15);
        let arr = v.get("b").unwrap().as_array().unwrap();
        assert_eq!(arr[0], JsonValue::Bool(true));
        assert_eq!(arr[3].as_str().unwrap(), "日本語\nA");
    }

    #[test]
    fn rejects_duplicate_object_keys() {
        let err = parse_json(r#"{"a": 1, "b": 2, "a": 3}"#).unwrap_err();
        assert!(err.to_string().contains("duplicate object key 'a'"));
    }

    #[test]
    fn rejects_excessive_nesting_depth() {
        let deep = format!("{}{}", "[".repeat(MAX_DEPTH + 2), "]".repeat(MAX_DEPTH + 2));
        let err = parse_json(&deep).unwrap_err();
        assert!(err.to_string().contains("depth"));
    }

    #[test]
    fn rejects_oversized_input() {
        let err = parse_json_with_max_bytes("{\"a\":1}", 4).unwrap_err();
        assert!(err.to_string().contains("exceeds safety limit"));
    }

    #[test]
    fn rejects_invalid_and_non_finite_numbers() {
        for bad in &[
            "NaN",
            "Infinity",
            "-Infinity",
            "1e999",
            "-1e999",
            "01",
            "1.",
            "1e+",
            ".5",
        ] {
            assert!(
                parse_json(bad).is_err(),
                "expected error for invalid number '{bad}'"
            );
        }
    }
}
