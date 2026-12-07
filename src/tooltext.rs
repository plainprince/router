//! Tool calls that a model writes as text instead of filling `tool_calls`.
//!
//! Providers are inconsistent here. The OpenAI field is the happy path, but the
//! same model behind a different endpoint (or one that was trained on someone
//! else's tool prompt) may print the call in its content: GLM's
//! `<tool_call>name<arg_key>…</arg_key></tool_call>`, Qwen/Hermes JSON inside
//! XML tags, Claude's `<function_calls><invoke>`, DeepSeek's special tokens and
//! DSML invoke/parameter blocks, Mistral's `[TOOL_CALLS]`, Llama's
//! `<|python_tag|>`, Gemma's `<|tool_call>call:name{…}`, Anthropic's
//! `<tool_use name="…"><input>`, the legacy OpenAI `<function_call>`, a bare
//! `<tool_calls>` wrapper and `{"tool_calls":[…]}` objects.
//!
//! [`extract`] recognises those, but only for tool names the caller actually
//! advertised. A model explaining a format in prose, or a code sample that
//! happens to contain a JSON array, therefore stays untouched.

use serde_json::{Map, Value};

/// One recovered call, with arguments already parsed into an object.
#[derive(Debug, Clone, PartialEq)]
pub struct Call {
    pub name: String,
    pub arguments: Map<String, Value>,
}

/// The text with the call markup removed, plus the calls it contained.
#[derive(Debug, Clone, PartialEq)]
pub struct Extracted {
    pub content: String,
    pub calls: Vec<Call>,
}

/// Recovers the calls in `text`, keeping only names present in `known`.
/// Returns `None` when there is nothing to recover.
pub fn extract(text: &str, known: &[&str]) -> Option<Extracted> {
    if known.is_empty() || text.is_empty() {
        return None;
    }

    let mut calls = Vec::new();
    let mut removed: Vec<(usize, usize)> = Vec::new();

    tagged_calls(text, known, &mut calls, &mut removed);
    special_token_calls(text, known, &mut calls, &mut removed);
    prefixed_calls(text, known, &mut calls, &mut removed);
    gemma_calls(text, known, &mut calls, &mut removed);

    if calls.is_empty() {
        return None;
    }

    removed.sort_unstable();
    let mut content = String::with_capacity(text.len());
    let mut cursor = 0;
    for (start, end) in removed {
        if start < cursor || end <= start || end > text.len() {
            continue;
        }
        content.push_str(&text[cursor..start]);
        cursor = end;
    }
    content.push_str(&text[cursor..]);

    Some(Extracted {
        content: tidy(&content),
        calls,
    })
}

/// Drop the blank space a removed block leaves behind.
fn tidy(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    let mut blank = 0usize;
    for line in text.lines() {
        if line.trim().is_empty() {
            blank += 1;
            if blank > 1 {
                continue;
            }
        } else {
            blank = 0;
        }
        out.push_str(line.trim_end());
        out.push('\n');
    }
    out.trim().to_owned()
}

fn known_name(name: &str, known: &[&str]) -> Option<String> {
    let name = name.trim();
    known.iter().find(|tool| **tool == name).map(|_| name.to_owned())
}

/// The index just past the `>` that closes a tag starting at `start`.
fn tag_end(text: &str, start: usize) -> Option<usize> {
    text[start..].find('>').map(|offset| start + offset + 1)
}

/// `name="…"` (or `name='…'`) from a tag.
fn name_attribute(tag: &str) -> Option<String> {
    let rest = tag.get(tag.find("name")? + 4..)?;
    let rest = rest.trim_start();
    let rest = rest.strip_prefix('=')?.trim_start();
    let quote = rest.chars().next()?;
    if quote != '"' && quote != '\'' {
        return None;
    }
    let rest = &rest[1..];
    let end = rest.find(quote)?;
    Some(rest[..end].to_owned())
}

/// The name of a tag, with any `antml:` or `|DSML|` prefix intact:
/// `invoke`, `parameter`, `antml:parameter`, `|DSML|parameter`.
fn tag_name(tag: &str) -> &str {
    let tag = tag.trim_start_matches('<').trim_end_matches('>');
    let tag = tag.strip_prefix('/').unwrap_or(tag);
    let end = tag
        .find(|character: char| character.is_whitespace() || character == '/')
        .unwrap_or(tag.len());
    &tag[..end]
}

/// `<tool_call>…</tool_call>`, `<invoke name="…">…</invoke>`, and DeepSeek's
/// DSML `<｜tool_calls><｜invoke name="…">` form.
fn tagged_calls(
    text: &str,
    known: &[&str],
    calls: &mut Vec<Call>,
    removed: &mut Vec<(usize, usize)>,
) {
    // Anthropic's `<invoke>` and `<tool_use>`, plus DeepSeek's fullwidth and
    // ASCII DSML spellings. These carry named `<parameter>` or `<input>` blocks.
    const INVOKE_OPENERS: [&str; 5] = [
        "<invoke",
        "<antml:invoke",
        "<\u{ff5c}invoke",
        "<|DSML|invoke",
        "<tool_use",
    ];
    // These carry either a `name="…"` attribute or a body: JSON, GLM's
    // `<arg_key>`, or `name{…}`.
    const BODY_OPENERS: [&str; 2] = ["<tool_call", "<function_call"];
    let mut cursor = 0;
    while cursor < text.len() {
        let body = find_any(text, &BODY_OPENERS, cursor);
        let invoke = find_any(text, &INVOKE_OPENERS, cursor);
        let (start, is_body, open_len) = match (body, invoke) {
            (Some((b, opener)), Some((i, _))) if b <= i => (b, true, opener.len()),
            (Some((b, opener)), None) => (b, true, opener.len()),
            (_, Some((i, opener))) => (i, false, opener.len()),
            (None, None) => break,
        };
        // `tool_calls_begin` and friends are handled by the token parser.
        let next = text[start + open_len..].chars().next();
        if !matches!(next, Some('>' | ' ' | '\t' | '\r' | '\n')) {
            cursor = start + open_len;
            continue;
        }

        let Some(end_of_tag) = tag_end(text, start) else {
            break;
        };
        let tag = &text[start..end_of_tag];

        if is_body {
            let closing = format!("</{}>", tag_name(tag));
            let Some(close) = text[end_of_tag..].find(&closing) else {
                cursor = end_of_tag;
                continue;
            };
            let end = end_of_tag + close + closing.len();
            let inner = &text[end_of_tag..end_of_tag + close];
            let before = calls.len();
            match name_attribute(tag) {
                Some(name) => {
                    if let Some(name) = known_name(&name, known)
                        && let Some(arguments) = json_arguments(inner)
                    {
                        calls.push(Call { name, arguments });
                    }
                }
                None => {
                    if inner.trim_start().starts_with(['{', '[']) {
                        json_calls(inner, known, calls);
                    } else {
                        glm_call(inner, known, calls);
                        name_json_call(inner, known, calls);
                    }
                }
            }
            if calls.len() > before {
                removed.push((start, end));
            }
            cursor = end;
        } else {
            let close = format!("</{}>", tag_name(tag));
            let Some(close_at) = text[end_of_tag..].find(&close) else {
                cursor = end_of_tag;
                continue;
            };
            let end = end_of_tag + close_at + close.len();
            let inner = &text[end_of_tag..end_of_tag + close_at];
            let Some(name) = name_attribute(tag) else {
                cursor = end;
                continue;
            };
            let Some(name) = known_name(&name, known) else {
                cursor = end;
                continue;
            };
            let arguments = parameter_arguments(inner)
                .filter(|arguments| !arguments.is_empty())
                .or_else(|| input_arguments(inner))
                .or_else(|| json_arguments(inner));
            if let Some(arguments) = arguments {
                calls.push(Call { name, arguments });
                removed.push((start, end));
            }
            cursor = end;
        }
    }

    // Swallow the wrappers around the calls.
    for wrapper in [
        "<function_calls>",
        "</function_calls>",
        "<antml:function_calls>",
        "</antml:function_calls>",
        "<tool_calls>",
        "</tool_calls>",
        "<tool_call_list>",
        "</tool_call_list>",
        "<\u{ff5c}tool_calls>",
        "</\u{ff5c}tool_calls>",
        "<|DSML|tool_calls>",
        "</|DSML|tool_calls>",
    ] {
        let mut at = 0;
        while let Some(found) = text[at..].find(wrapper) {
            let start = at + found;
            removed.push((start, start + wrapper.len()));
            at = start + wrapper.len();
        }
    }
}

/// `web_search{"query":"rust"}`, `web_search({"query":"rust"})` and the
/// same with a newline between the name and the JSON.
fn name_json_call(inner: &str, known: &[&str], calls: &mut Vec<Call>) {
    let Some(start) = inner.find(['{', '(']) else {
        return;
    };
    let name = inner[..start].trim();
    let Some(name) = known_name(name, known) else {
        return;
    };
    let body = inner[start..].trim();
    let body = body.strip_prefix('(').unwrap_or(body);
    let body = body.strip_suffix(')').unwrap_or(body);
    let Some(arguments) = json_arguments(body) else {
        return;
    };
    calls.push(Call { name, arguments });
}

/// GLM's `web_fetch<arg_key>url</arg_key><arg_value>…</arg_value>` body.
fn glm_call(inner: &str, known: &[&str], calls: &mut Vec<Call>) {
    let name_end = inner
        .find("<arg_key>")
        .unwrap_or_else(|| inner.find('\n').unwrap_or(inner.len()));
    let name = inner[..name_end]
        .split_whitespace()
        .next()
        .unwrap_or_default()
        .trim_end_matches(['>', '/']);
    let Some(name) = known_name(name, known) else {
        return;
    };

    let mut arguments = Map::new();
    let mut rest = &inner[name_end..];
    while let Some(key_start) = rest.find("<arg_key>") {
        let rest_after = &rest[key_start + "<arg_key>".len()..];
        let Some(key_end) = rest_after.find("</arg_key>") else {
            break;
        };
        let key = unescape(rest_after[..key_end].trim());
        let after_key = &rest_after[key_end + "</arg_key>".len()..];
        let value = match after_key.find("<arg_value>") {
            Some(value_start) if after_key[..value_start].trim().is_empty() => {
                let after_value = &after_key[value_start + "<arg_value>".len()..];
                match after_value.find("</arg_value>") {
                    Some(value_end) => {
                        rest = &after_value[value_end + "</arg_value>".len()..];
                        unescape(after_value[..value_end].trim())
                    }
                    None => {
                        rest = "";
                        unescape(after_value.trim())
                    }
                }
            }
            _ => {
                rest = after_key;
                String::new()
            }
        };
        if !key.is_empty() {
            arguments.insert(key, Value::String(value));
        }
    }

    if !arguments.is_empty() {
        calls.push(Call { name, arguments });
    }
}

/// `<parameter name="query">…</parameter>` bodies inside `<invoke>`.
fn parameter_arguments(inner: &str) -> Option<Map<String, Value>> {    let mut arguments = Map::new();
    let mut cursor = 0;
    while cursor < inner.len() {
        let rest = &inner[cursor..];
        let Some(found) = rest
            .find("<parameter")
            .or_else(|| rest.find("<antml:parameter"))
            .or_else(|| rest.find("<\u{ff5c}parameter"))
            .or_else(|| rest.find("<|DSML|parameter"))
        else {
            break;
        };
        let start = cursor + found;
        let Some(end_of_tag) = tag_end(inner, start) else {
            break;
        };
        let tag = &inner[start..end_of_tag];
        let closing = format!("</{}>", tag_name(tag));
        let Some(close_at) = inner[end_of_tag..].find(&closing) else {
            cursor = end_of_tag;
            continue;
        };
        let value = unescape(inner[end_of_tag..end_of_tag + close_at].trim());
        if let Some(key) = name_attribute(tag) {
            let typed = tag.contains("string=\"false\"");
            let value = if typed {
                serde_json::from_str(&value).unwrap_or(Value::String(value))
            } else {
                Value::String(value)
            };
            arguments.insert(key, value);
        }
        cursor = end_of_tag + close_at + closing.len();
    }
    Some(arguments)
}

/// `<input>{…}</input>` (Anthropic's `tool_use` block), or a bare JSON body.
fn input_arguments(inner: &str) -> Option<Map<String, Value>> {
    let trimmed = inner.trim();
    if trimmed.starts_with('{') {
        return json_arguments(trimmed);
    }
    let start = inner.find("<input")?;
    let end_of_tag = tag_end(inner, start)?;
    let body = &inner[end_of_tag..];
    let body = match body.find("</input>") {
        Some(close) => &body[..close],
        None => body,
    };
    json_arguments(body)
}

/// One JSON object (or array of objects) in any of the common shapes.
fn json_calls(inner: &str, known: &[&str], calls: &mut Vec<Call>) {
    let Ok(value) = serde_json::from_str::<Value>(inner.trim()) else {
        return;
    };
    push_json(&value, known, calls);
}

fn push_json(value: &Value, known: &[&str], calls: &mut Vec<Call>) {
    match value {
        Value::Array(items) => {
            for item in items {
                push_json(item, known, calls);
            }
        }
        Value::Object(object) => {
            // `{"tool_calls":[…]}` and friends wrap the calls instead of being
            // one, which is what most local servers and Qwen emit.
            if !object.contains_key("name") && !object.contains_key("function") {
                for key in [
                    "tool_calls",
                    "tools",
                    "calls",
                    "tool_call",
                    "function_call",
                ] {
                    if let Some(inner) = object.get(key) {
                        push_json(inner, known, calls);
                        return;
                    }
                }
            }
            let function = object.get("function").filter(|value| value.is_object());
            let name = object
                .get("name")
                .or_else(|| object.get("tool"))
                .and_then(Value::as_str)
                .or_else(|| function?.get("name")?.as_str());
            let Some(name) = name.and_then(|name| known_name(name, known)) else {
                return;
            };
            let arguments = function
                .and_then(|function| function.get("arguments"))
                .or_else(|| object.get("arguments"))
                .or_else(|| object.get("parameters"))
                .or_else(|| object.get("input"))
                .or_else(|| object.get("args"))
                .and_then(json_arguments_value)
                .unwrap_or_else(|| {
                    // Some models put the arguments beside `name` directly.
                    let reserved = [
                        "name",
                        "function",
                        "arguments",
                        "parameters",
                        "input",
                        "args",
                        "tool",
                        "type",
                        "id",
                    ];
                    object
                        .iter()
                        .filter(|(key, _)| !reserved.contains(&key.as_str()))
                        .map(|(key, value)| (key.clone(), value.clone()))
                        .collect()
                });
            calls.push(Call { name, arguments });
        }
        _ => {}
    }
}

/// An `arguments` value: an object, or JSON text, or empty.
fn json_arguments(raw: &str) -> Option<Map<String, Value>> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Some(Map::new());
    }
    let value: Value = serde_json::from_str(trimmed).ok()?;
    json_arguments_value(&value)
}

fn json_arguments_value(value: &Value) -> Option<Map<String, Value>> {
    match value {
        Value::Object(object) => Some(object.clone()),
        Value::String(text) => json_arguments(text),
        _ => None,
    }
}

/// DeepSeek-style `<|tool▁calls▁begin|>…`.
const TOKEN_REGION_BEGIN: [&str; 3] = [
    "<|tool▁calls▁begin|>",
    "<|tool_calls_begin|>",
    "<｜tool▁calls▁begin｜>",
];
const TOKEN_REGION_END: [&str; 3] = [
    "<|tool▁calls▁end|>",
    "<|tool_calls_end|>",
    "<｜tool▁calls▁end｜>",
];
const TOKEN_CALL_BEGIN: [&str; 3] = [
    "<|tool▁call▁begin|>",
    "<|tool_call_begin|>",
    "<\u{ff5c}tool\u{2581}call\u{2581}begin\u{ff5c}>",
];
const TOKEN_CALL_END: [&str; 3] = ["<|tool▁call▁end|>", "<|tool_call_end|>", "<｜tool▁call▁end｜>"];
const TOKEN_SEP: [&str; 3] = [
    "<|tool▁sep|>",
    "<|tool_sep|>",
    "<\u{ff5c}tool\u{2581}sep\u{ff5c}>",
];

const TOKEN_ARGUMENT_BEGIN: [&str; 3] = [
    "<|tool▁call▁argument▁begin|>",
    "<|tool_call_argument_begin|>",
    "<\u{ff5c}tool\u{2581}call\u{2581}argument\u{2581}begin\u{ff5c}>",
];

fn find_any<'a>(text: &str, markers: &'a [&str], from: usize) -> Option<(usize, &'a str)> {
    markers
        .iter()
        .filter_map(|marker| text[from..].find(marker).map(|at| (from + at, *marker)))
        .min_by_key(|(at, _)| *at)
}

fn special_token_calls(
    text: &str,
    known: &[&str],
    calls: &mut Vec<Call>,
    removed: &mut Vec<(usize, usize)>,
) {
    let mut cursor = 0;
    while let Some((region_start, region_open)) = find_any(text, &TOKEN_REGION_BEGIN, cursor) {
        let inner_start = region_start + region_open.len();
        let Some((region_end, region_close)) = find_any(text, &TOKEN_REGION_END, inner_start)
        else {
            break;
        };
        let inner = &text[inner_start..region_end];
        let end = region_end + region_close.len();
        let before = calls.len();

        let mut at = 0;
        while let Some((call_start, call_open)) = find_any(inner, &TOKEN_CALL_BEGIN, at) {
            let body_start = call_start + call_open.len();
            let Some((call_end, call_close)) = find_any(inner, &TOKEN_CALL_END, body_start) else {
                break;
            };
            if let Some(call) = special_block(&inner[body_start..call_end], known) {
                calls.push(call);
            }
            at = call_end + call_close.len();
        }

        if calls.len() > before {
            removed.push((region_start, end));
        }
        cursor = end;
    }
}

fn special_block(block: &str, known: &[&str]) -> Option<Call> {
    let (head, explicit) = match find_any(block, &TOKEN_ARGUMENT_BEGIN, 0) {
        Some((at, marker)) => (&block[..at], &block[at + marker.len()..]),
        None => (block, ""),
    };
    // DeepSeek writes `function<sep>name`, some forks only `name`.
    let head = match find_any(head, &TOKEN_SEP, 0) {
        Some((at, separator)) => &head[at + separator.len()..],
        None => head,
    };
    let head = head.trim();
    let (name, trailing) = match head.split_once('\n') {
        Some((name, rest)) => (name, rest),
        None => (head, ""),
    };
    let name = name.trim().trim_start_matches("function").trim();
    let name = known_name(name.trim_end_matches(['>', '/']), known)?;
    let arguments = fenced_json(if explicit.trim().is_empty() {
        trailing
    } else {
        explicit
    })?;
    Some(Call { name, arguments })
}

/// Strips a Markdown code fence, then parses the JSON inside it.
fn fenced_json(text: &str) -> Option<Map<String, Value>> {
    let text = text.trim();
    let text = if text.starts_with("```") {
        let body = text.split_once('\n').map(|(_, rest)| rest).unwrap_or("");
        body.trim()
            .strip_suffix("```")
            .unwrap_or(body.trim())
            .trim()
    } else {
        text
    };
    if text.is_empty() {
        return Some(Map::new());
    }
    json_arguments(text)
}

/// `[TOOL_CALLS] […]` and `<|python_tag|>{…}`.
fn prefixed_calls(
    text: &str,
    known: &[&str],
    calls: &mut Vec<Call>,
    removed: &mut Vec<(usize, usize)>,
) {
    for marker in ["[TOOL_CALLS]", "<|python_tag|>"] {
        let mut cursor = 0;
        while let Some(found) = text[cursor..].find(marker) {
            let start = cursor + found;
            let after = start + marker.len();
            let Some((value, used)) = first_json(&text[after..]) else {
                cursor = after;
                continue;
            };
            let before = calls.len();
            push_json(&value, known, calls);
            if calls.len() > before {
                removed.push((start, after + used));
            }
            cursor = after + used;
        }
    }
}

/// The first JSON value and how many bytes it used.
fn first_json(text: &str) -> Option<(Value, usize)> {
    let mut stream = serde_json::Deserializer::from_str(text).into_iter::<Value>();
    let value = stream.next()?.ok()?;
    Some((value, stream.byte_offset()))
}

/// Gemma's `<|tool_call>call:name{key:<|"|>value<|"|>}<tool_call|>`.
fn gemma_calls(
    text: &str,
    known: &[&str],
    calls: &mut Vec<Call>,
    removed: &mut Vec<(usize, usize)>,
) {
    let mut cursor = 0;
    while let Some(found) = text[cursor..].find("<|tool_call>") {
        let start = cursor + found;
        let body_start = start + "<|tool_call>".len();
        let Some(close) = text[body_start..].find("<tool_call|>") else {
            break;
        };
        let end = body_start + close + "<tool_call|>".len();
        let body = text[body_start..body_start + close].trim();
        let body = body.strip_prefix("call:").unwrap_or(body);
        let (name, arguments) = match (body.find('{'), body.rfind('}')) {
            (Some(open), Some(close)) if close > open => {
                (&body[..open], gemma_arguments(&body[open + 1..close]))
            }
            _ => (body, Map::new()),
        };
        let before = calls.len();
        if let Some(name) = known_name(name.trim(), known) {
            calls.push(Call { name, arguments });
        }
        if calls.len() > before {
            removed.push((start, end));
        }
        cursor = end;
    }
}

fn gemma_arguments(body: &str) -> Map<String, Value> {
    let mut arguments = Map::new();
    for pair in split_top_level(body, ',') {
        let Some((key, value)) = pair.split_once(':') else {
            continue;
        };
        arguments.insert(key.trim().to_owned(), gemma_value(value.trim()));
    }
    arguments
}

fn gemma_value(value: &str) -> Value {
    let quoted = |quote: &str| {
        value
            .strip_prefix(quote)
            .and_then(|rest| rest.strip_suffix(quote))
            .map(|text| Value::String(unescape(text)))
    };
    if let Some(text) = quoted("<|\"|>") {
        return text;
    }
    if let Some(text) = quoted("\"") {
        return text;
    }
    match value {
        "true" => return Value::Bool(true),
        "false" => return Value::Bool(false),
        "null" | "nil" => return Value::Null,
        _ => {}
    }
    if let Ok(number) = value.parse::<i64>() {
        return Value::Number(number.into());
    }
    if let Ok(number) = value.parse::<f64>() {
        if let Some(number) = serde_json::Number::from_f64(number) {
            return Value::Number(number);
        }
    }
    if let Ok(value) = serde_json::from_str::<Value>(value) {
        return value;
    }
    Value::String(unescape(value))
}

/// Split on `separator`, ignoring separators inside quotes or nested brackets.
fn split_top_level(text: &str, separator: char) -> Vec<&str> {
    let mut parts = Vec::new();
    let mut depth = 0i32;
    let mut quote: Option<char> = None;
    let mut start = 0;
    let bytes = text.char_indices();
    for (index, character) in bytes {
        if let Some(open) = quote {
            if character == open {
                quote = None;
            }
            continue;
        }
        match character {
            '"' | '\'' => quote = Some(character),
            '{' | '[' | '(' => depth += 1,
            '}' | ']' | ')' => depth -= 1,
            _ if character == separator && depth == 0 => {
                parts.push(&text[start..index]);
                start = index + character.len_utf8();
            }
            _ => {}
        }
    }
    parts.push(&text[start..]);
    parts
}

fn unescape(text: &str) -> String {
    if !text.contains('&') {
        return text.to_owned();
    }
    text.replace("&lt;", "<")
        .replace("&gt;", ">")
        .replace("&quot;", "\"")
        .replace("&#39;", "'")
        .replace("&apos;", "'")
        .replace("&amp;", "&")
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    const KNOWN: [&str; 2] = ["web_search", "web_fetch"];

    fn call(name: &str, arguments: Value) -> Call {
        Call {
            name: name.to_owned(),
            arguments: arguments.as_object().unwrap().clone(),
        }
    }

    #[test]
    fn parses_glm_xml_argument_pairs() {
        let text = "<tool_call>web_fetch<arg_key>url</arg_key><arg_value>https://minecraft.wiki/w/Java_Edition_26.3</arg_value></tool_call>";
        let found = extract(text, &KNOWN).unwrap();
        assert_eq!(found.content, "");
        assert_eq!(
            found.calls,
            vec![call(
                "web_fetch",
                json!({"url": "https://minecraft.wiki/w/Java_Edition_26.3"})
            )]
        );
    }

    #[test]
    fn parses_several_glm_calls_and_keeps_the_prose() {
        let text = "Let me check that.\n<tool_call>web_search<arg_key>query</arg_key><arg_value>Minecraft 26.3</arg_value><arg_key>limit</arg_key><arg_value>8</arg_value></tool_call>\n<tool_call>web_fetch<arg_key>url</arg_key><arg_value>https://example.com</arg_value></tool_call>";
        let found = extract(text, &KNOWN).unwrap();
        assert_eq!(found.content, "Let me check that.");
        assert_eq!(found.calls.len(), 2);
        assert_eq!(found.calls[0].name, "web_search");
        assert_eq!(found.calls[0].arguments["limit"], "8");
        assert_eq!(found.calls[1].name, "web_fetch");
    }

    #[test]
    fn parses_json_inside_tool_call_tags() {
        let text = r#"<tool_call>
{"name": "web_search", "arguments": {"query": "axum routing", "limit": 4}}
</tool_call>"#;
        let found = extract(text, &KNOWN).unwrap();
        assert_eq!(
            found.calls,
            vec![call(
                "web_search",
                json!({"query": "axum routing", "limit": 4})
            )]
        );
    }

    #[test]
    fn parses_absent_arguments_and_inline_arguments() {
        let text = r#"<tool_call>[{"name":"web_search","query":"rust"},{"name":"web_fetch","arguments":{}}]</tool_call>"#;
        let found = extract(text, &KNOWN).unwrap();
        assert_eq!(found.calls[0].arguments["query"], "rust");
        assert!(found.calls[1].arguments.is_empty());
    }

    #[test]
    fn parses_anthropic_function_calls() {
        let text = r#"Checking.
<function_calls>
<invoke name="web_fetch">
<parameter name="url">https://example.com/a&amp;b</parameter>
</invoke>
</function_calls>"#;
        let found = extract(text, &KNOWN).unwrap();
        assert_eq!(found.content, "Checking.");
        assert_eq!(
            found.calls,
            vec![call("web_fetch", json!({"url": "https://example.com/a&b"}))]
        );
    }

    #[test]
    fn parses_deepseek_dsml_xml() {
        let fullwidth = concat!(
            "<\u{ff5c}tool_calls>",
            "<\u{ff5c}invoke name=\"web_search\">",
            "<\u{ff5c}parameter name=\"query\" string=\"true\">axum</\u{ff5c}parameter>",
            "<\u{ff5c}parameter name=\"limit\" string=\"false\">3</\u{ff5c}parameter>",
            "</\u{ff5c}invoke>",
            "</\u{ff5c}tool_calls>"
        );
        let found = extract(fullwidth, &KNOWN).unwrap();
        assert_eq!(found.content, "");
        assert_eq!(
            found.calls,
            vec![call("web_search", json!({"query": "axum", "limit": 3}))]
        );

        let ascii = concat!(
            "<|DSML|tool_calls>",
            "<|DSML|invoke name=\"web_fetch\">",
            "<|DSML|parameter name=\"url\">https://example.com/a&amp;b</|DSML|parameter>",
            "</|DSML|invoke>",
            "</|DSML|tool_calls>"
        );
        let found = extract(ascii, &KNOWN).unwrap();
        assert_eq!(
            found.calls,
            vec![call("web_fetch", json!({"url": "https://example.com/a&b"}))]
        );
    }

    #[test]
    fn leaked_control_tokens_are_not_tool_calls() {
        let text = concat!(
            "<\u{ff5c}begin\u{2581}of\u{2581}query\u{ff5c}>",
            "a picture of a cat",
            "<\u{ff5c}end\u{2581}of\u{2581}query\u{ff5c}>",
            "  thinking",
            "still thinking",
            " response"
        );
        assert!(extract(text, &KNOWN).is_none());
    }

    #[test]
    fn parses_deepseek_tokens() {
        let text = concat!(
            "<\u{ff5c}tool\u{2581}calls\u{2581}begin\u{ff5c}>",
            "<\u{ff5c}tool\u{2581}call\u{2581}begin\u{ff5c}>",
            "function",
            "<\u{ff5c}tool\u{2581}sep\u{ff5c}>",
            "web_search\n```json\n{\"query\": \"axum\", \"limit\": 3}\n```",
            "<\u{ff5c}tool\u{2581}call\u{2581}end\u{ff5c}>",
            "<\u{ff5c}tool\u{2581}calls\u{2581}end\u{ff5c}>"
        );
        let found = extract(text, &KNOWN).unwrap();
        assert_eq!(
            found.calls,
            vec![call("web_search", json!({"query": "axum", "limit": 3}))]
        );

        // V3.1 puts the arguments inline, without the legacy `function` prefix
        // or the Markdown fence.
        let v31 = concat!(
            "<\u{ff5c}tool\u{2581}calls\u{2581}begin\u{ff5c}>",
            "<\u{ff5c}tool\u{2581}call\u{2581}begin\u{ff5c}>",
            "web_fetch",
            "<\u{ff5c}tool\u{2581}call\u{2581}argument\u{2581}begin\u{ff5c}>",
            "{\"url\": \"https://x.dev\"}",
            "<\u{ff5c}tool\u{2581}call\u{2581}end\u{ff5c}>",
            "<\u{ff5c}tool\u{2581}calls\u{2581}end\u{ff5c}>"
        );
        let found = extract(v31, &KNOWN).unwrap();
        assert_eq!(
            found.calls,
            vec![call("web_fetch", json!({"url": "https://x.dev"}))]
        );
    }

    #[test]
    fn parses_mistral_and_llama_prefixes() {
        let mistral = r#"[TOOL_CALLS] [{"name": "web_search", "arguments": {"query": "m"}}]"#;
        assert_eq!(extract(mistral, &KNOWN).unwrap().calls.len(), 1);

        let llama = r#"<|python_tag|>{"name": "web_fetch", "parameters": {"url": "https://x.dev"}}"#;
        let found = extract(llama, &KNOWN).unwrap();
        assert_eq!(
            found.calls,
            vec![call("web_fetch", json!({"url": "https://x.dev"}))]
        );
        assert_eq!(found.content, "");
    }

    #[test]
    fn parses_gemma_calls() {
        let text = r#"<|tool_call>call:web_search{query:<|"|>axum routing<|"|>,limit:5}<tool_call|>"#;
        let found = extract(text, &KNOWN).unwrap();
        assert_eq!(
            found.calls,
            vec![call("web_search", json!({"query": "axum routing", "limit": 5}))]
        );
    }

    #[test]
    fn parses_tool_use_and_function_call_blocks() {
        let tool_use = r#"<tool_use name="web_fetch"><input>{"url": "https://x.dev"}</input></tool_use>"#;
        let found = extract(tool_use, &KNOWN).unwrap();
        assert_eq!(found.content, "");
        assert_eq!(
            found.calls,
            vec![call("web_fetch", json!({"url": "https://x.dev"}))]
        );

        let function_call = r#"<function_call>{"name": "web_search", "arguments": {"query": "q"}}</function_call>"#;
        let found = extract(function_call, &KNOWN).unwrap();
        assert_eq!(found.calls, vec![call("web_search", json!({"query": "q"}))]);
    }

    #[test]
    fn parses_a_bare_tool_calls_wrapper() {
        let text = "<tool_calls>\n<tool_call>web_search<arg_key>limit</arg_key><arg_value>3</arg_value></tool_call>\n</tool_calls>";
        let found = extract(text, &KNOWN).unwrap();
        assert_eq!(found.content, "");
        assert_eq!(found.calls, vec![call("web_search", json!({"limit": "3"}))]);
    }

    #[test]
    fn parses_json_wrappers_and_bare_name_json_bodies() {
        let wrapper = r#"[TOOL_CALLS] {"tool_calls": [{"name": "web_search", "arguments": {"query": "q"}}]}"#;
        let found = extract(wrapper, &KNOWN).unwrap();
        assert_eq!(found.calls, vec![call("web_search", json!({"query": "q"}))]);
        assert_eq!(found.content, "");

        let adjacent = r#"Let me look.
<tool_call>web_fetch{"url": "https://x.dev"}</tool_call>"#;
        let found = extract(adjacent, &KNOWN).unwrap();
        assert_eq!(found.content, "Let me look.");
        assert_eq!(
            found.calls,
            vec![call("web_fetch", json!({"url": "https://x.dev"}))]
        );
    }

    #[test]
    fn ignores_unknown_tools_and_ordinary_text() {
        assert!(extract("<tool_call>read_file<arg_key>path</arg_key><arg_value>a.txt</arg_value></tool_call>", &KNOWN).is_none());
        assert!(extract(r#"Here is JSON: [{"name": "web_search"}]"#, &KNOWN).is_none());
        assert!(extract("plain answer", &KNOWN).is_none());
        assert!(extract("", &KNOWN).is_none());
        assert!(extract("<tool_call>web_search<arg_key>query</arg_key><arg_value>x</arg_value></tool_call>", &[]).is_none());
    }

    #[test]
    fn an_unknown_block_does_not_hide_a_later_known_one() {
        let text = "<tool_call>read_file<arg_key>path</arg_key><arg_value>a</arg_value></tool_call><tool_call>web_search<arg_key>query</arg_key><arg_value>q</arg_value></tool_call>";
        let found = extract(text, &KNOWN).unwrap();
        assert_eq!(found.calls.len(), 1);
        assert!(found.content.contains("read_file"));
    }
}
