//! A client of an MCP server over Streamable HTTP, for the phone's agent: it
//! lists the server's tools and calls them. It speaks both eras of the
//! protocol: it asks `server/discover` first (per-request metadata,
//! 2026-07-28) and falls back to the `initialize` handshake (2025-06-18) when
//! the server does not answer it the modern way. Responses come as one JSON
//! object or as an SSE stream; both are read.

use serde_json::{Value, json};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Duration;

type Res<T> = Result<T, String>;

const MODERN: &str = "2026-07-28";
const LEGACY: &str = "2025-06-18";
const WAIT: Duration = Duration::from_secs(60);

#[derive(Clone, Debug)]
enum Era {
    Modern,
    Legacy {
        version: String,
        session: Option<String>,
    },
}

pub struct Mcp {
    http: reqwest::Client,
    url: String,
    token: Option<String>,
    era: tokio::sync::Mutex<Option<Era>>,
    /// The name the server gives itself, once known.
    name: std::sync::Mutex<Option<String>>,
    next: AtomicU64,
}

/// A tool as the server describes it.
#[derive(Clone, Debug)]
pub struct Tool {
    pub name: String,
    pub description: String,
    pub schema: Value,
}

fn client_info() -> Value {
    json!({ "name": "tachyon-phone", "version": env!("CARGO_PKG_VERSION") })
}

impl Mcp {
    pub fn new(url: &str, token: Option<String>) -> Self {
        Self {
            http: reqwest::Client::builder()
                .connect_timeout(Duration::from_secs(10))
                .build()
                .expect("http client"),
            url: url.trim().to_string(),
            token: token.filter(|t| !t.trim().is_empty()),
            era: tokio::sync::Mutex::new(None),
            name: std::sync::Mutex::new(None),
            next: AtomicU64::new(1),
        }
    }

    /// Sends one JSON-RPC message. A request returns its response; a
    /// notification returns `Null`. `Err` carries the HTTP status and body
    /// when the server refused it.
    async fn post(
        &self,
        era: Option<&Era>,
        method: &str,
        params: Value,
        notify: bool,
    ) -> Result<Value, (u16, String)> {
        let id = self.next.fetch_add(1, Ordering::SeqCst);
        let mut msg = json!({ "jsonrpc": "2.0", "method": method, "params": params });
        if !notify {
            msg["id"] = id.into();
        }
        let mut req = self
            .http
            .post(&self.url)
            .header("content-type", "application/json")
            .header("accept", "application/json, text/event-stream")
            .timeout(WAIT);
        if let Some(t) = &self.token {
            req = req.bearer_auth(t);
        }
        match era {
            Some(Era::Legacy { version, session }) => {
                req = req.header("mcp-protocol-version", version.as_str());
                if let Some(s) = session {
                    req = req.header("mcp-session-id", s.as_str());
                }
            }
            Some(Era::Modern) => {
                req = req
                    .header("mcp-protocol-version", MODERN)
                    .header("mcp-method", method);
                if let Some(name) = msg["params"]["name"].as_str() {
                    req = req.header("mcp-name", name);
                }
                msg["params"]["_meta"] = json!({
                    "io.modelcontextprotocol/protocolVersion": MODERN,
                    "io.modelcontextprotocol/clientInfo": client_info(),
                    "io.modelcontextprotocol/clientCapabilities": {},
                });
            }
            None => {}
        }
        let resp = req
            .body(msg.to_string())
            .send()
            .await
            .map_err(|e| (0, format!("cannot reach {}: {}", self.url, e.without_url())))?;
        let status = resp.status().as_u16();
        let session = resp
            .headers()
            .get("mcp-session-id")
            .and_then(|v| v.to_str().ok())
            .map(String::from);
        let sse = resp
            .headers()
            .get("content-type")
            .and_then(|v| v.to_str().ok())
            .is_some_and(|v| v.starts_with("text/event-stream"));
        if notify {
            return if (200..300).contains(&status) {
                Ok(Value::Null)
            } else {
                Err((status, resp.text().await.unwrap_or_default()))
            };
        }
        let mut answer = if sse {
            read_sse(resp, id).await.map_err(|e| (status, e))?
        } else {
            let text = resp.text().await.map_err(|e| (status, e.to_string()))?;
            if !(200..300).contains(&status) {
                return Err((status, text));
            }
            serde_json::from_str::<Value>(&text).map_err(|_| (status, text))?
        };
        if let Some(s) = session {
            answer["_session"] = s.into();
        }
        Ok(answer)
    }

    /// Finds out which era the server speaks, once.
    async fn era(&self) -> Res<Era> {
        let mut slot = self.era.lock().await;
        if let Some(e) = slot.clone() {
            return Ok(e);
        }
        let probe = self
            .post(Some(&Era::Modern), "server/discover", json!({}), false)
            .await;
        let era = match probe {
            Ok(v) if v.get("result").is_some() => {
                self.named(&v["result"]["_meta"]["io.modelcontextprotocol/serverInfo"]);
                Era::Modern
            }
            Err((0, e)) => return Err(e),
            // A modern server that wants another version says so; this client
            // has only the one.
            Err((400, body)) if body.contains("supported") && body.contains("\"jsonrpc\"") => {
                return Err(format!(
                    "The server speaks MCP versions this app does not: {}",
                    clip(&body, 300)
                ));
            }
            _ => {
                let init = self
                    .post(
                        None,
                        "initialize",
                        json!({ "protocolVersion": LEGACY, "capabilities": {}, "clientInfo": client_info() }),
                        false,
                    )
                    .await
                    .map_err(|(s, b)| format!("The MCP server refused to start a session ({s}): {}", clip(&b, 300)))?;
                if let Some(e) = init.get("error") {
                    return Err(format!(
                        "The MCP server refused to start a session: {}",
                        e["message"].as_str().unwrap_or("no reason")
                    ));
                }
                self.named(&init["result"]["serverInfo"]);
                let era = Era::Legacy {
                    version: init["result"]["protocolVersion"]
                        .as_str()
                        .unwrap_or(LEGACY)
                        .to_string(),
                    session: init["_session"].as_str().map(String::from),
                };
                self.post(Some(&era), "notifications/initialized", json!({}), true)
                    .await
                    .map_err(|(s, b)| {
                        format!(
                            "The MCP server refused the session ({s}): {}",
                            clip(&b, 300)
                        )
                    })?;
                era
            }
        };
        *slot = Some(era.clone());
        Ok(era)
    }

    async fn request(&self, method: &str, params: Value) -> Res<Value> {
        let era = self.era().await?;
        let v = self
            .post(Some(&era), method, params, false)
            .await
            .map_err(|(s, b)| format!("The MCP server answered {s}: {}", clip(&b, 300)))?;
        if let Some(e) = v.get("error") {
            return Err(e["message"]
                .as_str()
                .unwrap_or("the MCP server reported an error")
                .to_string());
        }
        Ok(v["result"].clone())
    }

    fn named(&self, info: &Value) {
        if let Some(n) = info["name"].as_str().filter(|n| !n.trim().is_empty()) {
            *self.name.lock().unwrap() = Some(n.trim().to_string());
        }
    }

    /// The server's own name, once it has answered.
    pub fn name(&self) -> Option<String> {
        self.name.lock().unwrap().clone()
    }

    pub async fn tools(&self) -> Res<Vec<Tool>> {
        let mut out = Vec::new();
        let mut cursor: Option<String> = None;
        for _ in 0..20 {
            let params = cursor
                .as_ref()
                .map_or(json!({}), |c| json!({ "cursor": c }));
            let r = self.request("tools/list", params).await?;
            for t in r["tools"].as_array().into_iter().flatten() {
                let Some(name) = t["name"].as_str() else {
                    continue;
                };
                out.push(Tool {
                    name: name.to_string(),
                    description: t["description"].as_str().unwrap_or_default().to_string(),
                    schema: t
                        .get("inputSchema")
                        .cloned()
                        .unwrap_or_else(|| json!({ "type": "object" })),
                });
            }
            cursor = r["nextCursor"].as_str().map(String::from);
            if cursor.is_none() {
                break;
            }
        }
        Ok(out)
    }

    /// Calls a tool: its text, and whether the tool reported an error.
    pub async fn call(&self, name: &str, args: Value) -> Res<(String, bool)> {
        let r = self
            .request("tools/call", json!({ "name": name, "arguments": args }))
            .await?;
        if r["resultType"].as_str().is_some_and(|t| t != "complete") && r.get("content").is_none() {
            return Err("The tool asked for input this app cannot give.".into());
        }
        Ok((text_of(&r), r["isError"] == true))
    }
}

/// What a tool result says, as text: text parts, then structured content
/// when there is no text.
pub fn text_of(r: &Value) -> String {
    let mut parts = Vec::new();
    for c in r["content"].as_array().into_iter().flatten() {
        match c["type"].as_str() {
            Some("text") => parts.push(c["text"].as_str().unwrap_or_default().to_string()),
            Some("image") => parts.push(format!(
                "[image, {}]",
                c["mimeType"].as_str().unwrap_or("?")
            )),
            Some("audio") => parts.push("[audio]".into()),
            Some("resource") => parts.push(
                c["resource"]["text"]
                    .as_str()
                    .map(String::from)
                    .unwrap_or_else(|| {
                        format!(
                            "[resource {}]",
                            c["resource"]["uri"].as_str().unwrap_or("?")
                        )
                    }),
            ),
            Some("resource_link") => {
                parts.push(format!("[link {}]", c["uri"].as_str().unwrap_or("?")))
            }
            _ => {}
        }
    }
    if parts.is_empty()
        && let Some(s) = r.get("structuredContent")
    {
        parts.push(s.to_string());
    }
    parts.join("\n")
}

fn clip(s: &str, n: usize) -> String {
    if s.chars().count() <= n {
        s.to_string()
    } else {
        format!("{}...", s.chars().take(n).collect::<String>())
    }
}

/// Reads an SSE response until the message that answers `id`.
async fn read_sse(resp: reqwest::Response, id: u64) -> Res<Value> {
    use futures_util::StreamExt;
    let mut body = resp.bytes_stream();
    let mut buf = String::new();
    let mut data = String::new();
    loop {
        let chunk = match tokio::time::timeout(WAIT, body.next()).await {
            Err(_) => return Err("the MCP server stopped answering".into()),
            Ok(None) => return Err("the MCP server closed the stream without an answer".into()),
            Ok(Some(c)) => c.map_err(|e| e.to_string())?,
        };
        buf.push_str(&String::from_utf8_lossy(&chunk));
        while let Some(i) = buf.find('\n') {
            let line = buf[..i].trim_end_matches('\r').to_string();
            buf.drain(..=i);
            if let Some(d) = line.strip_prefix("data:") {
                data.push_str(d.trim_start());
                data.push('\n');
            } else if line.is_empty() && !data.is_empty() {
                if let Ok(v) = serde_json::from_str::<Value>(data.trim())
                    && v["id"].as_u64() == Some(id)
                {
                    return Ok(v);
                }
                data.clear();
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::{BufRead, BufReader, Read, Write};

    /// A legacy MCP server: `initialize` with a session, tools as JSON, a
    /// call answered over SSE; `server/discover` is unknown to it.
    fn legacy_server() -> (String, std::sync::Arc<std::sync::Mutex<Vec<String>>>) {
        let l = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let url = format!("http://{}/mcp", l.local_addr().unwrap());
        let seen = std::sync::Arc::new(std::sync::Mutex::new(Vec::new()));
        let s2 = seen.clone();
        std::thread::spawn(move || {
            for conn in l.incoming().flatten() {
                let mut r = BufReader::new(conn.try_clone().unwrap());
                let mut head = String::new();
                let mut len = 0;
                loop {
                    let mut line = String::new();
                    r.read_line(&mut line).unwrap();
                    if line == "\r\n" {
                        break;
                    }
                    if let Some(v) = line.to_ascii_lowercase().strip_prefix("content-length:") {
                        len = v.trim().parse().unwrap();
                    }
                    head.push_str(&line);
                }
                let mut body = vec![0; len];
                r.read_exact(&mut body).unwrap();
                let msg: Value = serde_json::from_slice(&body).unwrap();
                let method = msg["method"].as_str().unwrap().to_string();
                s2.lock().unwrap().push(format!(
                    "{method} session={}",
                    head.to_ascii_lowercase().contains("mcp-session-id: s-1")
                ));
                let id = msg["id"].clone();
                let mut c = conn;
                let reply = |c: &mut std::net::TcpStream,
                             status: &str,
                             kind: &str,
                             extra: &str,
                             body: String| {
                    let _ = write!(
                        c,
                        "HTTP/1.1 {status}\r\ncontent-type: {kind}\r\ncontent-length: {}\r\n{extra}connection: close\r\n\r\n{body}",
                        body.len()
                    );
                };
                match method.as_str() {
                    "server/discover" => reply(&mut c, "400 Bad Request", "application/json", "", r#"{"jsonrpc":"2.0","error":{"code":-32600,"message":"no session"}}"#.into()),
                    "initialize" => reply(&mut c, "200 OK", "application/json", "mcp-session-id: s-1\r\n", json!({ "jsonrpc": "2.0", "id": id, "result": { "protocolVersion": "2025-06-18", "capabilities": { "tools": {} } } }).to_string()),
                    "notifications/initialized" => reply(&mut c, "202 Accepted", "application/json", "", String::new()),
                    "tools/list" => reply(&mut c, "200 OK", "application/json", "", json!({ "jsonrpc": "2.0", "id": id, "result": { "tools": [{ "name": "add", "description": "Adds", "inputSchema": { "type": "object" } }] } }).to_string()),
                    "tools/call" => {
                        let note = json!({ "jsonrpc": "2.0", "method": "notifications/progress", "params": {} });
                        let res = json!({ "jsonrpc": "2.0", "id": id, "result": { "content": [{ "type": "text", "text": format!("sum {}", msg["params"]["arguments"]["a"]) }] } });
                        reply(&mut c, "200 OK", "text/event-stream", "", format!("data: {note}\n\nevent: message\ndata: {res}\n\n"));
                    }
                    _ => reply(&mut c, "404 Not Found", "application/json", "", "{}".into()),
                }
            }
        });
        (url, seen)
    }

    #[test]
    fn falls_back_to_a_session_and_reads_json_and_sse() {
        let (url, seen) = legacy_server();
        let rt = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap();
        let mcp = Mcp::new(&url, None);
        let tools = rt.block_on(mcp.tools()).unwrap();
        assert_eq!((tools.len(), tools[0].name.as_str()), (1, "add"));
        let (text, err) = rt.block_on(mcp.call("add", json!({ "a": 3 }))).unwrap();
        assert_eq!((text.as_str(), err), ("sum 3", false));
        let seen = seen.lock().unwrap().clone();
        assert_eq!(
            seen,
            [
                "server/discover session=false",
                "initialize session=false",
                "notifications/initialized session=true",
                "tools/list session=true",
                "tools/call session=true",
            ]
        );
    }

    /// A server of the 2026-07-28 era: no session; every request carries
    /// the version in a header and in `_meta`, which it checks.
    #[test]
    fn a_modern_server_gets_versioned_requests_and_no_handshake() {
        let l = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let url = format!("http://{}/mcp", l.local_addr().unwrap());
        let seen = std::sync::Arc::new(std::sync::Mutex::new(Vec::new()));
        let s2 = seen.clone();
        std::thread::spawn(move || {
            for conn in l.incoming().flatten() {
                let mut r = BufReader::new(conn.try_clone().unwrap());
                let (mut len, mut version, mut name) = (0, String::new(), String::new());
                loop {
                    let mut line = String::new();
                    r.read_line(&mut line).unwrap();
                    if line == "\r\n" {
                        break;
                    }
                    let lower = line.to_ascii_lowercase();
                    if let Some(v) = lower.strip_prefix("content-length:") {
                        len = v.trim().parse().unwrap();
                    } else if let Some(v) = lower.strip_prefix("mcp-protocol-version:") {
                        version = v.trim().to_string();
                    } else if let Some(v) = lower.strip_prefix("mcp-name:") {
                        name = v.trim().to_string();
                    }
                }
                let mut body = vec![0; len];
                r.read_exact(&mut body).unwrap();
                let msg: Value = serde_json::from_slice(&body).unwrap();
                let meta = &msg["params"]["_meta"]["io.modelcontextprotocol/protocolVersion"];
                s2.lock().unwrap().push(format!(
                    "{} {version} {meta} {name}",
                    msg["method"].as_str().unwrap()
                ));
                let result = match msg["method"].as_str().unwrap() {
                    "server/discover" => {
                        json!({ "resultType": "complete", "supportedVersions": [MODERN], "capabilities": { "tools": {} } })
                    }
                    "tools/list" => {
                        json!({ "resultType": "complete", "tools": [{ "name": "now", "inputSchema": { "type": "object" } }] })
                    }
                    _ => {
                        json!({ "resultType": "complete", "content": [{ "type": "text", "text": "noon" }] })
                    }
                };
                let out =
                    json!({ "jsonrpc": "2.0", "id": msg["id"], "result": result }).to_string();
                let mut c = conn;
                let _ = write!(
                    c,
                    "HTTP/1.1 200 OK\r\ncontent-type: application/json\r\ncontent-length: {}\r\nconnection: close\r\n\r\n{out}",
                    out.len()
                );
            }
        });
        let rt = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap();
        let mcp = Mcp::new(&url, None);
        assert_eq!(rt.block_on(mcp.tools()).unwrap()[0].name, "now");
        assert_eq!(
            rt.block_on(mcp.call("now", json!({}))).unwrap(),
            ("noon".to_string(), false)
        );
        assert_eq!(
            *seen.lock().unwrap(),
            [
                "server/discover 2026-07-28 \"2026-07-28\" ",
                "tools/list 2026-07-28 \"2026-07-28\" ",
                "tools/call 2026-07-28 \"2026-07-28\" now",
            ]
        );
    }

    #[test]
    fn tool_results_read_as_text() {
        let r = json!({ "content": [{ "type": "text", "text": "a" }, { "type": "image", "mimeType": "image/png", "data": "" }] });
        assert_eq!(text_of(&r), "a\n[image, image/png]");
        assert_eq!(
            text_of(&json!({ "content": [], "structuredContent": { "x": 1 } })),
            r#"{"x":1}"#
        );
    }
}
