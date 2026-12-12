//! An ACP host: runs a coding agent (omp, Claude Code through its adapter)
//! as a child process and speaks the Agent Client Protocol to it, JSON-RPC
//! 2.0 with one message per line on stdin and stdout. Nothing here knows
//! about Tauri.
//!
//! Each session keeps a numbered log of its events. Readers ask for the
//! events after the last number they saw ([`Host::wait`]), so the window, a
//! phone on a flaky network and a browser read the same session, and any
//! of them can pick up a session another one started.
//!
//! Events, by `kind`:
//! - `opened`: first in every log: what the agent said about itself and the
//!   session (`info`), with the session's config options.
//! - `update`: an ACP `session/update`, as the agent sent it (`update`), less
//!   the `rawOutput` of tool calls: a renderer reads `content`, and a shell
//!   tool's raw output carries a trace many times its size.
//! - `permission`: the agent asks before a tool call (`id`, `toolCall`,
//!   `options`); [`Host::answer`] replies.
//! - `prompt`: the user's message (`text`), from whichever reader sent it.
//! - `answered`: a permission request was answered (`id`, `option`, null
//!   when declined), so other readers drop its buttons.
//! - `turn`: a prompt ended, with `stopReason` and `usage`, or `error`.
//! - `exit`: the agent stopped, with its exit `code` and the end of `stderr`.
//!
//! The client offers the agent no file system or terminal: it uses its own
//! tools, and asks through `session/request_permission` where it wants to.

use crate::journal::Journal;
use serde_json::{Value, json};
use std::collections::{HashMap, VecDeque};
use std::io::{BufRead, BufReader, Write};
use std::path::PathBuf;
use std::process::{Child, ChildStdin, Command, Stdio};
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering};
use std::sync::mpsc::{self, RecvTimeoutError};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::Duration;

/// How to start an agent.
pub struct Spec {
    pub program: String,
    pub args: Vec<String>,
    pub env: Vec<(String, String)>,
    pub cwd: PathBuf,
    /// `PATH` for the agent and the tools it runs.
    pub path: String,
    /// MCP servers for `session/new`, in ACP's shape.
    pub mcp: Vec<Value>,
}

const STOPPED: &str = "The agent has stopped.";
pub const CLOSED: &str = "That agent session is closed.";
/// Lines of stderr kept for the exit event and start errors.
const TAIL: usize = 40;

type Reply = Result<Value, String>;

struct Session {
    stdin: Mutex<ChildStdin>,
    child: Mutex<Child>,
    next: AtomicU64,
    waiting: Mutex<HashMap<u64, mpsc::Sender<Reply>>>,
    /// Set, under the `waiting` lock, once the agent's output has ended: a
    /// request made after that gets no answer.
    gone: AtomicBool,
    /// Ids of permission requests not answered yet.
    asks: Mutex<Vec<Value>>,
    id: OnceLock<String>,
    busy: AtomicBool,
    stderr: Arc<Mutex<VecDeque<String>>>,
    log: Journal,
    /// `agent`, `name`, `cwd`, `title`, `started`: for the list of sessions.
    meta: Mutex<Value>,
}

impl Session {
    fn emit(&self, ev: Value) {
        self.log.emit(ev);
    }

    fn state(&self) -> (bool, bool) {
        (
            self.busy.load(Ordering::SeqCst),
            self.gone.load(Ordering::SeqCst),
        )
    }

    #[cfg(test)]
    fn since(&self, after: u64) -> Value {
        let (busy, ended) = self.state();
        self.log.since(after, busy, ended)
    }

    fn send(&self, msg: &Value) -> Result<(), String> {
        let mut line = msg.to_string();
        line.push('\n');
        let mut w = self.stdin.lock().unwrap();
        w.write_all(line.as_bytes())
            .and_then(|_| w.flush())
            .map_err(|_| STOPPED.to_string())
    }

    fn call(&self, method: &str, params: Value) -> mpsc::Receiver<Reply> {
        let id = self.next.fetch_add(1, Ordering::SeqCst);
        let (tx, rx) = mpsc::channel();
        {
            let mut waiting = self.waiting.lock().unwrap();
            if self.gone.load(Ordering::SeqCst) {
                let _ = tx.send(Err(STOPPED.into()));
                return rx;
            }
            waiting.insert(id, tx);
        }
        let msg = json!({ "jsonrpc": "2.0", "id": id, "method": method, "params": params });
        if let Err(e) = self.send(&msg)
            && let Some(tx) = self.waiting.lock().unwrap().remove(&id)
        {
            let _ = tx.send(Err(e));
        }
        rx
    }

    fn call_wait(&self, method: &str, params: Value, timeout: Duration) -> Reply {
        match self.call(method, params).recv_timeout(timeout) {
            Ok(r) => r,
            Err(RecvTimeoutError::Timeout) => Err(format!(
                "The agent did not answer {method} in {} s.",
                timeout.as_secs()
            )),
            Err(RecvTimeoutError::Disconnected) => Err(STOPPED.into()),
        }
    }

    fn sid(&self) -> &str {
        self.id.get().map(String::as_str).unwrap_or_default()
    }

    fn reply(&self, id: &Value, outcome: Value) -> Result<(), String> {
        self.send(&json!({ "jsonrpc": "2.0", "id": id, "result": { "outcome": outcome } }))
    }

    fn handle(&self, mut msg: Value) {
        let method = msg.get("method").and_then(Value::as_str).map(String::from);
        match (method.as_deref(), msg.get("id").cloned()) {
            (Some("session/update"), None) => {
                let mut update = msg["params"]["update"].take();
                strip(&mut update);
                self.emit(json!({ "kind": "update", "update": update }));
            }
            (Some(_), None) => {}
            (Some("session/request_permission"), Some(id)) => {
                let mut call = msg["params"]["toolCall"].take();
                strip(&mut call);
                self.asks.lock().unwrap().push(id.clone());
                self.emit(json!({
                    "kind": "permission",
                    "id": id,
                    "toolCall": call,
                    "options": msg["params"]["options"].take(),
                }));
            }
            (Some(m), Some(id)) => {
                let _ = self.send(&json!({
                    "jsonrpc": "2.0",
                    "id": id,
                    "error": { "code": -32601, "message": format!("{m} is not offered by this client") },
                }));
            }
            (None, Some(id)) => {
                let tx = id
                    .as_u64()
                    .and_then(|i| self.waiting.lock().unwrap().remove(&i));
                if let Some(tx) = tx {
                    let r = match msg.get("error") {
                        Some(e) => Err(rpc_error(e)),
                        None => Ok(msg.get("result").cloned().unwrap_or(Value::Null)),
                    };
                    let _ = tx.send(r);
                }
            }
            (None, None) => {}
        }
    }

    fn tail(&self, lines: usize) -> String {
        let t = self.stderr.lock().unwrap();
        let skip = t.len().saturating_sub(lines);
        t.iter().skip(skip).cloned().collect::<Vec<_>>().join("\n")
    }

    /// Ends the agent and the tools it started: they share its process group.
    fn kill(&self) {
        let mut child = self.child.lock().unwrap();
        if matches!(child.try_wait(), Ok(Some(_))) {
            return;
        }
        #[cfg(unix)]
        {
            let pid = child.id() as i32;
            // SAFETY: signals a process group this host created.
            unsafe { libc::kill(-pid, libc::SIGTERM) };
            drop(child);
            std::thread::sleep(Duration::from_millis(300));
            let mut child = self.child.lock().unwrap();
            if matches!(child.try_wait(), Ok(None)) {
                // SAFETY: as above.
                unsafe { libc::kill(-pid, libc::SIGKILL) };
            }
        }
        #[cfg(not(unix))]
        let _ = child.kill();
    }
}

/// A tool call's `rawOutput` is left out: see the module notes.
fn strip(v: &mut Value) {
    if let Some(o) = v.as_object_mut() {
        o.remove("rawOutput");
    }
}

fn rpc_error(e: &Value) -> String {
    let msg = e
        .get("message")
        .and_then(Value::as_str)
        .unwrap_or("error")
        .to_string();
    match e.get("data") {
        Some(Value::String(d)) if !d.is_empty() => format!("{msg}: {d}"),
        Some(d) if d.is_object() => match d.get("details").or(d.get("message")) {
            Some(Value::String(s)) => format!("{msg}: {s}"),
            _ => msg,
        },
        _ => msg,
    }
}

#[derive(Default)]
pub struct Host {
    next: AtomicU32,
    open: Mutex<HashMap<u32, Arc<Session>>>,
}

impl Host {
    /// Starts an agent and opens a session in `spec.cwd`. Blocks until the
    /// agent has answered both, which can take a while: omp checks the model
    /// first. Returns the session's key and what the agent said about itself
    /// (`agent`) and the session (`session`: its id, modes, config options).
    /// `meta` describes the session in [`Host::list`].
    pub fn start(&self, spec: &Spec, meta: Value) -> Result<(u32, Value), String> {
        let mut cmd = Command::new(&spec.program);
        cmd.args(&spec.args)
            .current_dir(&spec.cwd)
            .env("PATH", &spec.path)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped());
        for (k, v) in &spec.env {
            cmd.env(k, v);
        }
        #[cfg(unix)]
        {
            use std::os::unix::process::CommandExt;
            cmd.process_group(0);
        }
        let mut child = cmd
            .spawn()
            .map_err(|e| format!("cannot start {}: {e}", spec.program))?;
        let (Some(stdin), Some(stdout), Some(stderr)) =
            (child.stdin.take(), child.stdout.take(), child.stderr.take())
        else {
            return Err("cannot connect to the agent".into());
        };
        let session = Arc::new(Session {
            stdin: Mutex::new(stdin),
            child: Mutex::new(child),
            next: AtomicU64::new(1),
            waiting: Mutex::new(HashMap::new()),
            gone: AtomicBool::new(false),
            asks: Mutex::new(Vec::new()),
            id: OnceLock::new(),
            busy: AtomicBool::new(false),
            stderr: Arc::new(Mutex::new(VecDeque::new())),
            log: Journal::default(),
            meta: Mutex::new(meta),
        });
        let (err_done, err_seen) = mpsc::channel::<()>();
        let tail = session.stderr.clone();
        std::thread::spawn(move || {
            for line in BufReader::new(stderr).lines() {
                let Ok(line) = line else { break };
                let mut t = tail.lock().unwrap();
                if t.len() == TAIL {
                    t.pop_front();
                }
                t.push_back(line.chars().take(400).collect());
            }
            let _ = err_done.send(());
        });
        let s = session.clone();
        std::thread::spawn(move || {
            for line in BufReader::new(stdout).lines() {
                let Ok(line) = line else { break };
                if let Ok(msg) = serde_json::from_str::<Value>(&line) {
                    s.handle(msg);
                }
            }
            let code = loop {
                match s.child.lock().unwrap().try_wait() {
                    Ok(Some(st)) => break st.code(),
                    Ok(None) => {}
                    Err(_) => break None,
                }
                std::thread::sleep(Duration::from_millis(50));
            };
            // A tool the agent started can hold stderr open past its exit.
            let _ = err_seen.recv_timeout(Duration::from_millis(300));
            {
                let mut waiting = s.waiting.lock().unwrap();
                s.gone.store(true, Ordering::SeqCst);
                for (_, tx) in waiting.drain() {
                    let _ = tx.send(Err(STOPPED.into()));
                }
            }
            s.asks.lock().unwrap().clear();
            s.emit(json!({ "kind": "exit", "code": code, "stderr": s.tail(TAIL) }));
        });

        let opened = (|| {
            let init = session.call_wait(
                "initialize",
                json!({
                    "protocolVersion": 1,
                    "clientCapabilities": {
                        "fs": { "readTextFile": false, "writeTextFile": false },
                        "terminal": false,
                    },
                    "clientInfo": { "name": "tachyon", "version": env!("CARGO_PKG_VERSION") },
                }),
                Duration::from_secs(60),
            )?;
            let mcp = usable_mcp(&spec.mcp, &init);
            let new = session.call_wait(
                "session/new",
                json!({ "cwd": spec.cwd, "mcpServers": mcp }),
                Duration::from_secs(600),
            )?;
            let sid = new
                .get("sessionId")
                .and_then(Value::as_str)
                .ok_or("The agent opened no session.")?;
            let _ = session.id.set(sid.to_string());
            Ok::<_, String>(json!({ "agent": init.get("agentInfo"), "session": new }))
        })();
        match opened {
            Ok(info) => {
                let key = self.next.fetch_add(1, Ordering::SeqCst) + 1;
                {
                    let mut meta = session.meta.lock().unwrap();
                    meta["key"] = key.into();
                    meta["started"] = crate::watch::unix_now().into();
                }
                // Before anything the agent sent while it opened the session.
                session.log.first(json!({ "kind": "opened", "info": info }));
                self.open.lock().unwrap().insert(key, session);
                Ok((key, info))
            }
            Err(e) => {
                session.kill();
                // Give the reader a moment to collect why it stopped.
                std::thread::sleep(Duration::from_millis(200));
                let tail = session.tail(8);
                Err(if tail.is_empty() {
                    e
                } else {
                    format!("{e}\n{tail}")
                })
            }
        }
    }

    fn get(&self, key: u32) -> Result<Arc<Session>, String> {
        self.open
            .lock()
            .unwrap()
            .get(&key)
            .cloned()
            .ok_or_else(|| CLOSED.into())
    }

    /// The open sessions, newest first: their `meta`, and whether each is
    /// working or has stopped.
    pub fn list(&self) -> Vec<Value> {
        let mut all: Vec<Value> = self
            .open
            .lock()
            .unwrap()
            .values()
            .map(|s| {
                let mut m = s.meta.lock().unwrap().clone();
                m["busy"] = s.busy.load(Ordering::SeqCst).into();
                m["ended"] = s.gone.load(Ordering::SeqCst).into();
                m
            })
            .collect();
        all.sort_by_key(|m| std::cmp::Reverse(m["key"].as_u64().unwrap_or(0)));
        all
    }

    /// The events of session `key` from number `after` on, without waiting.
    #[cfg(test)]
    fn events(&self, key: u32, after: u64) -> Result<Value, String> {
        Ok(self.get(key)?.since(after))
    }

    /// The events of session `key` from number `after` on: `events`, `next`
    /// (the number to ask for next), `gap` (some were dropped), `busy`,
    /// `ended`. Waits up to `limit` for one when there are none yet.
    pub async fn wait(&self, key: u32, after: u64, limit: Duration) -> Result<Value, String> {
        let s = self.get(key)?;
        Ok(s.log.wait(after, limit, || s.state()).await)
    }

    /// Sends a message. The answer streams as `update` events and ends with
    /// a `turn` event; one turn runs at a time.
    pub fn prompt(&self, key: u32, text: &str) -> Result<(), String> {
        let s = self.get(key)?;
        if s.busy.swap(true, Ordering::SeqCst) {
            return Err("The agent is still working on the last message.".into());
        }
        {
            let mut meta = s.meta.lock().unwrap();
            if meta["title"].as_str().unwrap_or_default().is_empty() {
                meta["title"] = text
                    .split_whitespace()
                    .collect::<Vec<_>>()
                    .join(" ")
                    .chars()
                    .take(60)
                    .collect::<String>()
                    .into();
            }
        }
        s.emit(json!({ "kind": "prompt", "text": text }));
        let rx = s.call(
            "session/prompt",
            json!({ "sessionId": s.sid(), "prompt": [{ "type": "text", "text": text }] }),
        );
        let t0 = std::time::Instant::now();
        std::thread::spawn(move || {
            let mut ev = match rx.recv() {
                Ok(Ok(r)) => {
                    json!({ "kind": "turn", "stopReason": r.get("stopReason"), "usage": r.get("usage") })
                }
                Ok(Err(e)) => json!({ "kind": "turn", "error": e }),
                Err(_) => json!({ "kind": "turn", "error": STOPPED }),
            };
            // When and how long, for the line under the answer; a reader that
            // comes later cannot time it itself.
            ev["ms"] = (t0.elapsed().as_millis() as u64).into();
            ev["at"] = crate::journal::now_secs().into();
            s.busy.store(false, Ordering::SeqCst);
            s.emit(ev);
        });
        Ok(())
    }

    /// Answers permission request `id` with option `option`, or declines it
    /// as cancelled when `option` is `None`.
    pub fn answer(&self, key: u32, id: &Value, option: Option<&str>) -> Result<(), String> {
        let s = self.get(key)?;
        {
            let mut asks = s.asks.lock().unwrap();
            let Some(i) = asks.iter().position(|a| a == id) else {
                return Err("That question is no longer open.".into());
            };
            asks.remove(i);
        }
        let outcome = match option {
            Some(o) => json!({ "outcome": "selected", "optionId": o }),
            None => json!({ "outcome": "cancelled" }),
        };
        s.reply(id, outcome)?;
        s.emit(json!({ "kind": "answered", "id": id, "option": option }));
        Ok(())
    }

    /// Stops the running turn. Open permission requests are answered as
    /// cancelled first, as the protocol requires.
    pub fn cancel(&self, key: u32) -> Result<(), String> {
        let s = self.get(key)?;
        let asks: Vec<Value> = s.asks.lock().unwrap().drain(..).collect();
        for id in &asks {
            let _ = s.reply(id, json!({ "outcome": "cancelled" }));
            s.emit(json!({ "kind": "answered", "id": id, "option": null }));
        }
        s.send(&json!({ "jsonrpc": "2.0", "method": "session/cancel", "params": { "sessionId": s.sid() } }))
    }

    /// Sets a select config option (mode, model, thinking level) and returns
    /// the agent's `configOptions` after the change.
    pub fn set_option(&self, key: u32, option: &str, value: &str) -> Result<Value, String> {
        let s = self.get(key)?;
        let r = s.call_wait(
            "session/set_config_option",
            json!({ "sessionId": s.sid(), "configId": option, "type": "id", "value": value }),
            Duration::from_secs(30),
        )?;
        Ok(r.get("configOptions").cloned().unwrap_or(Value::Null))
    }

    /// Ends the agent of session `key`; its `exit` event follows.
    pub fn close(&self, key: u32) {
        let s = self.open.lock().unwrap().remove(&key);
        if let Some(s) = s {
            std::thread::spawn(move || s.kill());
        }
    }

    /// Ends every agent, for the app's exit.
    pub fn close_all(&self) {
        let all: Vec<_> = self.open.lock().unwrap().drain().map(|(_, s)| s).collect();
        for s in all {
            s.kill();
        }
    }
}

/// The servers of `mcp` an agent takes: ACP requires stdio of every agent,
/// and `http` and `sse` only of one whose `initialize` answer says so.
fn usable_mcp(mcp: &[Value], init: &Value) -> Vec<Value> {
    let caps = &init["agentCapabilities"]["mcpCapabilities"];
    mcp.iter()
        .filter(|m| match m["type"].as_str() {
            Some(t @ ("http" | "sse")) => caps[t] == true,
            _ => true,
        })
        .cloned()
        .collect()
}

#[cfg(all(test, unix))]
mod tests {
    #[test]
    fn a_reader_waits_for_the_next_event_and_resumes_by_number() {
        let host = Host::default();
        let (key, _) = start(&host);
        let rt = tokio::runtime::Builder::new_current_thread()
            .enable_time()
            .build()
            .unwrap();
        let first = rt
            .block_on(host.wait(key, 0, Duration::from_secs(1)))
            .unwrap();
        assert_eq!(first["events"][0]["kind"], "opened");
        let next = first["next"].as_u64().unwrap();
        let t = Instant::now();
        let none = rt
            .block_on(host.wait(key, next, Duration::from_millis(150)))
            .unwrap();
        assert!(
            none["events"].as_array().unwrap().is_empty()
                && t.elapsed() >= Duration::from_millis(150)
        );
        host.prompt(key, "do it").unwrap();
        let more = rt
            .block_on(host.wait(key, next, Duration::from_secs(5)))
            .unwrap();
        assert_eq!(more["events"][0]["kind"], "prompt");
        assert_eq!(more["busy"], true);
        host.close(key);
        assert_eq!(
            rt.block_on(host.wait(key, 0, Duration::from_secs(1)))
                .unwrap_err(),
            CLOSED
        );
    }

    use super::*;
    use std::time::Instant;

    /// A stand-in agent: answers the handshake, and for a prompt streams a
    /// chunk and a tool call, asks permission and ends the turn with the
    /// option chosen. "please exit" makes it fail with a message on stderr.
    const FAKE: &str = r#"
while IFS= read -r line; do
  id=$(printf '%s' "$line" | sed -n 's/.*"id":\([0-9][0-9]*\).*/\1/p')
  case "$line" in
    *please\ exit*) echo "boom: no model" >&2; exit 3;;
    *'"method":"initialize"'*) printf '{"jsonrpc":"2.0","id":%s,"result":{"protocolVersion":1,"agentInfo":{"name":"fake"}}}\n' "$id";;
    *'"method":"session/new"'*) printf '{"jsonrpc":"2.0","id":%s,"result":{"sessionId":"s1","modes":{"currentModeId":"default"}}}\n' "$id";;
    *'"method":"session/set_config_option"'*) printf '{"jsonrpc":"2.0","id":%s,"result":{"configOptions":[{"id":"mode","currentValue":"plan"}]}}\n' "$id";;
    *'"method":"session/prompt"'*)
      turn=$id
      printf '{"jsonrpc":"2.0","method":"session/update","params":{"sessionId":"s1","update":{"sessionUpdate":"agent_message_chunk","content":{"type":"text","text":"hi"}}}}\n'
      printf '{"jsonrpc":"2.0","method":"session/update","params":{"sessionId":"s1","update":{"sessionUpdate":"tool_call_update","toolCallId":"t1","rawOutput":{"trace":1},"content":[]}}}\n'
      printf '{"jsonrpc":"2.0","id":7,"method":"fs/read_text_file","params":{"path":"x"}}\n'
      printf '{"jsonrpc":"2.0","id":0,"method":"session/request_permission","params":{"sessionId":"s1","toolCall":{"toolCallId":"t1","rawOutput":1},"options":[{"optionId":"ok","name":"Allow","kind":"allow_once"}]}}\n';;
    *'"optionId":"ok"'*) printf '{"jsonrpc":"2.0","id":%s,"result":{"stopReason":"end_turn"}}\n' "$turn";;
    *'"outcome":"cancelled"'*) printf '{"jsonrpc":"2.0","id":%s,"result":{"stopReason":"cancelled"}}\n' "$turn";;
    *'"error"'*) echo "client said: $line" >&2;;
  esac
done
"#;

    fn start(host: &Host) -> (u32, Value) {
        let spec = Spec {
            mcp: Vec::new(),
            program: "sh".into(),
            args: vec!["-c".into(), FAKE.into()],
            env: Vec::new(),
            cwd: std::env::temp_dir(),
            path: std::env::var("PATH").unwrap_or_default(),
        };
        host.start(&spec, json!({ "name": "fake" }))
            .expect("the fake agent starts")
    }

    fn all(host: &Host, key: u32) -> Vec<Value> {
        host.events(key, 0).unwrap()["events"]
            .as_array()
            .unwrap()
            .clone()
    }

    fn wait_for(host: &Host, key: u32, kind: &str) -> Value {
        let end = Instant::now() + Duration::from_secs(5);
        while Instant::now() < end {
            if let Some(v) = all(host, key).into_iter().find(|v| v["kind"] == kind) {
                return v;
            }
            std::thread::sleep(Duration::from_millis(10));
        }
        panic!("no {kind} event in {:?}", all(host, key));
    }

    #[test]
    fn a_turn_streams_asks_and_ends_with_the_chosen_option() {
        let host = Host::default();
        let (key, info) = start(&host);
        assert_eq!(info["agent"]["name"], "fake");
        assert_eq!(info["session"]["sessionId"], "s1");
        host.prompt(key, "do it").unwrap();
        assert!(host.prompt(key, "again").is_err(), "one turn at a time");
        let ask = wait_for(&host, key, "permission");
        assert_eq!(ask["options"][0]["optionId"], "ok");
        assert!(ask["toolCall"].get("rawOutput").is_none());
        host.answer(key, &ask["id"], Some("ok")).unwrap();
        assert!(
            host.answer(key, &ask["id"], Some("ok")).is_err(),
            "answered once"
        );
        let turn = wait_for(&host, key, "turn");
        assert_eq!(turn["stopReason"], "end_turn");
        let ev = all(&host, key);
        let kinds: Vec<&str> = ev.iter().map(|v| v["kind"].as_str().unwrap()).collect();
        assert_eq!(
            kinds,
            [
                "opened",
                "prompt",
                "update",
                "update",
                "permission",
                "answered",
                "turn"
            ]
        );
        assert_eq!(ev[0]["info"]["session"]["sessionId"], "s1");
        assert_eq!(ev[2]["update"]["content"]["text"], "hi");
        assert!(ev[3]["update"].get("rawOutput").is_none());
        let list = host.list();
        assert_eq!(
            (list[0]["title"].as_str(), list[0]["name"].as_str()),
            (Some("do it"), Some("fake"))
        );
        host.prompt(key, "and again").unwrap();
        host.close(key);
        assert!(host.list().is_empty());
    }

    #[test]
    fn cancel_declines_open_questions_and_ends_the_turn() {
        let host = Host::default();
        let (key, _) = start(&host);
        host.prompt(key, "do it").unwrap();
        wait_for(&host, key, "permission");
        host.cancel(key).unwrap();
        assert_eq!(wait_for(&host, key, "turn")["stopReason"], "cancelled");
        assert_eq!(wait_for(&host, key, "answered")["option"], Value::Null);
        host.close(key);
        assert!(host.prompt(key, "x").is_err(), "closed");
    }

    #[test]
    fn options_change_through_the_agent() {
        let host = Host::default();
        let (key, _) = start(&host);
        let opts = host.set_option(key, "mode", "plan").unwrap();
        assert_eq!(opts[0]["currentValue"], "plan");
        host.close(key);
    }

    #[test]
    fn an_agent_that_dies_reports_why() {
        let host = Host::default();
        let (key, _) = start(&host);
        host.prompt(key, "please exit").unwrap();
        let exit = wait_for(&host, key, "exit");
        assert_eq!(exit["code"], 3);
        assert!(exit["stderr"].as_str().unwrap().contains("boom: no model"));
        assert_eq!(wait_for(&host, key, "turn")["error"], STOPPED);
        assert_eq!(host.events(key, 0).unwrap()["ended"], true);
    }

    #[test]
    fn a_start_failure_carries_the_agents_stderr() {
        let host = Host::default();
        let spec = Spec {
            mcp: Vec::new(),
            program: "sh".into(),
            args: vec!["-c".into(), "echo 'no such model' >&2; exit 1".into()],
            env: Vec::new(),
            cwd: std::env::temp_dir(),
            path: std::env::var("PATH").unwrap_or_default(),
        };
        let err = host.start(&spec, json!({})).unwrap_err();
        assert!(
            err.contains(STOPPED) && err.contains("no such model"),
            "{err}"
        );
    }

    #[test]
    fn an_agent_gets_http_servers_only_when_it_says_it_takes_them() {
        let mcp = vec![
            json!({ "type": "http", "name": "tachyon", "url": "http://h/mcp", "headers": [] }),
            json!({ "name": "local", "command": "x", "args": [], "env": [] }),
        ];
        let names = |init: Value| -> Vec<String> {
            usable_mcp(&mcp, &init)
                .iter()
                .map(|m| m["name"].as_str().unwrap().to_string())
                .collect()
        };
        assert_eq!(names(json!({})), ["local"]);
        assert_eq!(
            names(json!({ "agentCapabilities": { "mcpCapabilities": { "http": true } } })),
            ["tachyon", "local"]
        );
    }
}
