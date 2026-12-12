//! An ACP host: runs a coding agent (omp, Claude Code through its adapter)
//! as a child process and speaks the Agent Client Protocol to it, JSON-RPC
//! 2.0 with one message per line on stdin and stdout. Every session sends
//! its events to a [`Sink`] as JSON: the window renders them, and the same
//! events can travel to a phone. Nothing here knows about Tauri.
//!
//! Events, by `kind`:
//! - `update`: an ACP `session/update`, as the agent sent it (`update`), less
//!   the `rawOutput` of tool calls: a renderer reads `content`, and a shell
//!   tool's raw output carries a trace many times its size.
//! - `permission`: the agent asks before a tool call (`id`, `toolCall`,
//!   `options`); [`Host::answer`] replies.
//! - `turn`: a prompt ended, with `stopReason` and `usage`, or `error`.
//! - `exit`: the agent stopped, with its exit `code` and the end of `stderr`.
//!
//! The client offers the agent no file system or terminal: it uses its own
//! tools, and asks through `session/request_permission` where it wants to.

use serde_json::{Value, json};
use std::collections::{HashMap, VecDeque};
use std::io::{BufRead, BufReader, Write};
use std::path::PathBuf;
use std::process::{Child, ChildStdin, Command, Stdio};
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering};
use std::sync::mpsc::{self, RecvTimeoutError};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::Duration;

pub type Sink = Arc<dyn Fn(Value) + Send + Sync>;

/// How to start an agent.
pub struct Spec {
    pub program: String,
    pub args: Vec<String>,
    pub env: Vec<(String, String)>,
    pub cwd: PathBuf,
    /// `PATH` for the agent and the tools it runs.
    pub path: String,
}

const STOPPED: &str = "The agent has stopped.";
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
    sink: Sink,
}

impl Session {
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
                (self.sink)(json!({ "kind": "update", "update": update }));
            }
            (Some(_), None) => {}
            (Some("session/request_permission"), Some(id)) => {
                let mut call = msg["params"]["toolCall"].take();
                strip(&mut call);
                self.asks.lock().unwrap().push(id.clone());
                (self.sink)(json!({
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
    pub fn start(&self, spec: &Spec, sink: Sink) -> Result<(u32, Value), String> {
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
            sink,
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
            (s.sink)(json!({ "kind": "exit", "code": code, "stderr": s.tail(TAIL) }));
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
            let new = session.call_wait(
                "session/new",
                json!({ "cwd": spec.cwd, "mcpServers": [] }),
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
            .ok_or_else(|| "That agent session is closed.".into())
    }

    /// Sends a message. The answer streams as `update` events and ends with
    /// a `turn` event; one turn runs at a time.
    pub fn prompt(&self, key: u32, text: &str) -> Result<(), String> {
        let s = self.get(key)?;
        if s.busy.swap(true, Ordering::SeqCst) {
            return Err("The agent is still working on the last message.".into());
        }
        let rx = s.call(
            "session/prompt",
            json!({ "sessionId": s.sid(), "prompt": [{ "type": "text", "text": text }] }),
        );
        std::thread::spawn(move || {
            let ev = match rx.recv() {
                Ok(Ok(r)) => {
                    json!({ "kind": "turn", "stopReason": r.get("stopReason"), "usage": r.get("usage") })
                }
                Ok(Err(e)) => json!({ "kind": "turn", "error": e }),
                Err(_) => json!({ "kind": "turn", "error": STOPPED }),
            };
            s.busy.store(false, Ordering::SeqCst);
            (s.sink)(ev);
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
        s.reply(id, outcome)
    }

    /// Stops the running turn. Open permission requests are answered as
    /// cancelled first, as the protocol requires.
    pub fn cancel(&self, key: u32) -> Result<(), String> {
        let s = self.get(key)?;
        let asks: Vec<Value> = s.asks.lock().unwrap().drain(..).collect();
        for id in &asks {
            let _ = s.reply(id, json!({ "outcome": "cancelled" }));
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

#[cfg(all(test, unix))]
mod tests {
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

    fn start(host: &Host) -> (u32, Value, Arc<Mutex<Vec<Value>>>) {
        let events = Arc::new(Mutex::new(Vec::new()));
        let e = events.clone();
        let spec = Spec {
            program: "sh".into(),
            args: vec!["-c".into(), FAKE.into()],
            env: Vec::new(),
            cwd: std::env::temp_dir(),
            path: std::env::var("PATH").unwrap_or_default(),
        };
        let (key, info) = host
            .start(&spec, Arc::new(move |v| e.lock().unwrap().push(v)))
            .expect("the fake agent starts");
        (key, info, events)
    }

    fn wait_for(events: &Mutex<Vec<Value>>, kind: &str) -> Value {
        let end = Instant::now() + Duration::from_secs(5);
        while Instant::now() < end {
            if let Some(v) = events.lock().unwrap().iter().find(|v| v["kind"] == kind) {
                return v.clone();
            }
            std::thread::sleep(Duration::from_millis(10));
        }
        panic!("no {kind} event in {:?}", events.lock().unwrap());
    }

    #[test]
    fn a_turn_streams_asks_and_ends_with_the_chosen_option() {
        let host = Host::default();
        let (key, info, events) = start(&host);
        assert_eq!(info["agent"]["name"], "fake");
        assert_eq!(info["session"]["sessionId"], "s1");
        host.prompt(key, "do it").unwrap();
        assert!(host.prompt(key, "again").is_err(), "one turn at a time");
        let ask = wait_for(&events, "permission");
        assert_eq!(ask["options"][0]["optionId"], "ok");
        assert!(ask["toolCall"].get("rawOutput").is_none());
        host.answer(key, &ask["id"], Some("ok")).unwrap();
        assert!(
            host.answer(key, &ask["id"], Some("ok")).is_err(),
            "answered once"
        );
        let turn = wait_for(&events, "turn");
        assert_eq!(turn["stopReason"], "end_turn");
        let ev = events.lock().unwrap();
        let updates: Vec<&Value> = ev.iter().filter(|v| v["kind"] == "update").collect();
        assert_eq!(updates[0]["update"]["content"]["text"], "hi");
        assert!(updates[1]["update"].get("rawOutput").is_none());
        drop(ev);
        host.prompt(key, "and again").unwrap();
        host.close(key);
    }

    #[test]
    fn cancel_declines_open_questions_and_ends_the_turn() {
        let host = Host::default();
        let (key, _, events) = start(&host);
        host.prompt(key, "do it").unwrap();
        wait_for(&events, "permission");
        host.cancel(key).unwrap();
        assert_eq!(wait_for(&events, "turn")["stopReason"], "cancelled");
        host.close(key);
        assert!(host.prompt(key, "x").is_err(), "closed");
    }

    #[test]
    fn options_change_through_the_agent() {
        let host = Host::default();
        let (key, _, _) = start(&host);
        let opts = host.set_option(key, "mode", "plan").unwrap();
        assert_eq!(opts[0]["currentValue"], "plan");
        host.close(key);
    }

    #[test]
    fn an_agent_that_dies_reports_why() {
        let host = Host::default();
        let (key, _, events) = start(&host);
        host.prompt(key, "please exit").unwrap();
        let exit = wait_for(&events, "exit");
        assert_eq!(exit["code"], 3);
        assert!(exit["stderr"].as_str().unwrap().contains("boom: no model"));
        assert_eq!(wait_for(&events, "turn")["error"], STOPPED);
    }

    #[test]
    fn a_start_failure_carries_the_agents_stderr() {
        let host = Host::default();
        let spec = Spec {
            program: "sh".into(),
            args: vec!["-c".into(), "echo 'no such model' >&2; exit 1".into()],
            env: Vec::new(),
            cwd: std::env::temp_dir(),
            path: std::env::var("PATH").unwrap_or_default(),
        };
        let err = host.start(&spec, Arc::new(|_| {})).unwrap_err();
        assert!(
            err.contains(STOPPED) && err.contains("no such model"),
            "{err}"
        );
    }
}
