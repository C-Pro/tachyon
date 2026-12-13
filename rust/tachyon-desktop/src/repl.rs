//! A sandboxed JavaScript REPL for the on-phone agent (QuickJS-NG via `rquickjs`).
//!
//! The model writes small scripts instead of calling one tool per step: it
//! reads files, loops, and asks itself a question with `llm(prompt)`. One
//! engine lives on its own thread for the life of the `Repl`, so globals
//! persist between runs: `var x = 1` in one run is visible in the next.
//! Top-level `let`/`const` persist too, but cannot be declared twice; use
//! `var` or plain assignment to redefine.
//!
//! Globals: `print`/`console.log`, `readFile`, `writeFile`, `listFiles`,
//! `llm`, `finish`. Files are limited to the job's workspace folder.
//!
//! Limits: 64 MB of heap, 512 KB of stack, a wall-clock budget of JS time
//! (time inside `llm()` does not count), a cancel flag, 24 `llm()` calls per
//! job. There is no network, no timers, no modules and no event loop:
//! promise callbacks only run when a later job starts. Out of memory is not
//! recoverable inside QuickJS, so that one case drops all variables.

use rquickjs::{Context, Ctx, Exception, Function, Object, Runtime, Value, context::EvalOptions};
use std::cell::RefCell;
use std::path::{Component, Path, PathBuf};
use std::rc::Rc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

const MEMORY_LIMIT: usize = 64 * 1024 * 1024;
const STACK_LIMIT: usize = 512 * 1024;
const THREAD_STACK: usize = 8 * 1024 * 1024;
const MAX_LLM_CALLS: usize = 24;
const MAX_READ: u64 = 2 * 1024 * 1024;
const PRINT_CAP: usize = 200_000;
const VALUE_CAP: usize = 100_000;
const CUT: &str = "... (cut)";

pub type LlmFn = Arc<dyn Fn(String) -> Result<String, String> + Send + Sync>;

pub struct Job {
    pub code: String,
    /// Set as global string variables before `code` runs (names like `prompt`, `$1`, `$2`).
    pub vars: Vec<(String, String)>,
    /// The workspace folder for readFile / writeFile / listFiles.
    pub dir: PathBuf,
    /// Set by the user's Stop: the running script must stop soon (interrupt handler).
    pub cancel: Arc<AtomicBool>,
    /// The model, for `llm(prompt)`: blocking, called on the JS thread, returns the answer text.
    pub llm: LlmFn,
    /// JS time allowed, not counting the time spent inside llm() calls.
    pub limit: Duration,
}

#[derive(Debug, Default, Clone, PartialEq)]
pub struct Out {
    /// What print / console.log wrote, lines joined with '\n'.
    pub printed: String,
    /// The completion value of the script, formatted; None when undefined.
    pub value: Option<String>,
    /// An uncaught exception or limit: "Error: message" plus the JS stack if any;
    /// "Stopped." on cancel; "The script ran longer than N s." on timeout;
    /// "The script used more than 64 MB." on the memory limit.
    pub error: Option<String>,
    /// The text given to finish(text), if the script called it.
    pub finished: Option<String>,
    pub llm_calls: usize,
}

struct Msg {
    job: Job,
    reply: tokio::sync::oneshot::Sender<Out>,
}

/// The engine handle. The worker thread starts on the first `run`.
pub struct Repl {
    tx: Mutex<Option<mpsc::Sender<Msg>>>,
}

impl Default for Repl {
    fn default() -> Self {
        Self::new()
    }
}

impl Repl {
    pub fn new() -> Self {
        Repl {
            tx: Mutex::new(None),
        }
    }

    pub async fn run(&self, job: Job) -> Out {
        let (reply, rx) = tokio::sync::oneshot::channel();
        let sent = {
            // The lock covers only the send; never held across an await.
            let mut slot = self.tx.lock().unwrap_or_else(|e| e.into_inner());
            if slot.is_none() {
                *slot = spawn_worker();
            }
            match slot.as_ref() {
                Some(tx) => tx.send(Msg { job, reply }).is_ok(),
                None => false,
            }
        };
        if sent && let Ok(out) = rx.await {
            return out;
        }
        // The worker is gone (panic, or the thread could not start); the next
        // run starts a fresh engine, with all variables lost.
        *self.tx.lock().unwrap_or_else(|e| e.into_inner()) = None;
        Out {
            error: Some(
                "The script engine crashed and was restarted; all variables are lost. Run the code again."
                    .into(),
            ),
            ..Out::default()
        }
    }
}

fn spawn_worker() -> Option<mpsc::Sender<Msg>> {
    let (tx, rx) = mpsc::channel::<Msg>();
    std::thread::Builder::new()
        .name("repl".into())
        .stack_size(THREAD_STACK)
        .spawn(move || worker(rx))
        .ok()?;
    Some(tx)
}

#[derive(Clone, Copy, PartialEq)]
enum Stop {
    Cancel,
    Timeout,
}

/// Per-job data shared between the Rust callbacks and the interrupt handler.
struct State {
    dir: PathBuf,
    llm: Option<LlmFn>,
    cancel: Arc<AtomicBool>,
    /// None means no time limit (the sum overflowed).
    deadline: Option<Instant>,
    stop: Option<Stop>,
    printed: String,
    printed_chars: usize,
    print_cut: bool,
    finished: Option<String>,
    calls: usize,
}

type Shared = Rc<RefCell<State>>;

impl State {
    fn idle() -> Self {
        State {
            dir: PathBuf::new(),
            llm: None,
            cancel: Arc::new(AtomicBool::new(false)),
            deadline: None,
            stop: None,
            printed: String::new(),
            printed_chars: 0,
            print_cut: false,
            finished: None,
            calls: 0,
        }
    }
}

fn worker(rx: mpsc::Receiver<Msg>) {
    let Ok(rt) = Runtime::new() else { return };
    rt.set_memory_limit(MEMORY_LIMIT);
    rt.set_max_stack_size(STACK_LIMIT);
    let state: Shared = Rc::new(RefCell::new(State::idle()));
    {
        let s = state.clone();
        // A sticky decision: once a stop reason is set the script cannot catch
        // its way out, because the handler keeps answering "interrupt".
        rt.set_interrupt_handler(Some(Box::new(move || {
            let Ok(mut s) = s.try_borrow_mut() else {
                return false;
            };
            if s.stop.is_none() {
                if s.cancel.load(Ordering::Relaxed) {
                    s.stop = Some(Stop::Cancel);
                } else if s.deadline.is_some_and(|d| Instant::now() >= d) {
                    s.stop = Some(Stop::Timeout);
                }
            }
            s.stop.is_some()
        })));
    }
    let Some(mut ctx) = new_context(&rt, &state) else {
        return;
    };
    for Msg { job, reply } in rx {
        let limit = job.limit;
        let (out, reset) = run_job(&ctx, &state, job, limit);
        if reset {
            // QuickJS keeps whatever the script held when memory ran out;
            // starting from a clean context is the only way the next job
            // has room to run.
            drop(ctx);
            rt.run_gc();
            match new_context(&rt, &state) {
                Some(c) => ctx = c,
                None => return,
            }
        }
        let _ = reply.send(out);
    }
}

fn new_context(rt: &Runtime, state: &Shared) -> Option<Context> {
    let ctx = Context::full(rt).ok()?;
    let ok = ctx.with(|ctx| install(&ctx, state).is_ok());
    ok.then_some(ctx)
}

/// Exception that scripts can catch: a real `Error` object with this message.
fn throw(ctx: &Ctx<'_>, msg: &str) -> rquickjs::Error {
    Exception::throw_message(ctx, msg)
}

fn install<'js>(ctx: &Ctx<'js>, st: &Shared) -> rquickjs::Result<()> {
    let g = ctx.globals();

    let s = st.clone();
    g.set(
        "__print",
        Function::new(ctx.clone(), move |line: String| {
            let mut s = s.borrow_mut();
            if s.print_cut {
                return;
            }
            let sep = usize::from(s.printed_chars > 0);
            let room = PRINT_CAP.saturating_sub(s.printed_chars + sep);
            let n = line.chars().count();
            if sep == 1 {
                s.printed.push('\n');
            }
            if n > room {
                s.printed.extend(line.chars().take(room));
                s.printed.push_str(CUT);
                s.print_cut = true;
            } else {
                s.printed.push_str(&line);
            }
            s.printed_chars += sep + n.min(room);
        })?,
    )?;

    let s = st.clone();
    g.set(
        "__readFile",
        Function::new(ctx.clone(), move |ctx: Ctx<'_>, path: String| {
            let dir = s.borrow().dir.clone();
            read_file(&dir, &path).map_err(|e| throw(&ctx, &e))
        })?,
    )?;

    let s = st.clone();
    g.set(
        "__writeFile",
        Function::new(
            ctx.clone(),
            move |ctx: Ctx<'_>, path: String, text: String| {
                let dir = s.borrow().dir.clone();
                write_file(&dir, &path, &text).map_err(|e| throw(&ctx, &e))
            },
        )?,
    )?;

    let s = st.clone();
    g.set(
        "__listFiles",
        Function::new(ctx.clone(), move |ctx: Ctx<'_>, path: String| {
            let dir = s.borrow().dir.clone();
            list_files(&dir, &path).map_err(|e| throw(&ctx, &e))
        })?,
    )?;

    let s = st.clone();
    g.set(
        "__llm",
        Function::new(ctx.clone(), move |ctx: Ctx<'_>, prompt: String| {
            // No borrow may be held while the model runs: the interrupt
            // handler and print want the state, and the call can take minutes.
            let llm = {
                let mut s = s.borrow_mut();
                if s.calls >= MAX_LLM_CALLS {
                    return Err(throw(
                        &ctx,
                        &format!("llm() was called more than {MAX_LLM_CALLS} times in one run."),
                    ));
                }
                s.calls += 1;
                s.llm.clone()
            };
            let Some(llm) = llm else {
                return Err(throw(&ctx, "llm() is not available."));
            };
            let t = Instant::now();
            let r = llm(prompt);
            // The model's time is not the script's: move the deadline by it.
            let spent = t.elapsed();
            {
                let mut s = s.borrow_mut();
                s.deadline = s.deadline.map(|d| d.checked_add(spent).unwrap_or(d));
            }
            r.map_err(|e| throw(&ctx, &e))
        })?,
    )?;

    let s = st.clone();
    g.set(
        "__finish",
        Function::new(ctx.clone(), move |text: String| {
            s.borrow_mut().finished = Some(text);
        })?,
    )?;

    ctx.eval::<(), _>(PRELUDE)?;
    Ok(())
}

/// The JS side: formatting and argument coercion. Native functions only take
/// strings, so the wrappers turn whatever the model passes into text first.
const PRELUDE: &str = r#"
(function () {
  var g = globalThis;
  function fmt(v) {
    if (typeof v === "string") return v;
    if (v === undefined) return "undefined";
    if (v === null || typeof v === "number" || typeof v === "boolean") return String(v);
    if (typeof v === "function") return "[function " + (v.name || "anonymous") + "]";
    if (typeof v === "object") {
      try {
        var s = JSON.stringify(v, null, 1);
        if (typeof s === "string") return s;
      } catch (e) {}
    }
    try { return String(v); } catch (e) { return "[unprintable]"; }
  }
  function errfmt(e) {
    if (e !== null && typeof e === "object" && "message" in e) {
      var s = String(e.name || "Error") + ": " + String(e.message);
      if (e.stack) s += "\n" + String(e.stack).replace(/\s+$/, "");
      return s;
    }
    return "Error: " + fmt(e);
  }
  var print = function () {
    var a = [];
    for (var i = 0; i < arguments.length; i++) a.push(fmt(arguments[i]));
    g.__print(a.join(" "));
  };
  g.__fmt = fmt;
  g.__errfmt = errfmt;
  g.print = print;
  g.console = { log: print, info: print, warn: print, error: print };
  g.readFile = function (p) { return g.__readFile(String(p)); };
  g.writeFile = function (p, t) { g.__writeFile(String(p), String(t)); };
  g.listFiles = function (p) { return g.__listFiles(p === undefined ? "." : String(p)); };
  g.llm = function (p) { return g.__llm(String(p)); };
  g.finish = function (t) { g.__finish(String(t)); };
})();
"#;

fn cap(mut s: String, max_chars: usize) -> String {
    if let Some((i, _)) = s.char_indices().nth(max_chars) {
        s.truncate(i);
        s.push_str(CUT);
    }
    s
}

fn secs(d: Duration) -> String {
    let s = d.as_secs_f64();
    if s.fract() == 0.0 {
        format!("{s:.0}")
    } else {
        format!("{s:.1}")
    }
}

/// Runs one job. The bool asks the worker to rebuild the context.
fn run_job(ctx: &Context, st: &Shared, job: Job, limit: Duration) -> (Out, bool) {
    {
        let mut s = st.borrow_mut();
        *s = State::idle();
        s.dir = job.dir;
        s.llm = Some(job.llm);
        s.cancel = job.cancel;
        s.deadline = Instant::now().checked_add(limit);
    }
    let code = job.code;
    let vars = job.vars;

    // Err carries the formatted JS exception; Ok the formatted completion value.
    let (res, oom): (Result<Option<String>, String>, bool) = ctx.with(|ctx| {
        let run = || -> rquickjs::Result<Option<String>> {
            let g = ctx.globals();
            for (k, v) in &vars {
                g.set(k.as_str(), v.as_str())?;
            }
            // Sloppy mode: the default is strict, where `x = 1` without `var`
            // throws, which would trip the model for no benefit.
            let mut opts = EvalOptions::default();
            opts.strict = false;
            opts.filename = Some("repl".into());
            let v: Value = ctx.eval_with_options(redeclarable(&code), opts)?;
            if v.is_undefined() {
                return Ok(None);
            }
            let fmt: Function = g.get("__fmt")?;
            let s: String = fmt.call((v,))?;
            Ok(Some(cap(s, VALUE_CAP)))
        };
        match run() {
            Ok(v) => (Ok(v), false),
            Err(e) => {
                let mut oom = matches!(e, rquickjs::Error::Allocation);
                let text = if matches!(e, rquickjs::Error::Exception) {
                    let ex = ctx.catch();
                    describe(&ctx, ex)
                } else {
                    e.to_string()
                };
                oom |= text.contains("out of memory");
                (Err(text), oom)
            }
        }
    });

    let mut s = st.borrow_mut();
    let stop = s.stop;
    let mut reset = false;
    let (value, error) = match (res, stop) {
        (_, Some(Stop::Cancel)) => (None, Some("Stopped.".to_string())),
        (_, Some(Stop::Timeout)) => (
            None,
            Some(format!("The script ran longer than {} s.", secs(limit))),
        ),
        (Err(_), None) if oom => {
            reset = true;
            (
                None,
                Some("The script used more than 64 MB. All variables were cleared.".to_string()),
            )
        }
        (Err(e), None) => (None, Some(cap(e, 4_000))),
        (Ok(v), None) => (v, None),
    };
    let mut printed = std::mem::take(&mut s.printed);
    if s.print_cut && !printed.ends_with(CUT) {
        printed.push_str(CUT);
    }
    let out = Out {
        printed,
        value,
        error,
        finished: s.finished.take(),
        llm_calls: s.calls,
    };
    // Drop the job's closures and handles now rather than at the next job.
    *s = State::idle();
    (out, reset)
}

/// "Name: message" plus the stack, via the prelude; falls back to a bare string
/// when even that fails (for example, out of memory while formatting).
/// Top-level `const` and `let` become `var`, as a browser console allows:
/// a global lexical name stays declared even when the run that declared it
/// threw, so a model that fixes a typo and runs the same code again would
/// otherwise get "redeclaration" forever. Only a declaration that starts a line
/// outside any bracket, string, template or comment is changed.
fn redeclarable(code: &str) -> String {
    let b = code.as_bytes();
    let mut out = String::with_capacity(code.len());
    // `code[..copied]` is in `out` already.
    let mut copied = 0;
    let (mut depth, mut i, mut line_start) = (0i32, 0usize, true);
    // The bracket depth at which each open `${` of a template started.
    let mut templates: Vec<i32> = Vec::new();
    let mut in_template = false;
    while i < b.len() {
        let c = b[i];
        if in_template {
            match c {
                b'\\' => i += 1,
                b'`' => in_template = false,
                b'$' if b.get(i + 1) == Some(&b'{') => {
                    templates.push(depth);
                    depth += 1;
                    in_template = false;
                    i += 1;
                }
                _ => {}
            }
            i += 1;
            continue;
        }
        match c {
            b'/' if b.get(i + 1) == Some(&b'/') => {
                i = code[i..].find('\n').map_or(b.len(), |e| i + e);
                continue;
            }
            b'/' if b.get(i + 1) == Some(&b'*') => {
                i = code[i + 2..].find("*/").map_or(b.len(), |e| i + 4 + e);
                continue;
            }
            b'"' | b'\'' => {
                i += 1;
                while i < b.len() && b[i] != c && b[i] != b'\n' {
                    i += if b[i] == b'\\' { 2 } else { 1 };
                }
                i += 1;
                line_start = false;
                continue;
            }
            b'\n' | b';' => {
                line_start = true;
                i += 1;
                continue;
            }
            b' ' | b'\t' | b'\r' => {
                i += 1;
                continue;
            }
            _ => {}
        }
        if line_start && depth == 0 {
            for kw in ["const", "let"] {
                let end = i + kw.len();
                if code[i..].starts_with(kw)
                    && b.get(end)
                        .is_some_and(|n| n.is_ascii_whitespace() || matches!(n, b'{' | b'['))
                {
                    out.push_str(&code[copied..i]);
                    out.push_str("var");
                    copied = end;
                    i = end;
                    break;
                }
            }
        }
        line_start = false;
        match b.get(i) {
            Some(b'`') => in_template = true,
            Some(b'(' | b'[' | b'{') => depth += 1,
            Some(b')' | b']' | b'}') => {
                depth -= 1;
                if templates.last() == Some(&depth) {
                    templates.pop();
                    in_template = true;
                }
            }
            _ => {}
        }
        i += 1;
    }
    out.push_str(&code[copied.min(code.len())..]);
    out
}

fn describe<'js>(ctx: &Ctx<'js>, ex: Value<'js>) -> String {
    let f: rquickjs::Result<Function> = ctx.globals().get("__errfmt");
    if let Ok(f) = f
        && let Ok(s) = f.call::<_, String>((ex.clone(),))
    {
        return s;
    }
    match ex
        .as_object()
        .and_then(|o: &Object| o.get::<_, String>("message").ok())
    {
        Some(m) => format!("Error: {m}"),
        None => "Error".into(),
    }
}

/// Maps a script path to a real one inside `dir`. Lexical rules like the
/// phone agent's (relative, no `..`), plus symlinks: the deepest existing
/// ancestor is resolved and must still be under the resolved workspace.
fn inside(dir: &Path, rel: &str) -> Result<PathBuf, String> {
    let rel = rel.trim();
    let outside = || format!("{rel} is outside the workspace; use a path relative to it.");
    let mut tail = PathBuf::new();
    for c in Path::new(if rel.is_empty() { "." } else { rel }).components() {
        match c {
            Component::Normal(n) => tail.push(n),
            Component::CurDir => {}
            _ => return Err(outside()),
        }
    }
    let root = dir
        .canonicalize()
        .map_err(|e| format!("The workspace is not available: {e}"))?;
    let mut base = root.join(&tail);
    let mut rest = PathBuf::new();
    // symlink_metadata: a dangling symlink counts as existing, and then fails
    // to canonicalize, so a write cannot be steered through it.
    while base.symlink_metadata().is_err() {
        let Some(name) = base.file_name().map(|n| n.to_os_string()) else {
            return Err(outside());
        };
        let mut r = PathBuf::from(&name);
        if !rest.as_os_str().is_empty() {
            r.push(&rest);
        }
        rest = r;
        base.pop();
    }
    let real = base.canonicalize().map_err(|_| outside())?;
    if !real.starts_with(&root) {
        return Err(outside());
    }
    // join("") would leave a trailing slash that breaks file operations.
    Ok(if rest.as_os_str().is_empty() {
        real
    } else {
        real.join(rest)
    })
}

fn read_file(dir: &Path, rel: &str) -> Result<String, String> {
    let p = inside(dir, rel)?;
    let meta = std::fs::metadata(&p).map_err(|e| format!("Cannot read {rel}: {e}"))?;
    if !meta.is_file() {
        return Err(format!("{rel} is not a file."));
    }
    if meta.len() > MAX_READ {
        return Err(format!(
            "{rel} is {} bytes; readFile refuses files over {MAX_READ} bytes.",
            meta.len()
        ));
    }
    let bytes = std::fs::read(&p).map_err(|e| format!("Cannot read {rel}: {e}"))?;
    Ok(String::from_utf8_lossy(&bytes).into_owned())
}

fn write_file(dir: &Path, rel: &str, text: &str) -> Result<(), String> {
    // A fresh workspace may not exist yet; `inside` needs it to resolve.
    std::fs::create_dir_all(dir).map_err(|e| format!("The workspace is not available: {e}"))?;
    let p = inside(dir, rel)?;
    if let Some(parent) = p.parent() {
        std::fs::create_dir_all(parent).map_err(|e| format!("Cannot write {rel}: {e}"))?;
    }
    std::fs::write(&p, text).map_err(|e| format!("Cannot write {rel}: {e}"))
}

fn list_files(dir: &Path, rel: &str) -> Result<Vec<String>, String> {
    let p = inside(dir, rel)?;
    let mut names = Vec::new();
    for e in std::fs::read_dir(&p).map_err(|e| format!("Cannot list {rel}: {e}"))? {
        let e = e.map_err(|e| format!("Cannot list {rel}: {e}"))?;
        let mut n = e.file_name().to_string_lossy().into_owned();
        // Follow symlinks for the type, so a linked folder shows as one.
        if std::fs::metadata(e.path()).is_ok_and(|m| m.is_dir()) {
            n.push('/');
        }
        names.push(n);
    }
    names.sort();
    Ok(names)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tmp(name: &str) -> PathBuf {
        let d = std::env::temp_dir().join(format!(
            "repl-test-{name}-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map_or(0, |d| d.as_nanos())
        ));
        std::fs::create_dir_all(&d).unwrap();
        d
    }

    fn job(code: &str, dir: &Path) -> Job {
        Job {
            code: code.into(),
            vars: vec![],
            dir: dir.to_path_buf(),
            cancel: Arc::new(AtomicBool::new(false)),
            llm: Arc::new(|p| Ok(format!("<{p}>"))),
            limit: Duration::from_secs(10),
        }
    }

    #[tokio::test]
    async fn state_persists_and_objects_print_as_json() {
        let d = tmp("state");
        let r = Repl::new();
        let o = r.run(job("var n = 2", &d)).await;
        assert_eq!(o.error, None);
        assert_eq!(o.value, None);
        let o = r.run(job("n * 21", &d)).await;
        assert_eq!(o.value.as_deref(), Some("42"));
        let o = r
            .run(job(
                "print({a: 1}, 'x', undefined); console.log([1]); sloppy = 5",
                &d,
            ))
            .await;
        assert_eq!(o.error, None);
        assert_eq!(o.printed, "{\n \"a\": 1\n} x undefined\n[\n 1\n]");
        let o = r.run(job("(function f(){})", &d)).await;
        assert_eq!(o.value.as_deref(), Some("[function f]"));
        let o = r.run(job("let c = {}; c.c = c; c", &d)).await;
        assert_eq!(o.value.as_deref(), Some("[object Object]"));
    }

    #[tokio::test]
    async fn vars_are_globals() {
        let d = tmp("vars");
        let mut j = job("prompt.split(\"\\n\").length + $1.length", &d);
        j.vars = vec![
            ("prompt".into(), "a\nb\nc".into()),
            ("$1".into(), "xy".into()),
        ];
        let o = Repl::new().run(j).await;
        assert_eq!(o.error, None);
        assert_eq!(o.value.as_deref(), Some("5"));
    }

    #[tokio::test]
    async fn files_stay_inside_the_workspace() {
        let d = tmp("files");
        let r = Repl::new();
        let o = r
            .run(job(
                r#"writeFile("sub/a.txt", "hi"); writeFile("b.txt", "x");
                   print(readFile("sub/a.txt")); listFiles().join(",") + "|" + listFiles("sub").join(",")"#,
                &d,
            ))
            .await;
        assert_eq!(o.error, None);
        assert_eq!(o.printed, "hi");
        assert_eq!(o.value.as_deref(), Some("b.txt,sub/|a.txt"));
        let o = r
            .run(job(
                r#"var m = [];
                   for (var p of ["../etc", "/etc/passwd", "sub/../../x"]) {
                     try { readFile(p); m.push("read"); } catch (e) { m.push(e.message); }
                   }
                   try { writeFile("../w", "x"); } catch (e) { m.push(e instanceof Error); }
                   m.join("\n")"#,
                &d,
            ))
            .await;
        let v = o.value.unwrap();
        assert_eq!(v.matches("is outside the workspace").count(), 3, "{v}");
        assert!(v.ends_with("true"), "{v}");
        assert!(!d.parent().unwrap().join("w").exists());
        #[cfg(unix)]
        {
            let outside = tmp("secret");
            std::fs::write(outside.join("s.txt"), "s").unwrap();
            std::os::unix::fs::symlink(&outside, d.join("link")).unwrap();
            let o = r.run(job(r#"readFile("link/s.txt")"#, &d)).await;
            assert!(o.error.unwrap().contains("outside the workspace"));
            let o = r.run(job(r#"writeFile("link/n.txt", "x")"#, &d)).await;
            assert!(o.error.is_some());
            assert!(!outside.join("n.txt").exists());
        }
        std::fs::write(d.join("big"), vec![b'a'; 2 * 1024 * 1024 + 1]).unwrap();
        let o = r.run(job(r#"readFile("big")"#, &d)).await;
        assert!(o.error.unwrap().contains("refuses files over"));
    }

    #[tokio::test]
    async fn llm_calls_and_errors() {
        let d = tmp("llm");
        let r = Repl::new();
        let o = r.run(job(r#"llm("x") + llm("y")"#, &d)).await;
        assert_eq!(o.value.as_deref(), Some("<x><y>"));
        assert_eq!(o.llm_calls, 2);
        let mut j = job(r#"try { llm("x") } catch (e) { e.message }"#, &d);
        j.llm = Arc::new(|_| Err("model is down".into()));
        let o = r.run(j).await;
        assert_eq!(o.value.as_deref(), Some("model is down"));
        let mut j = job(r#"llm("x")"#, &d);
        j.llm = Arc::new(|_| Err("model is down".into()));
        let o = r.run(j).await;
        assert!(o.error.unwrap().starts_with("Error: model is down"));
        let o = r
            .run(job(r#"for (var i = 0; i < 30; i++) llm("x")"#, &d))
            .await;
        assert!(o.error.unwrap().contains("more than 24 times"));
        assert_eq!(o.llm_calls, 24);
    }

    #[tokio::test]
    async fn finish_records_text() {
        let d = tmp("finish");
        let o = Repl::new().run(job(r#"finish("done"); 1"#, &d)).await;
        assert_eq!(o.finished.as_deref(), Some("done"));
        assert_eq!(o.value.as_deref(), Some("1"));
    }

    #[tokio::test]
    async fn timeout_cancel_and_llm_time() {
        let d = tmp("limits");
        let r = Repl::new();
        let mut j = job("while(true){}", &d);
        j.limit = Duration::from_millis(200);
        let o = r.run(j).await;
        assert_eq!(
            o.error.as_deref(),
            Some("The script ran longer than 0.2 s.")
        );
        assert_eq!(r.run(job("1 + 1", &d)).await.value.as_deref(), Some("2"));

        // The script cannot swallow the interrupt.
        let mut j = job(
            "try { while(true){} } catch (e) {} finally { }; 'survived'",
            &d,
        );
        j.limit = Duration::from_millis(100);
        let o = r.run(j).await;
        assert!(o.error.is_some() && o.value.is_none());

        let j = job("while(true){}", &d);
        let flag = j.cancel.clone();
        std::thread::spawn(move || {
            std::thread::sleep(Duration::from_millis(100));
            flag.store(true, Ordering::Relaxed);
        });
        let o = r.run(j).await;
        assert_eq!(o.error.as_deref(), Some("Stopped."));
        assert_eq!(r.run(job("3", &d)).await.value.as_deref(), Some("3"));

        let mut j = job(r#"llm("slow") + "!""#, &d);
        j.limit = Duration::from_millis(200);
        j.llm = Arc::new(|p| {
            std::thread::sleep(Duration::from_millis(300));
            Ok(p)
        });
        let o = r.run(j).await;
        assert_eq!(o.error, None);
        assert_eq!(o.value.as_deref(), Some("slow!"));
    }

    #[tokio::test]
    async fn memory_limit_leaves_a_usable_engine() {
        let d = tmp("mem");
        let r = Repl::new();
        r.run(job("var keep = 7", &d)).await;
        let o = r
            .run(job(
                r#"let a=[]; while(true) a.push("x".repeat(1e6)+a.length)"#,
                &d,
            ))
            .await;
        let e = o.error.unwrap();
        assert!(e.starts_with("The script used more than 64 MB."), "{e}");
        let o = r.run(job("typeof keep + (1 + 1)", &d)).await;
        assert_eq!(o.error, None);
        assert_eq!(o.value.as_deref(), Some("undefined2"));
        // A deep recursion is an ordinary error, not a crash.
        let o = r.run(job("function f(){ return f() + 1 } f()", &d)).await;
        assert!(o.error.unwrap().contains("stack"));
        assert_eq!(r.run(job("5", &d)).await.value.as_deref(), Some("5"));
    }

    #[test]
    fn top_level_declarations_can_be_repeated() {
        let code = "const a = 1; let {b} = o\nfor (const x of y) { let z = `${ {k: 1}.k }const q`; }\n// const c\n'let s'\n  const d = [1]";
        assert_eq!(
            redeclarable(code),
            "var a = 1; var {b} = o\nfor (const x of y) { let z = `${ {k: 1}.k }const q`; }\n// const c\n'let s'\n  var d = [1]"
        );
        assert_eq!(redeclarable("letter = 1; constant"), "letter = 1; constant");
    }

    #[tokio::test]
    async fn a_failed_run_can_be_run_again() {
        let dir = tmp("again");
        let r = Repl::new();
        let code = "const t = 'ab'\nconst n = t.length\nnope\n";
        let first = r.run(job(code, &dir)).await;
        assert!(first.error.unwrap().contains("nope"));
        let second = r.run(job(&code.replace("nope", "n * 2"), &dir)).await;
        assert_eq!((second.error, second.value.as_deref()), (None, Some("4")));
    }

    #[tokio::test]
    async fn syntax_errors_and_output_caps() {
        let d = tmp("syntax");
        let r = Repl::new();
        let o = r.run(job("var = ;", &d)).await;
        assert!(o.error.unwrap().starts_with("SyntaxError"));
        let o = r.run(job("throw new Error('boom')", &d)).await;
        assert!(o.error.unwrap().starts_with("Error: boom"));
        let o = r
            .run(job(
                r#"for (var i=0;i<30;i++) print("x".repeat(10000)); "y".repeat(150000)"#,
                &d,
            ))
            .await;
        assert!(o.printed.ends_with("... (cut)"));
        assert_eq!(o.printed.chars().count(), 200_000 + 9);
        assert_eq!(o.value.unwrap().chars().count(), 100_000 + 9);
    }

    #[tokio::test]
    async fn worker_restarts_after_a_crash() {
        let d = tmp("crash");
        let r = Repl::new();
        let mut j = job(r#"llm("x")"#, &d);
        j.llm = Arc::new(|_| panic!("boom"));
        let o = r.run(j).await;
        assert!(o.error.unwrap().contains("restarted"));
        assert_eq!(r.run(job("1", &d)).await.value.as_deref(), Some("1"));
    }
}
