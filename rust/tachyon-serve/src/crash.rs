//! Crash bundles: written when the engine thread panics or fails to load.
//!
//! A bundle holds only operational data — version, backend, model id,
//! settings, the panic message, recent engine log lines and the time. Prompts,
//! completions and message text never enter it: the writer only sees fields
//! passed from the engine thread, and those are counts, ids and settings.
//!
//! The file goes to `$TACHYON_CRASH_DIR` (the desktop app points it at
//! `crashes/` in its data folder), else to the user's state directory on
//! Linux (`$XDG_STATE_HOME` or `~/.local/state`, then `tachyon/crashes`) and
//! to `tachyon-crashes` in the per-user temp directory elsewhere. Every crash
//! writes `crash-<unix>-<pid>-<n>.json` and refreshes `latest.json`, both by
//! temp file and rename, and only the newest [`KEEP`] bundles stay; the log
//! line `tachyon-engine: crash bundle written: <path>` names the file.
//!
//! Only a Rust panic or an engine error on the engine thread reaches a
//! bundle. A C++ abort (a Metal error raised from a completion handler, say)
//! or a SIGKILL ends the process first; the outer supervisor restarts it.

use std::collections::{BTreeMap, VecDeque};
use std::ffi::OsString;
use std::fmt::Arguments;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use serde::{Deserialize, Serialize};

/// Version of the crate that wrote the bundle.
pub const VERSION: &str = env!("CARGO_PKG_VERSION");
/// Directory to write bundles into; the desktop app sets it.
pub const DIR_ENV: &str = "TACHYON_CRASH_DIR";
/// The newest bundle, for a reader that does not want to list the folder.
pub const LATEST: &str = "latest.json";
/// Engine log lines kept for a bundle.
pub const LOG_LINES: usize = 64;
/// Total bytes of the kept log lines; the older lines go first.
pub const LOG_BYTES: usize = 16 * 1024;
/// Longest kept log line or panic text, in bytes; the rest is cut.
pub const LINE_BYTES: usize = 512;
/// Longest panic text a bundle keeps, in bytes.
pub const PANIC_BYTES: usize = 4096;
/// Per-crash bundles kept in the folder; older ones are removed.
pub const KEEP: usize = 20;
/// Log line printed after a bundle is written; the desktop app matches it.
pub const WRITTEN_LINE: &str = "tachyon-engine: crash bundle written";
/// Log line printed after a reload; the desktop app clears its crash card.
pub const RELOADED_LINE: &str = "tachyon-engine: reloaded after a crash";

/// Engine settings the bundle copies from the environment. Tokens, keys and
/// prompt-dump switches are deliberately absent.
const SETTINGS_ENV: &[&str] = &[
    "TACHYON_BACKEND",
    "TACHYON_MAX_CONTEXT",
    "TACHYON_BATCH",
    "TACHYON_FUSED",
    "TACHYON_MOE_POLICY",
    "TACHYON_ZAYA_BITS",
    "TACHYON_DFLASH_BITS",
];

/// One engine crash, safe to hand to a user or a bug report.
#[derive(Clone, Debug, Deserialize, Serialize)]
pub struct Crash {
    pub version: String,
    pub backend: String,
    pub model_id: String,
    #[serde(default)]
    pub settings: BTreeMap<String, String>,
    pub panic: String,
    /// Unix seconds.
    pub at: u64,
    #[serde(default)]
    pub log: Vec<String>,
}

impl Crash {
    /// Write this bundle and refresh [`LATEST`]. Returns the per-crash file.
    /// Each file is written under a temporary name and renamed, so a reader
    /// never sees half a bundle, and a second crash in the same second gets
    /// its own file. Only the newest [`KEEP`] bundles stay.
    pub fn write(&self, dir: &Path) -> std::io::Result<PathBuf> {
        create_private_dir(dir)?;
        let json = serde_json::to_vec_pretty(self).map_err(std::io::Error::other)?;
        static SEQ: AtomicU64 = AtomicU64::new(0);
        let seq = SEQ.fetch_add(1, Ordering::Relaxed);
        let path = dir.join(format!(
            "crash-{}-{}-{seq}.json",
            self.at,
            std::process::id()
        ));
        write_atomic(&path, &json)?;
        write_atomic(&dir.join(LATEST), &json)?;
        prune(dir, KEEP);
        Ok(path)
    }
}

/// Create `path` with `bytes` through a temp file in the same folder.
fn write_atomic(path: &Path, bytes: &[u8]) -> std::io::Result<()> {
    use std::io::Write;
    let name = path.file_name().unwrap_or_default().to_string_lossy();
    let tmp = path.with_file_name(format!(".{name}.tmp.{}", std::process::id()));
    let result = (|| {
        let mut file = std::fs::File::create(&tmp)?;
        file.write_all(bytes)?;
        file.sync_all()?;
        std::fs::rename(&tmp, path)
    })();
    if result.is_err() {
        let _ = std::fs::remove_file(&tmp);
    }
    result
}

/// The folder, readable by the user only: a bundle holds settings and paths.
fn create_private_dir(dir: &Path) -> std::io::Result<()> {
    let mut builder = std::fs::DirBuilder::new();
    builder.recursive(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::DirBuilderExt;
        builder.mode(0o700);
    }
    builder.create(dir)
}

/// Remove all but the newest `keep` `crash-*.json` files. The unix second
/// leads the name, so the lexical order is the age order up to the year 2286.
fn prune(dir: &Path, keep: usize) {
    let Ok(entries) = std::fs::read_dir(dir) else {
        return;
    };
    let mut names: Vec<String> = entries
        .filter_map(|e| e.ok()?.file_name().into_string().ok())
        .filter(|n| n.starts_with("crash-") && n.ends_with(".json"))
        .collect();
    names.sort();
    let extra = names.len().saturating_sub(keep);
    for name in names.into_iter().take(extra) {
        let _ = std::fs::remove_file(dir.join(name));
    }
}

/// Cut `text` to `max` bytes on a character boundary.
pub fn clip(text: &str, max: usize) -> String {
    if text.len() <= max {
        return text.to_string();
    }
    let mut end = max;
    while !text.is_char_boundary(end) {
        end -= 1;
    }
    format!("{}...", &text[..end])
}

/// Where bundles go: [`DIR_ENV`], else the platform default.
pub fn dir() -> PathBuf {
    std::env::var_os(DIR_ENV)
        .filter(|d| !d.is_empty())
        .map(PathBuf::from)
        .unwrap_or_else(|| {
            default_dir(
                std::env::var_os("XDG_STATE_HOME"),
                std::env::var_os("HOME"),
                std::env::temp_dir(),
            )
        })
}

/// Linux has a shared `/tmp`, so a predictable name there can be pre-planted
/// by another user: take the user's state directory. Other platforms have a
/// per-user temp directory.
fn default_dir(xdg_state: Option<OsString>, home: Option<OsString>, temp: PathBuf) -> PathBuf {
    let fallback = temp.join("tachyon-crashes");
    if !cfg!(all(unix, not(target_os = "macos"))) {
        return fallback;
    }
    let state = xdg_state
        .filter(|d| !d.is_empty())
        .map(PathBuf::from)
        .filter(|d| d.is_absolute())
        .or_else(|| {
            home.filter(|h| !h.is_empty())
                .map(|h| PathBuf::from(h).join(".local/state"))
        });
    state.map_or(fallback, |s| s.join("tachyon").join("crashes"))
}

/// Environment settings copied into a bundle, without tokens or secrets.
pub fn env_settings() -> BTreeMap<String, String> {
    SETTINGS_ENV
        .iter()
        .filter_map(|name| {
            std::env::var(name)
                .ok()
                .map(|value| ((*name).to_string(), value))
        })
        .collect()
}

/// The engine's last log lines, bounded by count and bytes and free of
/// request text. Every handle shares one process-wide ring: the engine code
/// that logs has no handle of its own, and a process runs one engine.
#[derive(Clone)]
pub struct EngineLog(Arc<Mutex<Ring>>);

#[derive(Default)]
struct Ring {
    lines: VecDeque<String>,
    bytes: usize,
}

impl Default for EngineLog {
    fn default() -> Self {
        static RING: OnceLock<EngineLog> = OnceLock::new();
        RING.get_or_init(|| Self(Arc::new(Mutex::new(Ring::default()))))
            .clone()
    }
}

impl EngineLog {
    pub fn push(&self, line: impl AsRef<str>) {
        let line = clip(line.as_ref(), LINE_BYTES);
        let mut ring = self.0.lock().unwrap_or_else(|e| e.into_inner());
        ring.bytes += line.len();
        ring.lines.push_back(line);
        while ring.lines.len() > LOG_LINES || ring.bytes > LOG_BYTES {
            let Some(old) = ring.lines.pop_front() else {
                break;
            };
            ring.bytes -= old.len();
        }
    }

    pub fn tail(&self) -> Vec<String> {
        let ring = self.0.lock().unwrap_or_else(|e| e.into_inner());
        ring.lines.iter().cloned().collect()
    }
}

/// Print a line and keep it for the next bundle, the way the engine logs
/// everything else.
pub fn note(log: &EngineLog, args: Arguments<'_>) {
    let line = args.to_string();
    eprintln!("{line}");
    log.push(line);
}

/// [`note`] on the process-wide ring, for engine code without a handle. The
/// lines of other crates (load progress, memory plan) do not pass here.
pub fn log(args: Arguments<'_>) {
    note(&EngineLog::default(), args);
}

/// Restart limits for a dying engine: the `max_failures`-th crash inside
/// `window` is the last; it stays down then. With the defaults that is two
/// reloads, after 1 s and 2 s. `max_backoff` caps the wait only for a policy
/// that allows more than six crashes.
#[derive(Clone, Copy, Debug)]
pub struct RestartPolicy {
    pub max_failures: u32,
    pub window: Duration,
    pub backoff: Duration,
    pub max_backoff: Duration,
}

impl Default for RestartPolicy {
    fn default() -> Self {
        Self {
            max_failures: 3,
            window: Duration::from_secs(300),
            backoff: Duration::from_secs(1),
            max_backoff: Duration::from_secs(30),
        }
    }
}

impl RestartPolicy {
    /// Exponential backoff after `failures` crashes: `backoff * 2^(n-1)`,
    /// capped at [`Self::max_backoff`].
    pub fn delay(&self, failures: usize) -> Duration {
        let doublings = failures.saturating_sub(1).min(16);
        self.backoff
            .saturating_mul(1u32 << doublings)
            .min(self.max_backoff)
    }
}

/// Unix seconds, the bundle's `at`.
pub fn now_secs() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn temp_dir(name: &str) -> PathBuf {
        std::env::temp_dir().join(format!("tachyon-crash-test-{name}-{}", std::process::id()))
    }

    #[test]
    fn a_bundle_round_trips_and_never_carries_request_text() {
        let dir = temp_dir("round-trip");
        let _ = std::fs::remove_dir_all(&dir);
        let crash = Crash {
            version: VERSION.to_string(),
            backend: "mlx".to_string(),
            model_id: "qwen4-35b".to_string(),
            settings: BTreeMap::from([("TACHYON_BATCH".to_string(), "8".to_string())]),
            panic: "kernel exploded".to_string(),
            at: 1_700_000_000,
            log: vec!["tachyon-engine: generation panicked: kernel exploded".to_string()],
        };
        let path = crash.write(&dir).expect("write");
        assert!(dir.join(LATEST).is_file());
        let text = std::fs::read_to_string(&path).unwrap();
        assert!(!text.contains("SECRET_PROMPT"), "{text}");
        let read: Crash = serde_json::from_str(&text).unwrap();
        assert_eq!(
            (read.backend.as_str(), read.panic.as_str()),
            ("mlx", "kernel exploded")
        );
        let _ = std::fs::remove_dir_all(&dir);
    }

    fn crash_at(at: u64) -> Crash {
        Crash {
            version: VERSION.to_string(),
            backend: "mlx".to_string(),
            model_id: "m".to_string(),
            settings: BTreeMap::new(),
            panic: "p".to_string(),
            at,
            log: Vec::new(),
        }
    }

    #[test]
    fn two_crashes_in_one_second_keep_both_files_and_leave_no_temp_file() {
        let dir = temp_dir("collide");
        let _ = std::fs::remove_dir_all(&dir);
        let a = crash_at(1_700_000_000).write(&dir).unwrap();
        let b = crash_at(1_700_000_000).write(&dir).unwrap();
        assert_ne!(a, b);
        assert!(a.is_file() && b.is_file());
        let names: Vec<String> = std::fs::read_dir(&dir)
            .unwrap()
            .map(|e| e.unwrap().file_name().into_string().unwrap())
            .collect();
        assert!(names.iter().all(|n| !n.contains(".tmp.")), "{names:?}");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn only_the_newest_bundles_stay() {
        let dir = temp_dir("retention");
        let _ = std::fs::remove_dir_all(&dir);
        for i in 0..(KEEP as u64 + 5) {
            crash_at(1_700_000_000 + i).write(&dir).unwrap();
        }
        let mut crashes: Vec<String> = std::fs::read_dir(&dir)
            .unwrap()
            .map(|e| e.unwrap().file_name().into_string().unwrap())
            .filter(|n| n.starts_with("crash-"))
            .collect();
        crashes.sort();
        assert_eq!(crashes.len(), KEEP);
        assert!(crashes[0].starts_with("crash-1700000005-"), "{crashes:?}");
        assert!(dir.join(LATEST).is_file());
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn the_log_ring_is_bounded_by_lines_and_bytes() {
        let log = EngineLog::default();
        let long = "x".repeat(10 * LINE_BYTES);
        for _ in 0..(LOG_LINES * 2) {
            log.push(&long);
        }
        log.push("last");
        let tail = log.tail();
        assert!(tail.len() <= LOG_LINES, "{}", tail.len());
        assert!(tail.iter().map(String::len).sum::<usize>() <= LOG_BYTES);
        assert!(tail.iter().all(|l| l.len() <= LINE_BYTES + 3));
        assert_eq!(tail.last().map(String::as_str), Some("last"));
    }

    #[test]
    fn clip_never_splits_a_character() {
        let text = "é".repeat(10);
        let clipped = clip(&text, 5);
        assert!(
            clipped.starts_with("éé") && clipped.ends_with("..."),
            "{clipped}"
        );
    }

    #[cfg(all(unix, not(target_os = "macos")))]
    #[test]
    fn the_default_folder_is_the_state_directory_not_a_shared_temp_path() {
        let temp = PathBuf::from("/tmp");
        assert_eq!(
            default_dir(Some("/xdg".into()), Some("/users/u".into()), temp.clone()),
            PathBuf::from("/xdg/tachyon/crashes")
        );
        assert_eq!(
            default_dir(None, Some("/users/u".into()), temp.clone()),
            PathBuf::from("/users/u/.local/state/tachyon/crashes")
        );
        // A relative XDG_STATE_HOME is ignored, as the spec says.
        assert_eq!(
            default_dir(Some("rel".into()), Some("/users/u".into()), temp.clone()),
            PathBuf::from("/users/u/.local/state/tachyon/crashes")
        );
        assert_eq!(
            default_dir(None, None, temp),
            PathBuf::from("/tmp/tachyon-crashes")
        );
    }

    #[test]
    fn backoff_doubles_within_the_cap() {
        let p = RestartPolicy {
            max_failures: 5,
            window: Duration::from_secs(60),
            backoff: Duration::from_millis(10),
            max_backoff: Duration::from_millis(50),
        };
        assert_eq!(p.delay(1), Duration::from_millis(10));
        assert_eq!(p.delay(2), Duration::from_millis(20));
        assert_eq!(p.delay(3), Duration::from_millis(40));
        assert_eq!(p.delay(4), Duration::from_millis(50));
    }
}
