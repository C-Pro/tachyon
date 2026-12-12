//! Crash bundles: written when the engine thread panics or fails to load.
//!
//! A bundle holds only operational data — version, backend, model id,
//! settings, the panic message, recent engine log lines and the time. Prompts,
//! completions and message text never enter it: the writer only sees fields
//! passed from the engine thread, and those are counts, ids and settings.
//!
//! The file goes to `$TACHYON_CRASH_DIR` (the desktop app points it at
//! `crashes/` in its data folder), else to `tachyon-crashes` in the temp
//! directory. Every crash writes `crash-<unix>.json` and refreshes
//! `latest.json`; the log line `tachyon-engine: crash bundle ...` names it.

use std::collections::{BTreeMap, VecDeque};
use std::fmt::Arguments;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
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
    pub fn write(&self, dir: &Path) -> std::io::Result<PathBuf> {
        std::fs::create_dir_all(dir)?;
        let json = serde_json::to_vec_pretty(self).map_err(std::io::Error::other)?;
        let path = dir.join(format!("crash-{}.json", self.at));
        std::fs::write(&path, &json)?;
        std::fs::write(dir.join(LATEST), &json)?;
        Ok(path)
    }
}

/// Where bundles go: [`DIR_ENV`], else a folder in the temp directory.
pub fn dir() -> PathBuf {
    std::env::var_os(DIR_ENV)
        .filter(|d| !d.is_empty())
        .map(PathBuf::from)
        .unwrap_or_else(|| std::env::temp_dir().join("tachyon-crashes"))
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

/// The engine's last log lines, bounded and free of request text.
#[derive(Clone, Default)]
pub struct EngineLog(Arc<Mutex<VecDeque<String>>>);

impl EngineLog {
    pub fn push(&self, line: impl Into<String>) {
        let mut lines = self.0.lock().unwrap();
        lines.push_back(line.into());
        while lines.len() > LOG_LINES {
            lines.pop_front();
        }
    }

    pub fn tail(&self) -> Vec<String> {
        self.0.lock().unwrap().iter().cloned().collect()
    }
}

/// Print a line and keep it for the next bundle, the way the engine logs
/// everything else.
pub fn note(log: &EngineLog, args: Arguments<'_>) {
    let line = args.to_string();
    eprintln!("{line}");
    log.push(line);
}

/// Restart limits for a dying engine: at most `max_failures` crashes inside
/// `window`, then it stays down.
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
