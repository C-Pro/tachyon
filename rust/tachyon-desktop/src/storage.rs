//! Disk use: downloaded models, the server's on-disk prefix snapshots and
//! this app's own data, with free space on their volumes.

use crate::config::{self, Config};
use crate::{catalog, front, hf, settings};
use serde::Serialize;
use std::path::{Path, PathBuf};

/// Below this much free space on the models volume the panel warns.
pub const LOW_FREE: u64 = 20_000_000_000;

#[derive(Serialize)]
pub struct Item {
    pub name: String,
    pub path: String,
    pub bytes: u64,
}

#[derive(Serialize)]
pub struct Storage {
    pub models: Vec<Item>,
    pub models_total: u64,
    pub models_free: Option<u64>,
    pub prefix: Item,
    pub prefix_free: Option<u64>,
    /// One item per pin file: the client's name, the file and its bytes.
    pub pins: Vec<Item>,
    pub pins_total: u64,
    pub pins_dir: String,
    /// Pin files are created readable by their owner only (Unix modes); on
    /// other systems they take the folder's permissions.
    pub pins_private: bool,
    pub app: Item,
    pub low: bool,
}

pub fn prefix_dir(cfg: &Config) -> PathBuf {
    match settings::value(&cfg.profile(), "TACHYON_PREFIX_DISK_DIR") {
        Some(d) => config::expand_home(d),
        None => config::home().join(".cache/tachyon/prefix"),
    }
}

pub fn scan(cfg: &Config, data_dir: &Path) -> Storage {
    let models: Vec<Item> = catalog::all(cfg)
        .into_iter()
        .map(|e| {
            let p = catalog::path(cfg, &e);
            Item {
                name: e.name,
                bytes: catalog::dir_size(&p),
                path: p.display().to_string(),
            }
        })
        .filter(|i| i.bytes > 0)
        .collect();
    let prefix = prefix_dir(cfg);
    let pins_dir = front::pins_dir(data_dir);
    // An expired or oversized pin is not listed as a pin: it is deleted.
    front::prune_pins(&pins_dir);
    let pins = pin_files(&pins_dir);
    let models_free = hf::free_space(&cfg.models_dir());
    Storage {
        models_total: models.iter().map(|m| m.bytes).sum(),
        models,
        low: models_free.is_some_and(|f| f < LOW_FREE),
        models_free,
        prefix_free: hf::free_space(&prefix),
        prefix: Item {
            name: "Prefix snapshots".into(),
            bytes: catalog::dir_size(&prefix),
            path: prefix.display().to_string(),
        },
        pins_total: pins.iter().map(|p| p.bytes).sum(),
        pins,
        pins_dir: pins_dir.display().to_string(),
        pins_private: cfg!(unix),
        app: Item {
            name: "App data".into(),
            bytes: catalog::dir_size(data_dir),
            path: data_dir.display().to_string(),
        },
    }
}

/// A pin file (`CLIENT.json`) or the leftover of an interrupted write
/// (`CLIENT.tmp`), which holds the same request text.
fn pin_name(file: &str) -> Option<String> {
    match file.strip_suffix(".json") {
        Some(stem) => Some(stem.to_string()),
        None => file
            .strip_suffix(".tmp")
            .map(|stem| format!("{stem} (unfinished write)")),
    }
}

/// The pin files in `dir`, named by their client; other files are left out.
fn pin_files(dir: &Path) -> Vec<Item> {
    let Ok(rd) = std::fs::read_dir(dir) else {
        return Vec::new();
    };
    let mut pins: Vec<Item> = rd
        .flatten()
        .filter(|e| e.file_type().is_ok_and(|t| t.is_file()))
        .filter_map(|e| {
            let name = pin_name(&e.file_name().to_string_lossy())?;
            Some(Item {
                name,
                bytes: e.metadata().map(|m| m.len()).unwrap_or(0),
                path: e.path().display().to_string(),
            })
        })
        .collect();
    pins.sort_by(|a, b| a.name.cmp(&b.name));
    pins
}

/// Deletes every pin file (`*.json`) and unfinished write (`*.tmp`) and
/// nothing else in the folder. Returns the bytes freed.
pub fn clear_pins(dir: &Path) -> Result<u64, String> {
    let rd = match std::fs::read_dir(dir) {
        Ok(rd) => rd,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(0),
        Err(e) => return Err(format!("cannot read {}: {e}", dir.display())),
    };
    let mut freed = 0;
    for e in rd.flatten() {
        let name = e.file_name().to_string_lossy().into_owned();
        if pin_name(&name).is_some() && e.file_type().is_ok_and(|t| t.is_file()) {
            let len = e.metadata().map(|m| m.len()).unwrap_or(0);
            if std::fs::remove_file(e.path()).is_ok() {
                freed += len;
            }
        }
    }
    Ok(freed)
}

/// Deletes the snapshot files (`*.pfx` and unfinished `.tmp-*` writes) and
/// nothing else in the folder. Returns the bytes freed.
pub fn clear_prefix(dir: &Path) -> Result<u64, String> {
    let rd = match std::fs::read_dir(dir) {
        Ok(rd) => rd,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(0),
        Err(e) => return Err(format!("cannot read {}: {e}", dir.display())),
    };
    let mut freed = 0;
    for e in rd.flatten() {
        let name = e.file_name().to_string_lossy().into_owned();
        let ours = name.ends_with(".pfx") || name.starts_with(".tmp-");
        if ours && e.file_type().is_ok_and(|t| t.is_file()) {
            let len = e.metadata().map(|m| m.len()).unwrap_or(0);
            if std::fs::remove_file(e.path()).is_ok() {
                freed += len;
            }
        }
    }
    Ok(freed)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn clear_pins_deletes_pins_and_unfinished_writes_only() {
        let dir = std::env::temp_dir().join(format!("tachyon-pins-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join("omp.json"), [0u8; 10]).unwrap();
        std::fs::write(dir.join("codex.json"), [0u8; 5]).unwrap();
        std::fs::write(dir.join("half.tmp"), [0u8; 3]).unwrap();
        std::fs::write(dir.join("notes.txt"), "keep").unwrap();
        let pins = pin_files(&dir);
        assert_eq!(
            pins.iter().map(|p| p.name.as_str()).collect::<Vec<_>>(),
            ["codex", "half (unfinished write)", "omp"]
        );
        assert_eq!(pins.iter().map(|p| p.bytes).sum::<u64>(), 18);
        assert_eq!(clear_pins(&dir).unwrap(), 18);
        assert!(!dir.join("half.tmp").exists());
        assert!(dir.join("notes.txt").exists());
        assert!(!dir.join("omp.json").exists());
        assert_eq!(clear_pins(&dir.join("missing")).unwrap(), 0);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn clear_prefix_deletes_only_snapshots() {
        let dir = std::env::temp_dir().join(format!("tachyon-prefix-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join("00ab.pfx"), [0u8; 10]).unwrap();
        std::fs::write(dir.join(".tmp-1-00ab"), [0u8; 5]).unwrap();
        std::fs::write(dir.join("notes.txt"), "keep").unwrap();
        assert_eq!(clear_prefix(&dir).unwrap(), 15);
        assert!(dir.join("notes.txt").exists());
        assert!(!dir.join("00ab.pfx").exists());
        assert_eq!(clear_prefix(&dir.join("missing")).unwrap(), 0);
        let _ = std::fs::remove_dir_all(&dir);
    }
}
