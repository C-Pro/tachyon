//! Content id of a checkpoint, for artifacts measured on it (an ablation
//! sidecar names the checkpoint its directions came from).
//!
//! The id covers every tensor in name order: its name, dtype, shape, byte
//! length and content. A tensor of at most [`WHOLE`] bytes is hashed whole;
//! a larger one contributes [`WINDOW`] bytes at its start, middle and end.
//! File names, the shard layout, the index and `config.json` stay out, so
//! moving or re-sharding a checkpoint keeps its id, while a fine-tune or a
//! different quantization changes it. The weights are sampled, not hashed in
//! full: two checkpoints that differ only outside the sampled bytes share an
//! id. Reading the samples of the 2604-tensor Qwen4 checkpoint takes well
//! under a second.

use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::path::Path;

use sha2::{Digest, Sha256};
use tachyon_core::DType;

use super::{LoadError, Store, load_dir};

/// Tensors up to this many bytes are hashed whole.
pub const WHOLE: u64 = 4096;
/// Bytes hashed at the start, middle and end of a larger tensor.
pub const WINDOW: u64 = 64;

/// The id of the checkpoint in `dir`: 16 hex digits.
pub fn checkpoint_id(dir: impl AsRef<Path>) -> Result<String, LoadError> {
    store_id(&load_dir(dir)?)
}

/// [`checkpoint_id`] of a store that is already open.
pub fn store_id(store: &Store) -> Result<String, LoadError> {
    let mut files: Vec<Option<File>> = store.shards.iter().map(|_| None).collect();
    let mut h = Sha256::new();
    let mut buf = Vec::new();
    for (name, &index) in &store.raw {
        let shard = &store.shards[index];
        let info = shard
            .tensors
            .get(name)
            .ok_or_else(|| LoadError::MissingTensor {
                name: name.clone(),
                shard: shard.path.clone(),
            })?;
        field(&mut h, name.as_bytes());
        field(&mut h, dtype_name(info.dtype).as_bytes());
        h.update((info.shape.len() as u64).to_le_bytes());
        for dim in &info.shape {
            h.update((*dim as u64).to_le_bytes());
        }
        h.update(info.len.to_le_bytes());

        let file = match &mut files[index] {
            Some(file) => file,
            slot => slot.insert(File::open(&shard.path).map_err(|e| io(&shard.path, e))?),
        };
        for (start, len) in windows(info.len) {
            buf.resize(len as usize, 0);
            file.seek(SeekFrom::Start(info.offset + start))
                .and_then(|_| file.read_exact(&mut buf))
                .map_err(|e| io(&shard.path, e))?;
            h.update(&buf);
        }
    }
    Ok(h.finalize().as_slice()[..8]
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect())
}

/// The safetensors name of the dtype. Spelled out rather than taken from
/// `Debug`, so the id cannot change when the enum does.
fn dtype_name(dtype: DType) -> &'static str {
    match dtype {
        DType::F16 => "F16",
        DType::BF16 => "BF16",
        DType::F32 => "F32",
        DType::I32 => "I32",
        DType::U32 => "U32",
    }
}

/// Length-prefixed, so adjacent fields cannot run into each other.
fn field(h: &mut Sha256, bytes: &[u8]) {
    h.update((bytes.len() as u64).to_le_bytes());
    h.update(bytes);
}

/// `(offset within the tensor, length)` of the bytes hashed.
fn windows(len: u64) -> Vec<(u64, u64)> {
    if len <= WHOLE {
        return vec![(0, len)];
    }
    vec![
        (0, WINDOW),
        ((len - WINDOW) / 2, WINDOW),
        (len - WINDOW, WINDOW),
    ]
}

fn io(path: &Path, e: std::io::Error) -> LoadError {
    LoadError::Io {
        path: path.to_path_buf(),
        message: e.to_string(),
    }
}
