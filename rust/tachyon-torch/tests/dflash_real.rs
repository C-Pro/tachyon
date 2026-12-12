//! The torch DFlash 2 draft on the real checkpoint against the MLX draft's
//! block written by `dflash_parity::real_reference_write` on a Mac (opt-in:
//! loads the 35B model; no MLX needed here):
//!   TACHYON_RUN_QWEN4=1 TACHYON_QWEN4_DIR=<ckpt> TACHYON_DFLASH_DIR=<draft> \
//!     TACHYON_DFLASH_REF=<dir with ref.json and aux*.f32> TACHYON_TORCH_DEVICE=cuda \
//!     cargo test --release -p tachyon-torch --test dflash_real -- --ignored --nocapture

mod common;

use std::path::PathBuf;

use tachyon_torch::{Device, TorchGraph};

const SLOTS: usize = 7;

fn real_env() -> Option<(PathBuf, PathBuf, PathBuf)> {
    if std::env::var("TACHYON_RUN_QWEN4").ok().as_deref() != Some("1") {
        return None;
    }
    let get = |k: &str| std::env::var_os(k).map(PathBuf::from);
    Some((
        get("TACHYON_QWEN4_DIR")?,
        get("TACHYON_DFLASH_DIR")?,
        get("TACHYON_DFLASH_REF")?,
    ))
}

#[test]
#[ignore = "loads the 35B checkpoint"]
fn torch_draft_matches_the_mlx_reference() {
    let Some((ckpt, draft_dir, out)) = real_env() else {
        eprintln!("SKIP: set TACHYON_RUN_QWEN4=1 and the directories");
        return;
    };
    let device = Device::from_env().expect("TACHYON_TORCH_DEVICE");
    let meta: Vec<serde_json::Value> =
        serde_json::from_slice(&std::fs::read(out.join("ref.json")).unwrap()).unwrap();
    let mut graph = TorchGraph::load_all(&ckpt, device, None, Some(&draft_dir)).unwrap();
    let (mut same_tokens, mut total_tokens) = (0, 0);
    for (i, m) in meta.iter().enumerate() {
        let bytes = std::fs::read(out.join(format!("aux{i}.f32"))).unwrap();
        let rows: Vec<f32> = bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| f32::from_le_bytes(*c))
            .collect();
        let len = m["rows"].as_u64().unwrap() as u32;
        let first = m["first"].as_u64().unwrap() as u32;
        let got = graph.draft_probe(&rows, len, first).unwrap();
        let ids = |k: &str| -> Vec<u32> {
            m[k].as_array()
                .unwrap()
                .iter()
                .map(|v| v.as_u64().unwrap() as u32)
                .collect()
        };
        let want_cands = ids("candidates");
        let want_scores: Vec<f32> = m["scores"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_f64().unwrap() as f32)
            .collect();
        let (per_slot, matched, total) = common::slot_distance(
            (&got.candidates, &got.scores, first),
            (&want_cands, &want_scores, first),
            SLOTS,
            16,
        );
        let scale = want_scores.iter().fold(0f32, |a, v| a.max(v.abs()));
        let drafts = ids("drafts");
        let agree = drafts
            .iter()
            .zip(&got.drafts)
            .filter(|(a, b)| a == b)
            .count();
        same_tokens += agree;
        total_tokens += drafts.len();
        eprintln!(
            "prompt {i}: {matched}/{total} transitions shared, per slot {per_slot:.3?} of scores up to {scale:.1}; drafts mlx {drafts:?} torch {:?} ({agree}/{} equal)",
            got.drafts,
            drafts.len()
        );
        assert!(
            matched * 10 >= total * 8,
            "prompt {i}: only {matched} of {total} transitions shared"
        );
    }
    assert!(
        same_tokens * 10 >= total_tokens * 7,
        "{same_tokens} of {total_tokens} drafts equal"
    );
}
