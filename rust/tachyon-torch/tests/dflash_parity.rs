//! The torch DFlash 2 draft against tachyon's MLX one on the tiny checkpoint:
//! after prompts of every length (some past the draft's sliding window, so its
//! context ring wraps) the block's candidates and transition scores must
//! agree. The draft weights are random, so its scores are noise: a wrong
//! formula (conv taps, mask, rope, tap order, selector) cannot match by
//! chance. Needs the `mlx` feature (macOS).
#![cfg(feature = "mlx")]

mod common;

use std::path::PathBuf;

use tachyon_model::qwen4::{Dflash, Model, argmax_rows, capture_aux};
use tachyon_torch::{Device, TorchGraph};

const PROMPT: [u32; 13] = [11, 300, 42, 7, 99, 7, 7, 250, 3, 480, 64, 17, 200];
const SLOTS: usize = 7;
const TOP_K: usize = 4;

fn fixture(name: &str) -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("fixtures")
        .join(name)
}

fn prompt(len: usize) -> Vec<u32> {
    (0..len)
        .map(|i| (PROMPT[i % PROMPT.len()] + 31 * (i / PROMPT.len()) as u32) % 500)
        .collect()
}

#[test]
fn torch_draft_blocks_match_mlx() {
    if !tachyon_torch::linked() {
        eprintln!("SKIP: built without libtorch");
        return;
    }
    let model = Model::load_dir(fixture("tiny-full")).expect("mlx tiny model");
    let dir = fixture("tiny-dflash");
    let draft = Dflash::load(&dir, &model.cfg).expect("mlx tiny draft");
    let capture = draft.cfg.capture_layers();
    let mut graph =
        TorchGraph::load_all(fixture("tiny-full"), Device::Cpu, None, Some(&dir)).unwrap();
    let (mut compared, mut worst_all) = (0, 0f32);
    for len in [2usize, 3, 5, 8, 13, 17, 20, 29, 40] {
        let tokens = prompt(len);
        let mut cache = model.new_cache();
        let (logits, aux) =
            capture_aux(&capture, || model.forward_cached_last(&mut cache, &tokens)).unwrap();
        let first = argmax_rows(&logits).unwrap()[0];
        let mut dcache = draft.new_cache();
        draft.append_context(&mut dcache, &aux).unwrap();
        let want = draft.propose(&model, &dcache, first).unwrap();
        // The draft alone: the same context rows through both backends.
        let rows: Vec<f32> = aux.to_vec_f32().unwrap();
        let got = graph.draft_probe(&rows, len as u32, first).unwrap();
        let want_cands: Vec<u32> = want.candidates.iter().flatten().copied().collect();
        let (per_slot, matched, total) = common::slot_distance(
            (&got.candidates, &got.scores, first),
            (&want_cands, &want.scores, first),
            SLOTS,
            TOP_K,
        );
        let worst = per_slot.iter().copied().fold(0f32, f32::max);
        let scale = want.scores.iter().fold(0f32, |m, v| m.max(v.abs()));
        eprintln!(
            "len {len}: {matched}/{total} transitions shared, per slot {per_slot:.3?} of scores up to {scale:.2}"
        );
        assert!(
            matched * 10 >= total * 8,
            "len {len}: only {matched} of {total} transitions shared"
        );
        assert!(
            worst <= 0.03 * scale.max(1.0),
            "len {len}: scores differ by {worst}"
        );
        compared += 1;
        worst_all = worst_all.max(worst);
    }
    assert!(compared >= 6, "only {compared} prompts compared");
    eprintln!("worst score diff {worst_all:.4} over {compared} prompts");
}

/// The whole path, the target's hidden states included: the two backends' bf16
/// targets differ a little and the tiny model is chaotic (its draft's scores
/// are full of near ties), so only most of the proposed tokens need to agree.
#[test]
fn torch_target_and_draft_follow_mlx() {
    if !tachyon_torch::linked() {
        eprintln!("SKIP: built without libtorch");
        return;
    }
    let model = Model::load_dir(fixture("tiny-full")).expect("mlx tiny model");
    let dir = fixture("tiny-dflash");
    let draft = Dflash::load(&dir, &model.cfg).expect("mlx tiny draft");
    let capture = draft.cfg.capture_layers();
    let mut graph =
        TorchGraph::load_all(fixture("tiny-full"), Device::Cpu, None, Some(&dir)).unwrap();
    let (mut same, mut total, mut comparable) = (0, 0, 0);
    for len in [2usize, 3, 4, 5, 6, 8, 10, 13, 17, 20, 29, 40] {
        let tokens = prompt(len);
        let mut cache = model.new_cache();
        let (logits, aux) =
            capture_aux(&capture, || model.forward_cached_last(&mut cache, &tokens)).unwrap();
        let first = argmax_rows(&logits).unwrap()[0];
        let mut dcache = draft.new_cache();
        draft.append_context(&mut dcache, &aux).unwrap();
        let want = draft.propose(&model, &dcache, first).unwrap();
        let (got_first, got) = graph.prefill_dflash(&tokens, SLOTS as u32).unwrap();
        eprintln!(
            "len {len}: first {first}/{got_first} drafts mlx {:?} torch {:?}",
            want.tokens, got.drafts
        );
        if first != got_first {
            continue;
        }
        comparable += 1;
        total += SLOTS;
        same += want
            .tokens
            .iter()
            .zip(&got.drafts)
            .filter(|(a, b)| a == b)
            .count();
    }
    eprintln!("{same} of {total} proposed tokens agree over {comparable} prompts");
    assert!(
        comparable >= 6,
        "only {comparable} prompts agree on the first token"
    );
    assert!(
        same * 10 >= total * 7,
        "{same} of {total} proposed tokens match the MLX draft"
    );
}

// Real-size reference: the MLX draft's block on the actual checkpoint, written
// on a Mac and checked against the torch draft on a GPU box (both opt-in, they
// load the 35B model):
//   TACHYON_RUN_QWEN4=1 TACHYON_QWEN4_DIR=<ckpt> TACHYON_DFLASH_DIR=<draft> \
//     TACHYON_DFLASH_REF=<dir> cargo test -p tachyon-torch --features mlx --test dflash_parity \
//     -- --ignored --test-threads=1 real_reference_write
//   the box then runs `--test dflash_real` (same variables, TACHYON_TORCH_DEVICE=cuda)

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

/// Token ids of the box benchmarks' chat prompts (`;` separated lists).
fn chat_prompts() -> Vec<Vec<u32>> {
    let text = std::env::var("TACHYON_PROMPT_IDS").expect("TACHYON_PROMPT_IDS");
    text.split(';')
        .map(|l| l.split(',').map(|t| t.trim().parse().unwrap()).collect())
        .collect()
}

#[test]
#[ignore = "loads the 35B checkpoint"]
fn real_reference_write() {
    let Some((ckpt, draft_dir, out)) = real_env() else {
        eprintln!("SKIP: set TACHYON_RUN_QWEN4=1 and the directories");
        return;
    };
    std::fs::create_dir_all(&out).unwrap();
    let model = Model::load_dir(&ckpt).expect("mlx model");
    let draft = Dflash::load(&draft_dir, &model.cfg).expect("mlx draft");
    let capture = draft.cfg.capture_layers();
    let mut meta = Vec::new();
    for (i, tokens) in chat_prompts().iter().enumerate() {
        let mut cache = model.new_cache();
        let (logits, aux) =
            capture_aux(&capture, || model.forward_cached_last(&mut cache, tokens)).unwrap();
        let first = argmax_rows(&logits).unwrap()[0];
        let mut dcache = draft.new_cache();
        draft.append_context(&mut dcache, &aux).unwrap();
        let want = draft.propose(&model, &dcache, first).unwrap();
        let rows: Vec<f32> = aux.to_vec_f32().unwrap();
        let bytes: Vec<u8> = rows.iter().flat_map(|v| v.to_le_bytes()).collect();
        std::fs::write(out.join(format!("aux{i}.f32")), bytes).unwrap();
        let cands: Vec<u32> = want.candidates.iter().flatten().copied().collect();
        eprintln!(
            "prompt {i}: {} tokens, first {first}, drafts {:?}",
            tokens.len(),
            want.tokens
        );
        meta.push(serde_json::json!({
            "rows": tokens.len(), "first": first, "drafts": want.tokens,
            "candidates": cands, "scores": want.scores,
        }));
    }
    std::fs::write(out.join("ref.json"), serde_json::to_vec(&meta).unwrap()).unwrap();
}
