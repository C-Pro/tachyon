//! Helpers the DFlash tests share.
#![allow(dead_code)]

/// The largest difference between the transition scores two blocks give to
/// the transitions both hold (matched by the candidates' token ids), how many
/// transitions that is and how many the first block has. Candidates are
/// `[slots][k]`, scores `[slots][k (previous pick)][k]`; `anchor_*` are the
/// tokens the blocks start from.
pub fn score_distance(
    a: (&[u32], &[f32], u32),
    b: (&[u32], &[f32], u32),
    slots: usize,
    k: usize,
) -> (f32, usize, usize) {
    let (per_slot, matched, total) = slot_distance(a, b, slots, k);
    (per_slot.into_iter().fold(0f32, f32::max), matched, total)
}

/// [`score_distance`] with the largest difference of each slot.
pub fn slot_distance(
    (cand_a, score_a, anchor_a): (&[u32], &[f32], u32),
    (cand_b, score_b, anchor_b): (&[u32], &[f32], u32),
    slots: usize,
    k: usize,
) -> (Vec<f32>, usize, usize) {
    let mut worst = vec![0f32; slots];
    let (mut matched, mut total) = (0, 0);
    for e in 0..slots {
        for p in 0..k {
            let prev = if e == 0 {
                anchor_a
            } else {
                cand_a[(e - 1) * k + p]
            };
            let pb = if e == 0 {
                (p == 0 && anchor_a == anchor_b).then_some(0)
            } else {
                (0..k).find(|&q| cand_b[(e - 1) * k + q] == prev)
            };
            if e == 0 && p > 0 {
                continue;
            }
            for c in 0..k {
                total += 1;
                let id = cand_a[e * k + c];
                let (Some(pb), Some(cb)) = (pb, (0..k).find(|&q| cand_b[e * k + q] == id)) else {
                    continue;
                };
                let sa = score_a[(e * k + p) * k + c];
                let sb = score_b[(e * k + pb) * k + cb];
                worst[e] = worst[e].max((sa - sb).abs());
                matched += 1;
            }
        }
    }
    (worst, matched, total)
}
