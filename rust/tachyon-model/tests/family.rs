//! Shared contract test for every registered model family.
//!
//! The template cases and the golden config/logits schema run always; the
//! golden logits run when the family's checkpoint is present and its
//! `TACHYON_RUN_*` environment variable is `1` (the Qwen4 checkpoint is
//! 32 GB, ZAYA's 19 GB; run one process at a time).

use serde_json::Value;
#[cfg(feature = "mlx")]
use tachyon_model::family::GoldenRow;
use tachyon_model::family::{FAMILIES, Family};

fn read_json(family: &Family, name: &str) -> Value {
    let path = family.golden_path(name);
    let text = std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
    serde_json::from_str(&text).unwrap_or_else(|e| panic!("{}: {e}", path.display()))
}

#[cfg(feature = "mlx")]
fn argmax(values: &[f32]) -> usize {
    let mut best = 0usize;
    for (i, &v) in values.iter().enumerate() {
        if v > values[best] {
            best = i;
        }
    }
    best
}

#[test]
fn every_family_renders_its_template_cases() {
    for family in FAMILIES {
        let cases = read_json(family, family.template_cases);
        for case in cases.as_array().expect("cases") {
            let name = case["name"].as_str().expect("case name");
            let got = family
                .render_case(case)
                .unwrap_or_else(|e| panic!("{} {name}: {e}", family.id));
            assert_eq!(
                got,
                case["text"].as_str().expect("case text"),
                "{} {name}",
                family.id
            );
        }
    }
}

#[test]
fn every_family_parses_its_golden_checkpoint() {
    for family in FAMILIES {
        let config = read_json(family, family.config);
        assert_eq!(
            tachyon_core::architecture::require(&config, &[family.architecture]).unwrap(),
            family.architecture,
            "{}: architecture names",
            family.id
        );
        let geometry = family.golden_config().unwrap_or_else(|e| panic!("{e}"));
        assert_eq!(family.id, family.architecture.id());
        assert!(geometry.vocab > 0 && geometry.layers > 0 && geometry.hidden > 0);
        assert!(geometry.top_k > 0 && geometry.experts >= geometry.top_k);
        assert!(!geometry.eos.is_empty());

        let goldens = family.goldens().unwrap_or_else(|e| panic!("{e}"));
        let vocab = geometry.vocab;
        for (label, ids) in [
            ("prompt_ids", &goldens.prompt_ids),
            ("logits_ids", &goldens.logits_ids),
            ("tokens", &goldens.tokens),
        ] {
            assert!(
                ids.iter().all(|&id| (id as usize) < vocab),
                "{}: {label} outside the {vocab} vocab",
                family.id
            );
        }
        assert_eq!(
            &goldens.prompt_ids[..goldens.logits_ids.len()],
            &goldens.logits_ids[..]
        );
        let mut seen = std::collections::BTreeSet::new();
        for row in &goldens.rows {
            assert!(
                seen.insert(row.pos),
                "{}: duplicate row {}",
                family.id,
                row.pos
            );
            assert!(row.ids.iter().all(|&id| (id as usize) < vocab));
            assert!(!row.ids.is_empty());
        }
    }
}

#[cfg(feature = "mlx")]
fn logsumexp(values: &[f32]) -> f64 {
    let peak = values.iter().copied().fold(f32::NEG_INFINITY, f32::max) as f64;
    peak + values
        .iter()
        .map(|&v| (v as f64 - peak).exp())
        .sum::<f64>()
        .ln()
}

#[cfg(feature = "mlx")]
fn check_row(family: &Family, row: &GoldenRow, ours: &[f32], margin: f32, logit: Option<f32>) {
    let picked = argmax(ours);
    let top = row.logits[0];
    let accepted = row
        .ids
        .iter()
        .zip(&row.logits)
        .any(|(&id, &value)| id as usize == picked && top - value <= margin);
    assert!(
        accepted,
        "{} pos {}: argmax {picked} is not within {margin} of the reference top-1 {}",
        family.id, row.pos, row.ids[0]
    );
    let worst = row
        .ids
        .iter()
        .zip(&row.logits)
        .map(|(&id, &value)| (ours[id as usize] - value).abs())
        .fold(0f32, f32::max);
    if let Some(limit) = logit {
        assert!(
            worst <= limit,
            "{} pos {}: top-{} logit drift {worst} > {limit}",
            family.id,
            row.pos,
            row.ids.len()
        );
    }
    eprintln!(
        "{} pos {}: argmax {} vs reference {}; top-{} max |dlogit| {worst:.4}",
        family.id,
        row.pos,
        picked,
        row.ids[0],
        row.ids.len()
    );
    if let Some(want) = row.logsumexp {
        eprintln!(
            "{} pos {}: logsumexp diff {:.4}",
            family.id,
            row.pos,
            (logsumexp(ours) - want).abs()
        );
    }
}

#[cfg(feature = "mlx")]
#[test]
fn every_family_matches_its_golden_logits() {
    for family in FAMILIES {
        if std::env::var(family.run_env).as_deref() != Ok("1") {
            eprintln!(
                "{}: skipped, set {}=1 to load the checkpoint",
                family.id, family.run_env
            );
            continue;
        }
        let dir = family.checkpoint_dir();
        if !dir.join("model.safetensors.index.json").is_file() {
            eprintln!("{}: skipped, no checkpoint at {}", family.id, dir.display());
            continue;
        }
        let Some(load) = family.load else {
            eprintln!("{}: skipped, no loader in this build", family.id);
            continue;
        };
        let mut model = load(&dir).unwrap_or_else(|e| panic!("{}: load: {e}", family.id));
        let tol = (family.tolerances)(model.bits());
        let geometry = family.golden_config().unwrap_or_else(|e| panic!("{e}"));
        let vocab = geometry.vocab;
        let goldens = family.goldens().unwrap_or_else(|e| panic!("{e}"));

        let rows = model
            .prefill(&goldens.logits_ids)
            .unwrap_or_else(|e| panic!("{}: prefill: {e}", family.id));
        assert_eq!(
            rows.len(),
            goldens.logits_ids.len() * vocab,
            "{}: prefill rows",
            family.id
        );
        for row in &goldens.rows {
            let start = row.pos * vocab;
            check_row(
                family,
                row,
                &rows[start..start + vocab],
                tol.argmax_margin,
                tol.logit,
            );
        }

        let first = model
            .prefill(&goldens.prompt_ids)
            .unwrap_or_else(|e| panic!("{}: prompt prefill: {e}", family.id));
        let mut got = vec![argmax(&first[first.len() - vocab..]) as u32];
        let steps = goldens.tokens.len().min(8);
        assert!(steps > 0, "{}: golden has no greedy tokens", family.id);
        for &fed in &goldens.tokens[..steps.saturating_sub(1)] {
            let row = model
                .step(fed)
                .unwrap_or_else(|e| panic!("{}: step: {e}", family.id));
            got.push(argmax(&row) as u32);
        }
        let same = got
            .iter()
            .zip(&goldens.tokens)
            .filter(|(a, b)| a == b)
            .count();
        let rate = same as f64 / steps as f64;
        eprintln!(
            "{}: greedy {same}/{steps} teacher-forced, first miss {:?}",
            family.id,
            got.iter().zip(&goldens.tokens).position(|(a, b)| a != b)
        );
        assert!(
            rate >= tol.greedy,
            "{}: greedy agreement {rate} < {}",
            family.id,
            tol.greedy
        );
    }
}
