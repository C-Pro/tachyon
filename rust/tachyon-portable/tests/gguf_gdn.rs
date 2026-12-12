//! Run alone with TACHYON_RUN_QWEN4=1 and TACHYON_QWEN4_DIR pointing to
//! the Qwen4-35B-A3B UD-IQ4_XS shards.
use tachyon_engine::worker::DecodeGraph;
use tachyon_portable::PortableGraph;

#[test]
fn gguf_greedy_prefixes() {
    if std::env::var("TACHYON_RUN_QWEN4").as_deref() != Ok("1") {
        return;
    }
    let mut staged = None;
    for backend in tachyon_portable::available() {
        let logits = check_backend(backend);
        match backend {
            "vulkan" => staged = Some(logits),
            "vulkan-resident" => {
                let baseline = staged.as_ref().expect("staged Vulkan runs first");
                assert_eq!(baseline.len(), logits.len());
                for (step, (a, b)) in baseline.iter().zip(&logits).enumerate() {
                    assert_eq!(a.len(), b.len());
                    assert!(a == b, "resident Vulkan changed logits at step {step}");
                }
            }
            _ => {}
        }
    }
}

fn check_backend(backend: &str) -> Vec<Vec<f32>> {
    let mut scores = Vec::new();
    let dir = tachyon_model::default_checkpoint_dir();
    let mut graph = PortableGraph::load(&dir, backend).unwrap();
    assert_eq!(graph.config().quant.mode, "gguf");
    let prompt = [
        248045, 846, 198, 3710, 369, 220, 17, 10, 17, 30, 248046, 198, 248045, 74455, 198, 248068,
    ];
    // CPU llama.cpp b13146 greedy prefixes. The longer prompt diverges on token seven.
    for (ids, expected) in [
        (
            &prompt[..1],
            &[25, 271, 550, 226836, 271, 247458, 15303][..],
        ),
        (&prompt[..], &[760, 1156, 369, 9859, 264, 4145][..]),
    ] {
        graph.reset();
        for (i, &token) in expected.iter().enumerate() {
            let logits = if i == 0 {
                graph.prefill(ids).unwrap()
            } else {
                graph.decode(expected[i - 1]).unwrap()
            };
            let (best, _) = logits
                .iter()
                .enumerate()
                .max_by(|(i, a), (j, b)| a.total_cmp(b).then(j.cmp(i)))
                .unwrap();
            assert_eq!(best as u32, token, "{backend} at index {i}");
            scores.push(logits);
        }
    }
    scores
}
