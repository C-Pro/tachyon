//! Run alone with TACHYON_RUN_QWEN4=1 and TACHYON_QWEN4_DIR pointing to
//! the Qwen4-35B-A3B UD-IQ4_XS shards.
use tachyon_engine::worker::DecodeGraph;
use tachyon_portable::PortableGraph;

#[test]
fn gguf_greedy_prefixes() {
    if std::env::var("TACHYON_RUN_QWEN4").as_deref() != Ok("1") {
        return;
    }
    for backend in tachyon_portable::available() {
        check_backend(backend);
    }
}

fn check_backend(backend: &str) {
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
        let mut tokens = vec![graph.prefill_token(ids).unwrap()];
        for _ in 1..expected.len() {
            tokens.push(graph.decode_token(*tokens.last().unwrap()).unwrap());
        }
        assert_eq!(tokens, expected);
    }
}
