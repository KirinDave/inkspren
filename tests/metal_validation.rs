#[path = "../src/metal_startup.rs"]
mod metal_startup;

use metal_startup::{ReleaseAction, ReleaseOptions};

#[test]
fn metal_webui_and_persona_require_their_own_assets_before_model_loading() {
    let mut options = ReleaseOptions::default();
    assert!(options.validate(ReleaseAction::Serve, "").is_err());
    assert!(options.validate(ReleaseAction::Multistream, "").is_err());
    assert!(options.validate(ReleaseAction::PersonaCheck, "").is_err());
    options.adapter = "adapter.imsa".into();
    assert!(options.validate(ReleaseAction::Serve, "").is_ok());
    assert!(options.validate(ReleaseAction::Multistream, "").is_ok());
    assert_eq!(
        (options.port, options.max_kv, options.max_ticks),
        (8765, 4096, 96)
    );
    options.eris = "eris.adapter".into();
    options.ziz = "ziz.adapter".into();
    assert!(options.validate(ReleaseAction::PersonaCheck, "").is_ok());
    assert!(options.validate(ReleaseAction::PersonaServe, "").is_err());
    options.webui_dir = "webui".into();
    options.contexts = "contexts".into();
    assert!(options.validate(ReleaseAction::PersonaServe, "").is_ok());
}

#[test]
fn counted_options_reject_empty_or_invalid_budgets() {
    use ReleaseAction::*;
    let mut options = ReleaseOptions::default();
    for action in [
        Batch,
        BenchBatch,
        ProfBatch,
        Kbatch,
        BenchOffload,
        BenchMoeOpt,
        Bench256k,
        KvProbe,
        KvShareProbe,
    ] {
        assert!(options.validate(action, "").is_ok(), "{action:?}");
    }
    assert!(options.validate(Needle10m, "").is_err());
    options.input = Some("corpus.txt".into());
    assert!(options.validate(Needle10m, "").is_ok());
    assert!(options.validate(CheckBatch, "").is_err());
    assert!(options.validate(CheckBatch, "reference").is_ok());
    options.batch = vec![1, 0];
    assert!(options.validate(BenchBatch, "").is_err());
    options.batch = vec![1, 8];
    options.max_mem_gib = Some(f64::INFINITY);
    assert!(options.validate(BenchBatch, "").is_err());
    options.max_mem_gib = Some(8.);
    assert!(options.validate(BenchBatch, "").is_ok());
    options.kv_bits = 8;
    assert!(options.validate(Bench256k, "").is_err());
}
