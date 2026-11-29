#[path = "../src/metal_startup.rs"]
mod metal_startup;

use facet::Facet;
use figue::{self as args, Driver};
use metal_startup::*;

#[derive(Debug, Facet)]
struct Cli {
    #[facet(args::subcommand)]
    command: Command,
}

#[derive(Debug, Facet)]
#[repr(u8)]
enum Command {
    Debug(DebugArgs),
    Batch(BatchRunArgs),
    BenchBatch(BatchModeArgs),
    CheckBatch(BatchArgs),
    ProfBatch(BatchModeArgs),
    Kbatch,
    BenchOffload(OffloadArgs),
    BenchMoeOpt(BatchArgs),
    #[facet(rename = "bench-256k")]
    Bench256k(SparseBenchArgs),
    #[facet(rename = "needle-10m")]
    Needle10m(NeedleArgs),
    KvProbe(ProbeArgs),
    KvShareProbe,
    PersonaCheck(PersonaArgs),
    PersonaServe(PersonaServeArgs),
}

fn parse(argv: &[&str]) -> Result<Command, String> {
    let config = args::builder::<Cli>()
        .unwrap()
        .cli(|cli| cli.args(argv.iter().copied()))
        .build();
    Driver::new(config)
        .run()
        .into_result()
        .map(|parsed| parsed.value.command)
        .map_err(|error| error.to_string())
}

#[test]
fn all_metal_diagnostics_are_typed_subcommands() {
    use DebugAction::*;
    for (name, expected) in [
        ("state", State),
        ("bw", Bw),
        ("kbench", Kbench),
        ("kgemm", Kgemm),
        ("kmode", Kmode),
        ("kmoe", Kmoe),
        ("kmoepf", Kmoepf),
        ("kpeak", Kpeak),
        ("ksg", Ksg),
        ("kvdump", Kvdump),
        ("kvprune", Kvprune),
        ("kvscreen", Kvscreen),
        ("lazytest", Lazytest),
        ("prof", Prof),
        ("prof-pf", ProfPf),
        ("qclip", Qclip),
        ("routes", Routes),
        ("vcost", Vcost),
    ] {
        let Command::Debug(debug) = parse(&["debug", name]).unwrap() else {
            panic!("wrong command")
        };
        assert_eq!(debug.action, expected);
    }
    assert!(Routes.validate("").is_err());
    assert!(Kvdump.validate("").is_err());
    assert!(Kvdump.validate("output/prefix").is_ok());
}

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

#[test]
fn release_variants_parse_their_own_arguments() {
    let mut o = ReleaseOptions::default();
    for (argv, expected) in [
        (
            &["batch", "--batch", "1,8", "--prompts", "prompts.txt"][..],
            ReleaseAction::Batch,
        ),
        (
            &["bench-batch", "--independent", "--max-mem-gib", "7.5"],
            ReleaseAction::BenchBatch,
        ),
        (&["check-batch", "--batch", "16"], ReleaseAction::CheckBatch),
        (&["prof-batch", "--shared"], ReleaseAction::ProfBatch),
        (&["kbatch"], ReleaseAction::Kbatch),
        (
            &["bench-offload", "--offload-policy", "half-nonloop"],
            ReleaseAction::BenchOffload,
        ),
        (
            &["bench-moe-opt", "--batch", "1,4,16"],
            ReleaseAction::BenchMoeOpt,
        ),
        (
            &["bench-256k", "--kv-bits", "3", "--topk-pages", "24"],
            ReleaseAction::Bench256k,
        ),
        (
            &["needle-10m", "--input", "corpus.txt", "--subtest", "1m"],
            ReleaseAction::Needle10m,
        ),
        (&["kv-probe", "--subtest", "heads"], ReleaseAction::KvProbe),
        (&["kv-share-probe"], ReleaseAction::KvShareProbe),
        (
            &["persona-check", "--eris", "e.adapter", "--ziz", "z.adapter"],
            ReleaseAction::PersonaCheck,
        ),
        (
            &[
                "persona-serve",
                "--eris",
                "e.adapter",
                "--ziz",
                "z.adapter",
                "--webui-dir",
                "web",
                "--contexts",
                "ctx",
            ],
            ReleaseAction::PersonaServe,
        ),
    ] {
        let action = match parse(argv).unwrap() {
            Command::Batch(a) => {
                a.apply(&mut o).unwrap();
                assert_eq!(o.batch, [1, 8]);
                assert_eq!(
                    o.prompts.as_deref(),
                    Some(std::path::Path::new("prompts.txt"))
                );
                ReleaseAction::Batch
            }
            Command::BenchBatch(a) => {
                a.apply(&mut o).unwrap();
                assert!(o.independent);
                assert_eq!(o.max_mem_gib, Some(7.5));
                ReleaseAction::BenchBatch
            }
            Command::CheckBatch(a) => {
                a.apply(&mut o).unwrap();
                assert_eq!(o.batch, [16]);
                ReleaseAction::CheckBatch
            }
            Command::ProfBatch(a) => {
                a.apply(&mut o).unwrap();
                assert!(o.shared && !o.independent);
                ReleaseAction::ProfBatch
            }
            Command::Kbatch => ReleaseAction::Kbatch,
            Command::BenchOffload(a) => {
                a.apply(&mut o);
                assert_eq!(o.offload_policy, "half-nonloop");
                ReleaseAction::BenchOffload
            }
            Command::BenchMoeOpt(a) => {
                a.apply(&mut o).unwrap();
                assert_eq!(o.batch, [1, 4, 16]);
                ReleaseAction::BenchMoeOpt
            }
            Command::Bench256k(a) => {
                a.apply(&mut o).unwrap();
                assert_eq!((o.kv_bits, o.topk_pages), (3, 24));
                ReleaseAction::Bench256k
            }
            Command::Needle10m(a) => {
                a.apply(&mut o);
                assert_eq!(o.subtest, "1m");
                ReleaseAction::Needle10m
            }
            Command::KvProbe(a) => {
                a.apply(&mut o);
                assert_eq!(o.subtest, "heads");
                ReleaseAction::KvProbe
            }
            Command::KvShareProbe => ReleaseAction::KvShareProbe,
            Command::PersonaCheck(a) => {
                a.apply(&mut o);
                assert_eq!(o.eris, "e.adapter");
                ReleaseAction::PersonaCheck
            }
            Command::PersonaServe(a) => {
                a.apply(&mut o);
                assert_eq!(o.webui_dir, "web");
                ReleaseAction::PersonaServe
            }
            Command::Debug(_) => panic!("wrong command"),
        };
        assert_eq!(action, expected);
        assert!(o.validate(action, "reference").is_ok());
    }
    assert!(parse(&["kbatch", "--eris", "adapter"]).is_err());
    assert!(parse(&["persona-serve", "--eris", "adapter"]).is_err());
    let Command::Batch(a) = parse(&["batch", "--batch", "1,0"]).unwrap() else {
        panic!("wrong command")
    };
    assert!(a.apply(&mut o).is_err());
}
