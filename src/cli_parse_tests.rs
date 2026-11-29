//! Representative invocations whose parsed `Opts` must survive a parser migration.
//!
//! Every case goes through the same entry point `main` uses, so these pin the public surface
//! (commands, aliases, defaults, and explicit-versus-omitted flags) independently of how it is parsed.
//! Asset resolution (`resolve_startup`) stays out of it: it may download a multi-gigabyte model.

use super::*;
use figue::MockEnv;

/// Parse like the executable, but against an empty environment and an empty config directory so the
/// machine running the tests cannot contribute a layer.
fn parse(args: &[&str]) -> (String, Opts) {
    let dir = tempfile::tempdir().unwrap();
    let parsed = startup::parse(
        args.iter().map(|s| s.to_string()),
        Some(MockEnv::default()),
        Some(dir.path().to_path_buf()),
    )
    .unwrap_or_else(|error| panic!("{}: {error:?}", args.join(" ")));
    let command = parsed.command.as_str().to_string();
    validate(&command, &parsed).unwrap_or_else(|message| panic!("{}: {message}", args.join(" ")));
    startup_options(&command, &parsed)
        .map(|options| (command, options))
        .unwrap_or_else(|error| panic!("{}: {error}", args.join(" ")))
}

#[test]
fn no_arguments_prints_help_like_the_help_command() {
    assert!(matches!(
        startup::parse([], Some(MockEnv::default()), None),
        Err(startup::ParseError::Help)
    ));
    assert_eq!(parse(&["help"]).0, "help");
}

#[test]
fn run_defaults() {
    let (command, o) = parse(&["run"]);
    assert_eq!(command, "run");
    assert_eq!(o.model, "auto");
    assert_eq!(o.prompt, "Write a haiku about the ocean.");
    assert_eq!(o.n, 2048);
    assert!(!o.n_set);
    assert_eq!(o.ctx, None);
    assert!(!o.raw);
    assert_eq!(o.effort, "high");
    assert!(o.system.is_empty());
    assert_eq!(o.temp, 1.0);
    assert_eq!(o.top_p, 0.95);
    assert_eq!(o.top_k, 64);
    assert_ne!(o.seed, 0, "an omitted seed is drawn from the clock");
    assert!(!o.hide_thinking);
    assert!(!o.quiet);
    assert_eq!(o.stop, 1);
    assert!(o.reference.is_empty());
    assert!(!o.kv8 && !o.kv_disk);
    assert!(o.patches.is_empty() && !o.no_patch);
    assert_eq!(o.drafter, DrafterChoice::Auto);
    assert!(!o.registered_iq3);
}

#[test]
fn explicit_short_and_long_aliases() {
    let (command, o) = parse(&[
        "run", "-m", "./q4", "-p", "hello there", "-n", "7", "-c", "4096", "--effort", "low",
        "--system", "be terse", "--temp", "0", "--top-p", "0.5", "--top-k", "7", "--seed", "41",
        "--hide-thinking", "-q", "--stop", "3", "--ref", "ref/dump", "--raw",
    ]);
    assert_eq!(command, "run");
    assert_eq!(o.model, "./q4");
    assert_eq!(o.prompt, "hello there");
    assert_eq!(o.n, 7);
    assert!(o.n_set);
    assert_eq!(o.ctx, Some(4096));
    assert_eq!(o.effort, "low");
    assert_eq!(o.system, "be terse");
    assert_eq!(o.temp, 0.0, "an explicit zero is kept, not treated as omitted");
    assert_eq!(o.top_p, 0.5);
    assert_eq!(o.top_k, 7);
    assert_eq!(o.seed, 41);
    assert!(o.hide_thinking);
    assert!(o.quiet);
    assert_eq!(o.stop, 3);
    assert_eq!(o.reference, "ref/dump");
    assert!(o.raw);

    let (_, o) = parse(&["run", "--model", "iq3", "--prompt", "x", "--ctx", "64"]);
    assert_eq!(o.model, "iq3");
    assert_eq!(o.prompt, "x");
    assert_eq!(o.ctx, Some(64));
}

#[test]
fn greedy_is_an_explicit_zero_temperature() {
    let (_, o) = parse(&["run", "--greedy", "--temp", "0.7"]);
    assert_eq!(o.temp, 0.7, "the last flag wins");
    let (_, o) = parse(&["run", "--temp", "0.7", "--greedy"]);
    assert_eq!(o.temp, 0.0);
}

#[test]
fn patches_drafter_and_cache_flags() {
    let (_, o) = parse(&[
        "run", "--patch", "loop-escape", "--patch", "policy:p.json", "--drafter", "dflash2",
        "--kv8", "--kv-disk",
    ]);
    assert_eq!(o.patches, ["loop-escape", "policy:p.json"]);
    assert_eq!(o.drafter, DrafterChoice::DFlash2);
    assert!(o.kv8 && o.kv_disk, "parse accepts both; resolve_startup rejects the combination later");
    let (_, o) = parse(&["run", "--no-patch", "--drafter", "off"]);
    assert!(o.no_patch);
    assert_eq!(o.drafter, DrafterChoice::Off);
}

#[test]
fn prompt_file_replaces_the_prompt() {
    let file = tempfile::NamedTempFile::new().unwrap();
    std::fs::write(file.path(), "from a file").unwrap();
    let (_, o) = parse(&["run", "-f", file.path().to_str().unwrap()]);
    assert_eq!(o.prompt, "from a file");
    let (_, o) = parse(&["run", "--file", file.path().to_str().unwrap()]);
    assert_eq!(o.prompt, "from a file");
}

#[cfg(all(feature = "serve", target_os = "linux", target_arch = "x86_64"))]
#[test]
fn serve_options() {
    let (command, o) = parse(&[
        "serve", "--port", "0", "--parking-ram-mib", "1", "--parking-sessions", "2",
        "--parking-device-after", "3", "--parking-disk", "/tmp/inky", "--parking-disk-mib", "4",
        "--parking-disk-after", "5", "--active-requests", "2", "--active-kv-mib", "100",
        "--admitted-requests", "4", "--output-buffer-kib", "8", "--tool-prefix-file", "f.txt",
    ]);
    assert_eq!(command, "serve");
    assert_eq!(o.port, 0);
    assert_eq!(o.parking.ram_mib, 1);
    assert_eq!(o.parking.sessions, 2);
    assert_eq!(o.parking.device_after_s, 3);
    assert_eq!(o.parking.disk_dir.as_deref(), Some(std::path::Path::new("/tmp/inky")));
    assert_eq!(o.parking.disk_mib, 4);
    assert_eq!(o.parking.disk_after_s, 5);
    assert_eq!(o.concurrency.active_requests, 2);
    assert_eq!(o.concurrency.active_kv_mib, 100);
    assert_eq!(o.concurrency.admitted_requests, 4);
    assert_eq!(o.concurrency.output_buffer_kib, 8);
    assert_eq!(o.tool_prefix_files, [std::path::PathBuf::from("f.txt")]);
    assert_eq!(o.concurrency.active_device_kv_mib, None);

    let (_, o) = parse(&["serve", "--active-device-kv-mib", "16"]);
    assert_eq!(o.concurrency.active_device_kv_mib, Some(16));
    let (_, o) = parse(&["serve"]);
    assert_eq!(o.port, 8899);
    assert_eq!(o.concurrency.active_requests, 3);
    assert_eq!(o.concurrency.active_kv_mib, 2048);
    assert_eq!(o.concurrency.admitted_requests, 8);
    assert_eq!(o.concurrency.output_buffer_kib, 64);
    assert_eq!(o.parking.ram_mib, 512);
    assert_eq!(o.parking.sessions, 8);
    assert_eq!(o.parking.device_after_s, 60);
    assert_eq!(o.parking.disk_dir, None);
    assert_eq!(o.parking.disk_mib, 2048);
    assert_eq!(o.parking.disk_after_s, 900);
}

#[cfg(all(
    target_os = "linux",
    target_arch = "x86_64",
    any(feature = "rocm", feature = "cuda")
))]
#[test]
fn private_chat_options() {
    let (command, o) = parse(&["chat", "--local-slots"]);
    assert_eq!(command, "chat");
    assert!(o.local_slots);
    let (_, o) = parse(&["chat", "--reuse-prefix-tokens", "32", "--ctx", "64"]);
    assert_eq!(o.reuse_prefix_tokens, Some(32));
    assert_eq!(o.ctx, Some(64));
}

#[cfg(all(
    target_os = "linux",
    target_arch = "x86_64",
    any(feature = "rocm", feature = "cuda")
))]
#[test]
fn native_cache_and_profile_options() {
    let (_, o) = parse(&["run", "--kv-v8-on-spill", "--profile", "reference"]);
    assert!(o.kv_v8_on_spill);
    assert_eq!(o.gpu_profile, Some(gpu::Profile::Reference));
    let (_, o) = parse(&["run"]);
    assert_eq!(o.gpu_profile, None);
    assert_eq!(o.guidance, guidance::Guidance::Hidden, "generation defaults to hidden guidance");
    let (_, o) = parse(&["run", "--loopcd", "off"]);
    assert_eq!(o.guidance, guidance::Guidance::Off);
    let (_, o) = parse(&["bench"]);
    assert_eq!(o.guidance, guidance::Guidance::Off, "diagnostics are never guided");
}

#[cfg(all(target_os = "linux", target_arch = "x86_64", feature = "rocm"))]
#[test]
fn rocm_cache_options() {
    let (_, o) = parse(&["run", "--kv4", "sparse"]);
    assert_eq!(o.kv4, Some(gpu::Kv4Selection::Sparse));
    let (_, o) = parse(&["run", "--kv-exact"]);
    assert!(o.kv_exact);
    assert!(!o.kv8);
}

#[test]
fn help_is_a_command_not_an_error() {
    assert_eq!(parse(&["help"]).0, "help");
}

#[test]
fn drafter_values_and_sampling_survive_into_resolve_startup() {
    let (command, mut o) = parse(&[
        "chat", "--drafter", "dflash2", "--temp", "0.6", "--seed", "41", "--model", "./q4",
    ]);
    assert_eq!(command, "chat");
    assert_eq!(o.temp, 0.6);
    assert_eq!(o.seed, 41);
    assert_eq!(o.drafter, DrafterChoice::DFlash2);
    assert!(resolve_startup(&command, &mut o).is_err(), "./q4 does not exist");
    assert!(matches!(target_choice("./q4", crate::assets::TargetKind::Iq3), crate::assets::TargetChoice::Local(path) if path == std::path::PathBuf::from("./q4")));
}

#[test]
fn a_scalar_or_boolean_flag_given_twice_keeps_the_last_one_like_the_sequential_parser() {
    let (_, o) = parse(&["run", "--temp", "0.1", "--temp", "0.2", "-m", "a", "--model", "b", "--raw"]);
    assert_eq!(o.temp, 0.2);
    assert_eq!(o.model, "b");
    assert!(o.raw);
    let (_, o) = parse(&["run", "--temp=0.3", "--temp", "0.4"]);
    assert_eq!(o.temp, 0.4);
    let (_, o) = parse(&["run", "--patch", "a", "--patch", "b", "--patch", "c"]);
    assert_eq!(o.patches, ["a", "b", "c"], "lists still accumulate in order");
}

#[test]
fn prompt_file_and_prompt_text_follow_the_last_one_written() {
    let file = tempfile::NamedTempFile::new().unwrap();
    std::fs::write(file.path(), "from a file").unwrap();
    let path = file.path().to_str().unwrap();
    let (_, o) = parse(&["run", "-p", "hi", "-f", path]);
    assert_eq!(o.prompt, "from a file");
    let (_, o) = parse(&["run", "-f", path, "-p", "hi"]);
    assert_eq!(o.prompt, "hi");
}

#[cfg(all(feature = "serve", target_os = "linux", target_arch = "x86_64"))]
#[test]
fn serve_only_flags_on_other_commands_are_rejected_but_ignored_from_the_file() {
    let dir = tempfile::tempdir().unwrap();
    let parsed = startup::parse(
        ["run", "--port", "9"].map(String::from),
        Some(MockEnv::default()),
        Some(dir.path().to_path_buf()),
    )
    .unwrap();
    assert_eq!(validate("run", &parsed).unwrap_err(), "--port is only supported by serve");
    std::fs::create_dir_all(dir.path().join("inkspren")).unwrap();
    std::fs::write(dir.path().join("inkspren/config.jsonc"), r#"{"port": 9}"#).unwrap();
    let parsed = startup::parse(["run"].map(String::from), Some(MockEnv::default()), Some(dir.path().to_path_buf())).unwrap();
    assert!(validate("run", &parsed).is_ok(), "a value from the file is merely unused");
    assert_eq!(startup_options("run", &parsed).unwrap().port, 9);
}
