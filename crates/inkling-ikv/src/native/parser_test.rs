use super::parse;

#[test]
fn retained_plan_keeps_attachment_order_and_rejects_empty_turns() {
    let parse_words = |words: &[&str]| parse(words.iter().map(|s| s.to_string()));
    let plan = parse_words(&[
        "-m",
        "pinned.gguf",
        "--loopcd",
        "hidden",
        "--source",
        "west.txt",
        "--source",
        "east.txt",
        "--ikv",
        "new-west.ikv",
        "--ikv",
        "new-east.ikv",
        "--question",
        "east?",
        "--follow-up",
        "west?",
        "--import-known-cartridge",
    ])
    .unwrap();
    assert_eq!(plan.sources, ["west.txt", "east.txt"]);
    assert_eq!(plan.carts, ["new-west.ikv", "new-east.ikv"]);
    assert_eq!(plan.question, "east?");
    assert_eq!(plan.follow_ups, ["west?"]);
    assert!(parse_words(&["-m", "pinned.gguf", "--loopcd", "hidden", "--follow-up", ""]).is_err());
}

#[test]
fn pack_has_no_prefix_mode_option() {
    let args = [
        "-m",
        "pinned.gguf",
        "--loopcd",
        "hidden",
        "-i",
        "file.txt",
        "-o",
        "file.ikv",
    ];
    assert!(parse(args.into_iter().map(String::from)).is_ok());
    assert!(parse(
        args.into_iter()
            .chain(["--prefix-conditioned"])
            .map(String::from)
    )
    .is_err());
}

#[test]
#[ignore = "requires the native IQ3 GPU and INK_TEST_MODEL"]
fn pack_archives_only_the_conditioned_file_rows() -> super::StateResult<()> {
    use super::*;
    let root = std::env::temp_dir().join(format!("ikv-conditioned-pack-{}", std::process::id()));
    std::fs::create_dir(&root)?;
    let result = (|| -> StateResult<()> {
        let source = root.join("file.txt");
        let output = root.join("file.ikv");
        std::fs::write(&source, b"The west ledger lists an oriole.\n")?;
        let mut engine = Native::open(
            &std::env::var("INK_TEST_MODEL")?,
            Some(1024),
            Guidance::Hidden,
        )?;
        let tk = engine.tokenizer();
        let (doc, _, _, _) = ikv::collect_input_document(source.to_str().unwrap())?;
        let file_ids = tk.encode(&doc, false);
        let origin = ikv::canonical_file_prefix(&tk).len();
        pack(
            &mut engine,
            &tk,
            &Args {
                input: Some(source.to_string_lossy().into_owned()),
                output: Some(output.to_string_lossy().into_owned()),
                ..Default::default()
            },
        )?;
        assert_eq!(engine.position(), origin + file_ids.len());
        let cart = MountedIkv::open(output.to_str().unwrap())?;
        assert_ne!(cart.header.flags & IKV_FLAG_PREFIX_CONDITIONED, 0);
        assert_eq!(cart.read_all_tokens()?, file_ids);
        let (keys, values, _, _) = cart.decode_full_kv_range(0, file_ids.len())?;
        let real_full = engine.read(Family::Full, origin..engine.position())?;
        assert_eq!((keys, values), (real_full.keys, real_full.values));
        let (keys, values, _) = cart.decode_sliding_range(0..file_ids.len())?;
        let real_swa = engine.read(Family::Sliding, origin..engine.position())?;
        assert_eq!((keys, values), (real_swa.keys, real_swa.values));
        Ok(())
    })();
    let cleanup = std::fs::remove_dir_all(root);
    result?;
    Ok(cleanup?)
}
