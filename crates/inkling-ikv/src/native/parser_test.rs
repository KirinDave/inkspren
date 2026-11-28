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
