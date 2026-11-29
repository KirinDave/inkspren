use inkspren::ikv::{self, ReadState, StateResult};
use std::ops::Range;
use std::path::Path;
use std::process::{Command, ExitStatus};

struct EmptyState;
impl ReadState for EmptyState {
    fn full(&self, rows: Range<usize>) -> StateResult<(Vec<u16>, Vec<u16>)> {
        let words = ikv::IKV_N_FULL * 8 * 128 * rows.len();
        Ok((vec![0; words], vec![0; words]))
    }
    fn sliding(&self, rows: Range<usize>) -> StateResult<(Vec<u16>, Vec<u16>)> {
        let words = ikv::IKV_N_SWA * 8 * 128 * rows.len();
        Ok((vec![0; words], vec![0; words]))
    }
    fn conv(&self) -> StateResult<Vec<f32>> {
        Ok(vec![0.0; (ikv::IKV_N_FULL + ikv::IKV_N_SWA) * 6656 * 3])
    }
}

fn inkspren(home: &Path, args: &[&str]) -> ExitStatus {
    let mut cmd = Command::new(env!("CARGO_BIN_EXE_inkspren"));
    for (key, _) in std::env::vars_os() {
        if key.to_string_lossy().starts_with("INKSPREN__") {
            cmd.env_remove(key);
        }
    }
    cmd.args(args)
        .env("XDG_CONFIG_HOME", home)
        .env("HOME", home)
        .env("INK_OFFLINE", "1")
        .env("HIP_VISIBLE_DEVICES", "")
        .env("ROCR_VISIBLE_DEVICES", "")
        .env("CUDA_VISIBLE_DEVICES", "")
        .output()
        .unwrap()
        .status
}

#[test]
fn inspect_distinguishes_valid_cartridges_from_malformed_input_and_usage_failure() {
    let scratch = tempfile::tempdir().unwrap();
    let home = scratch.path();
    let model = home.join("nonexistent.gguf");
    let valid = home.join("valid.ikv");
    ikv::write_cartridge_checked(
        &valid,
        "witness.txt",
        0x0123456789abcdef,
        200_058,
        &[17],
        ikv::KV_FMT_FP16,
        true,
        &EmptyState,
        || Ok(()),
    )
    .unwrap();
    let malformed = home.join("bad-magic.ikv");
    std::fs::write(&malformed, vec![0_u8; ikv::IKV_ALIGN as usize]).unwrap();

    let valid = valid.to_str().unwrap();
    let malformed = malformed.to_str().unwrap();
    let model = model.to_str().unwrap();
    assert_eq!(
        inkspren(home, &["cartridge", "inspect", valid, "--model", model]).code(),
        Some(0)
    );
    assert_eq!(
        inkspren(home, &["cartridge", "inspect", malformed]).code(),
        Some(1)
    );
    assert_eq!(
        inkspren(home, &["cartridge", "inspect", malformed, valid]).code(),
        Some(1)
    );
    assert_eq!(inkspren(home, &["cartridge", "inspect"]).code(), Some(2));
}
