use inkspren::ikv::{self, ReadState, StateResult};
use std::ops::Range;
use std::path::{Path, PathBuf};
use std::process::{Command, Output};

struct Scratch(PathBuf);
impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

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

fn inkspren(home: &Path, args: &[&str]) -> Output {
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
}

#[test]
fn inspect_reports_valid_metadata_and_fails_on_malformed_files() {
    let scratch =
        Scratch(std::env::temp_dir().join(format!("inkspren-ikv-cli-{}", std::process::id())));
    std::fs::create_dir(&scratch.0).unwrap();
    let valid = scratch.0.join("valid.ikv");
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
    let malformed = scratch.0.join("bad-magic.ikv");
    std::fs::write(&malformed, vec![0_u8; ikv::IKV_ALIGN as usize]).unwrap();

    let output = inkspren(
        &scratch.0,
        &["cartridge", "inspect", valid.to_str().unwrap()],
    );
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let out = String::from_utf8(output.stdout).unwrap();
    assert!(
        out.contains("witness.txt") && out.contains("0123456789abcdef") && out.contains("FP16")
    );

    // Keep inspecting later paths, but fail overall when any one is malformed.
    let output = inkspren(
        &scratch.0,
        &[
            "cartridge",
            "inspect",
            malformed.to_str().unwrap(),
            valid.to_str().unwrap(),
        ],
    );
    assert_eq!(output.status.code(), Some(1));
    assert!(String::from_utf8_lossy(&output.stderr).contains("bad-magic.ikv"));
    assert!(String::from_utf8_lossy(&output.stdout).contains("witness.txt"));

    let output = inkspren(&scratch.0, &["cartridge", "inspect"]);
    assert_eq!(output.status.code(), Some(2));
}
