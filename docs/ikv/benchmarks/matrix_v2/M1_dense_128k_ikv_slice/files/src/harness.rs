//! Interactive coding-agent TUI harness for `inkling-ikv` (`inkling-ikv tui` / `harness`).
//!
//! Combines:
//! - Strict canonical-path permission policy (`permissions.rs`)
//! - Live `.shadow-ikv/` manifest & stale-hash tracking (`shadow.rs`)
//! - Real-time Dual Token Telemetry (`telemetry.rs`)
//! - Zero-dependency JSON tool parser & workspace tools (`tools.rs`)
//! - Single-Engine cooperative GPU scheduler with preemptible 256-tok idle background `.ikv`
//!   compilation & live `.ikv` stitch mounting (`worker.rs`)
//! - Split-pane ANSI TUI + `--plain` REPL fallback (`tui.rs`)

pub mod permissions;
pub mod shadow;
pub mod telemetry;
pub mod tools;
pub mod tui;
pub mod worker;

use crate::harness::permissions::PermissionPolicy;
use crate::harness::shadow::ShadowStore;
use crate::harness::tools::build_system_prompt;
use crate::harness::tui::{is_interactive_tty, run_plain_loop, run_tui_loop};
use crate::harness::worker::{WorkerConfig, WorkerEvent, WorkerHandle};
use std::path::PathBuf;
use std::sync::{Arc, Mutex};

#[derive(Clone, Debug)]
pub struct HarnessOpts {
    pub workdir: String,
    pub shadow_dir: Option<String>,
    pub model: String,
    pub ctx: usize,
    pub max_new: usize,
    pub kv_bits: u32,
    pub effort: f32,
    pub temp: f32,
    pub strict_edits_only: bool,
    pub no_shadow: bool,
    pub plain: bool,
    pub sparse: bool,
    pub top_k_pages: usize,
}

pub fn run_harness(opts: HarnessOpts) {
    let wd_path = PathBuf::from(&opts.workdir);
    let wd_canon = match std::fs::canonicalize(&wd_path) {
        Ok(p) => p,
        Err(e) => {
            eprintln!("[harness] error: cannot resolve --dir {}: {e}", opts.workdir);
            std::process::exit(1);
        }
    };
    let shadow_path = match &opts.shadow_dir {
        Some(s) if !s.trim().is_empty() => PathBuf::from(s),
        _ => wd_canon.join(".shadow-ikv"),
    };

    let policy = match PermissionPolicy::new(&wd_canon, &shadow_path, opts.strict_edits_only) {
        Ok(p) => p,
        Err(e) => {
            eprintln!("[harness] permission policy error: {e}");
            std::process::exit(1);
        }
    };

    let mut store = match ShadowStore::open(wd_canon.clone(), policy.shadow_dir().to_path_buf()) {
        Ok(s) => s,
        Err(e) => {
            eprintln!("[harness] shadow store error: {e}");
            std::process::exit(1);
        }
    };
    let initial_stats = match store.scan_workspace() {
        Ok(st) => st,
        Err(e) => {
            eprintln!("[harness] initial workspace scan warning: {e}");
            store.stats()
        }
    };

    let workdir_name = wd_canon
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("workspace")
        .to_string();
    let model_short = opts
        .model
        .rsplit('/')
        .next()
        .unwrap_or(&opts.model)
        .trim_end_matches(".gguf")
        .to_string();

    eprintln!(
        "[harness] workdir: {} ({} text files, {} fresh .ikv in {})",
        wd_canon.display(),
        initial_stats.total,
        initial_stats.fresh,
        policy.shadow_dir().display()
    );
    let mode_desc = if opts.sparse {
        format!("Kv256k-Sparse (ctx={}, top-k={})", opts.ctx, opts.top_k_pages)
    } else {
        format!("Dense FP16 (ctx={})", opts.ctx)
    };
    eprintln!(
        "[harness] loading single-engine Inkling 2 Mini [{mode_desc}, kv-bits={}, effort={}]...",
        opts.kv_bits, opts.effort
    );

    let shadow_arc = Arc::new(Mutex::new(store));
    let worker_cfg = WorkerConfig {
        model: opts.model.clone(),
        ctx: opts.ctx,
        kv_bits: opts.kv_bits,
        effort: opts.effort,
        max_new: opts.max_new,
        temp: opts.temp,
        no_shadow: opts.no_shadow,
        sparse: opts.sparse,
        top_k_pages: opts.top_k_pages,
        system_prompt: build_system_prompt(&workdir_name),
    };
    let worker = WorkerHandle::spawn(worker_cfg, Arc::clone(&shadow_arc));

    // Wait for Engine::load on Thread 2 BEFORE entering alternate screen so load diagnostics
    // print cleanly and startup errors exit without terminal flicker.
    let (max_ctx, kv_mode_label) = loop {
        match worker.evt_rx.recv() {
            Ok(WorkerEvent::Ready {
                vocab,
                max_ctx,
                kv_mode_label,
            }) => {
                eprintln!(
                    "[harness] engine ready (vocab={vocab}, max_ctx={max_ctx}, backend={kv_mode_label})"
                );
                break (max_ctx, kv_mode_label);
            }
            Ok(WorkerEvent::InitError(e)) => {
                eprintln!("[harness] startup error: {e}");
                worker.shutdown();
                std::process::exit(1);
            }
            Ok(_) => {}
            Err(_) => {
                eprintln!("[harness] GPU worker exited unexpectedly during load");
                std::process::exit(1);
            }
        }
    };

    let use_plain = opts.plain || !is_interactive_tty();
    let res = if use_plain {
        run_plain_loop(
            workdir_name,
            model_short,
            kv_mode_label,
            opts.effort,
            max_ctx,
            policy,
            shadow_arc,
            worker,
        )
    } else {
        run_tui_loop(
            workdir_name,
            model_short,
            kv_mode_label,
            opts.effort,
            max_ctx,
            policy,
            shadow_arc,
            worker,
        )
    };

    if let Err(e) = res {
        eprintln!("[harness] error: {e}");
        std::process::exit(1);
    }
}

// =============================================================================
// CPU-Only Unit Tests (ZERO GGUF Load, ZERO GPU Allocations)
// =============================================================================

#[cfg(test)]
mod tests {
    use super::permissions::{PermissionDecision, PermissionPolicy, ToolAction};
    use super::shadow::{ShadowState, ShadowStore, MAX_SHADOW_FILE_BYTES};
    use super::telemetry::TokenTelemetry;
    use super::tools::{
        build_tool_declare_json, exec_edit_file, extract_tool_calls, parse_json,
        parse_native_tool_call, strip_tool_call_blocks, ParsedToolCall,
    };
    use std::os::unix::fs::symlink;
    use std::path::{Path, PathBuf};
    use std::sync::atomic::{AtomicU64, Ordering};

    static TEST_SEQ: AtomicU64 = AtomicU64::new(0);

    struct TestDir {
        path: PathBuf,
    }

    impl TestDir {
        fn new(label: &str) -> Self {
            let seq = TEST_SEQ.fetch_add(1, Ordering::Relaxed);
            let p = std::env::temp_dir().join(format!(
                "inkling_harness_test_{}_{}_{seq}",
                label,
                std::process::id()
            ));
            let _ = std::fs::remove_dir_all(&p);
            std::fs::create_dir_all(&p).expect("create test temp dir");
            Self { path: p }
        }

        fn path(&self) -> &Path {
            &self.path
        }
    }

    impl Drop for TestDir {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.path);
        }
    }

    #[test]
    fn test_permission_policy_in_workdir_traversal_symlinks_protected_and_strict() {
        let root = TestDir::new("perm");
        let workdir = root.path().join("ws");
        let outside = root.path().join("outside");
        std::fs::create_dir_all(workdir.join("src")).unwrap();
        std::fs::create_dir_all(workdir.join(".git/hooks")).unwrap();
        std::fs::create_dir_all(workdir.join(".shadow-ikv")).unwrap();
        std::fs::create_dir_all(&outside).unwrap();

        std::fs::write(workdir.join("src/lib.rs"), "pub fn ok() {}\n").unwrap();
        std::fs::write(outside.join("secret.txt"), "top secret\n").unwrap();
        std::fs::write(workdir.join(".git/config"), "[core]\n").unwrap();

        // Live symlink escaping workdir & broken symlink pointing outside workdir
        symlink(&outside, workdir.join("escape_dir")).unwrap();
        symlink(outside.join("future_file.txt"), workdir.join("broken_escape")).unwrap();

        let shadow_dir = workdir.join(".shadow-ikv");
        let mut policy = PermissionPolicy::new(&workdir, &shadow_dir, false).unwrap();

        // 1. In-workdir edit & new nested write -> AutoAllow
        let d_edit = policy
            .evaluate(&ToolAction::EditFile {
                path: "src/lib.rs".into(),
                old_len: 4,
                new_len: 5,
            })
            .unwrap();
        assert!(matches!(d_edit, PermissionDecision::AutoAllow { .. }));

        let d_new = policy
            .evaluate(&ToolAction::WriteFile {
                path: "src/brand_new_dir/mod.rs".into(),
                bytes: 20,
            })
            .unwrap();
        assert!(matches!(d_new, PermissionDecision::AutoAllow { .. }));

        // 2. `../` traversal (both existing and via non-existent prefix) -> RequirePrompt!
        for bad_path in [
            "../outside/secret.txt",
            "src/../../outside/secret.txt",
            "does_not_exist/../../outside/new.txt",
        ] {
            let d_w = policy
                .evaluate(&ToolAction::WriteFile {
                    path: bad_path.into(),
                    bytes: 10,
                })
                .unwrap();
            assert!(
                matches!(d_w, PermissionDecision::RequirePrompt { .. }),
                "traversal write must prompt: {bad_path}"
            );

            let d_r = policy
                .evaluate(&ToolAction::ReadFile {
                    path: bad_path.into(),
                })
                .unwrap();
            assert!(
                matches!(d_r, PermissionDecision::RequirePrompt { .. }),
                "traversal read must prompt: {bad_path}"
            );
        }

        // 3. Symlink escape (both live symlink dir and broken symlink target) -> RequirePrompt!
        let d_sym_r = policy
            .evaluate(&ToolAction::ReadFile {
                path: "escape_dir/secret.txt".into(),
            })
            .unwrap();
        assert!(matches!(d_sym_r, PermissionDecision::RequirePrompt { .. }));

        let d_sym_w = policy
            .evaluate(&ToolAction::WriteFile {
                path: "escape_dir/pwn.txt".into(),
                bytes: 3,
            })
            .unwrap();
        assert!(matches!(d_sym_w, PermissionDecision::RequirePrompt { .. }));

        let d_broken_w = policy
            .evaluate(&ToolAction::WriteFile {
                path: "broken_escape".into(),
                bytes: 3,
            })
            .unwrap();
        assert!(
            matches!(d_broken_w, PermissionDecision::RequirePrompt { .. }),
            "broken symlink pointing outside workdir must NEVER auto-allow"
        );

        // 4. `.git/` and `.shadow-ikv/` edit/write protection -> RequirePrompt!
        for prot in [
            ".git/config",
            ".git/hooks/pre-commit",
            ".shadow-ikv/manifest.tsv",
            ".shadow-ikv/deadbeef.ikv",
        ] {
            let d = policy
                .evaluate(&ToolAction::WriteFile {
                    path: prot.into(),
                    bytes: 8,
                })
                .unwrap();
            assert!(
                matches!(d, PermissionDecision::RequirePrompt { .. }),
                "protected path must prompt: {prot}"
            );
        }

        // 5. `delete_file` even inside workdir -> ALWAYS RequirePrompt!
        let d_del = policy
            .evaluate(&ToolAction::DeleteFile {
                path: "src/lib.rs".into(),
            })
            .unwrap();
        assert!(matches!(d_del, PermissionDecision::RequirePrompt { .. }));

        // 6. `run_command` -> ALWAYS RequirePrompt, session grant applies ONLY to exact cmd!
        let d_cmd = policy
            .evaluate(&ToolAction::RunCommand {
                command: "cargo test --offline".into(),
            })
            .unwrap();
        let key = match d_cmd {
            PermissionDecision::RequirePrompt { session_key, .. } => session_key,
            other => panic!("expected RequirePrompt for run_command, got {other:?}"),
        };
        policy.grant_session(key);

        let d_cmd_same = policy
            .evaluate(&ToolAction::RunCommand {
                command: "cargo test --offline".into(),
            })
            .unwrap();
        assert!(matches!(d_cmd_same, PermissionDecision::SessionAllow { .. }));

        let d_cmd_other = policy
            .evaluate(&ToolAction::RunCommand {
                command: "rm -rf /tmp/foo".into(),
            })
            .unwrap();
        assert!(matches!(d_cmd_other, PermissionDecision::RequirePrompt { .. }));

        // 7. Default read auto-allow vs `--strict-edits-only` prompting reads while keeping edits auto!
        let d_read_default = policy
            .evaluate(&ToolAction::ReadFile {
                path: "src/lib.rs".into(),
            })
            .unwrap();
        assert!(matches!(d_read_default, PermissionDecision::AutoAllow { .. }));

        assert!(policy.toggle_strict());
        let d_read_strict = policy
            .evaluate(&ToolAction::ReadFile {
                path: "src/lib.rs".into(),
            })
            .unwrap();
        assert!(matches!(d_read_strict, PermissionDecision::RequirePrompt { .. }));

        let d_list_strict = policy
            .evaluate(&ToolAction::ListFiles { path: ".".into() })
            .unwrap();
        assert!(matches!(d_list_strict, PermissionDecision::RequirePrompt { .. }));

        let d_edit_strict = policy
            .evaluate(&ToolAction::EditFile {
                path: "src/lib.rs".into(),
                old_len: 2,
                new_len: 2,
            })
            .unwrap();
        assert!(
            matches!(d_edit_strict, PermissionDecision::AutoAllow { .. }),
            "in-workdir edits stay auto-allowed in strict-edits-only mode"
        );
    }

    #[test]
    fn test_shadow_store_scan_manifest_staleness_and_priority_requeue() {
        let root = TestDir::new("shadow");
        let workdir = root.path().join("repo");
        let shadow_dir = workdir.join(".shadow-ikv");
        std::fs::create_dir_all(workdir.join("src")).unwrap();
        std::fs::create_dir_all(workdir.join("target/debug")).unwrap();
        std::fs::create_dir_all(workdir.join("node_modules/pkg")).unwrap();
        std::fs::create_dir_all(workdir.join(".git/objects")).unwrap();

        std::fs::write(workdir.join("src/a.rs"), "pub const A: u32 = 1;\n").unwrap();
        std::fs::write(workdir.join("src/b.rs"), "pub const B: u32 = 2;\n").unwrap();
        // Skipped files: binary NUL byte, > 512 KiB, skipped dirs
        std::fs::write(workdir.join("src/blob.dat"), b"abc\0def").unwrap();
        std::fs::write(
            workdir.join("src/huge.txt"),
            vec![b'x'; (MAX_SHADOW_FILE_BYTES + 128) as usize],
        )
        .unwrap();
        std::fs::write(workdir.join("target/debug/out.rs"), "ignored").unwrap();
        std::fs::write(workdir.join("node_modules/pkg/index.js"), "ignored").unwrap();
        std::fs::write(workdir.join(".git/objects/x"), "ignored").unwrap();

        let wd_canon = std::fs::canonicalize(&workdir).unwrap();
        let mut store = ShadowStore::open(wd_canon.clone(), shadow_dir.clone()).unwrap();
        let st = store.scan_workspace().unwrap();
        assert_eq!(st.total, 2, "only src/a.rs and src/b.rs should be indexed");
        assert_eq!(st.queued, 2);
        assert!(store.manifest_path().is_file());

        // Mark src/a.rs as Fresh with a placeholder `.ikv` on disk & persist manifest
        let entry_a = store.entry("src/a.rs").unwrap().clone();
        let ikv_name = format!("{:016x}.ikv", entry_a.fnv1a_hash);
        std::fs::write(shadow_dir.join(&ikv_name), b"IKV1_PLACEHOLDER").unwrap();
        store
            .mark_fresh(
                "src/a.rs",
                entry_a.fnv1a_hash,
                entry_a.size,
                entry_a.mtime_secs,
                ikv_name.clone(),
                128,
                16,
            )
            .unwrap();

        // Reload ShadowStore fresh from manifest.tsv and verify Fresh state survives + hits!
        let mut reloaded = ShadowStore::open(wd_canon.clone(), shadow_dir.clone()).unwrap();
        let st2 = reloaded.scan_workspace().unwrap();
        assert_eq!(st2.fresh, 1);
        assert_eq!(st2.queued, 1);
        assert!(reloaded.fresh_ikv_for("src/a.rs").is_some());

        // Edit src/a.rs with the EXACT SAME byte length (same-second mtime & same size!)
        let summary = exec_edit_file(
            &wd_canon.join("src/a.rs"),
            "pub const A: u32 = 1;",
            "pub const A: u32 = 9;",
            false,
        )
        .unwrap();
        assert_eq!(summary.replacements, 1);

        // Live hash check in `fresh_ikv_for` MUST immediately detect staleness & bump to front!
        assert!(reloaded.fresh_ikv_for("src/a.rs").is_none());
        assert_eq!(
            reloaded.entry("src/a.rs").unwrap().status,
            ShadowState::Stale
        );
        let q = reloaded.queue_snapshot();
        assert_eq!(q.first().map(|s| s.as_str()), Some("src/a.rs"));

        // Re-scan after edit also keeps src/a.rs Stale and prioritized ahead of src/b.rs
        let mut reloaded2 = ShadowStore::open(wd_canon, shadow_dir).unwrap();
        let st3 = reloaded2.scan_workspace().unwrap();
        assert_eq!(st3.stale, 1);
        assert_eq!(st3.fresh, 0);
        assert_eq!(
            reloaded2.pop_next_compile().unwrap().rel_path,
            "src/a.rs"
        );
    }

    #[test]
    fn test_tool_call_json_extraction_and_edit_file_exact_replacement() {
        let model_out = r#"I will inspect the file and apply the fix.
<tool_call>{"tool":"read_file","path":"src/main.rs","start_line":1,"end_line":40}</tool_call>
<tool_call>
```json
{
  "tool": "edit_file",
  "path": "src/demo.rs",
  "old_str": "let x = \"old\nval\\t\u0041\";",
  "new_str": "let x = \"new\nval\\tB\";"
}
```
</tool_call>
<tool_call>{"tool":"run_command","command":"cargo test --offline"}"#;

        let calls = extract_tool_calls(model_out);
        assert_eq!(calls.len(), 3);
        assert_eq!(
            calls[0].as_ref().unwrap(),
            &ParsedToolCall::ReadFile {
                path: "src/main.rs".into(),
                start_line: Some(1),
                end_line: Some(40),
            }
        );
        assert_eq!(
            calls[1].as_ref().unwrap(),
            &ParsedToolCall::EditFile {
                path: "src/demo.rs".into(),
                old_str: "let x = \"old\nval\\tA\";".into(),
                new_str: "let x = \"new\nval\\tB\";".into(),
                replace_all: false,
            }
        );
        assert_eq!(
            calls[2].as_ref().unwrap(),
            &ParsedToolCall::RunCommand {
                command: "cargo test --offline".into(),
            }
        );

        let prose = strip_tool_call_blocks(model_out);
        assert_eq!(prose, "I will inspect the file and apply the fix.");

        // Test `exec_edit_file` exact replacement semantics
        let root = TestDir::new("edit");
        let f = root.path().join("sample.rs");
        std::fs::write(&f, "fn foo() { let a = 1; }\nfn bar() { let a = 1; }\n").unwrap();

        // Ambiguous match fails when replace_all == false
        assert!(exec_edit_file(&f, "let a = 1;", "let a = 2;", false).is_err());
        // Missing text fails
        assert!(exec_edit_file(&f, "nonexistent", "x", false).is_err());
        // Empty old_str fails
        assert!(exec_edit_file(&f, "", "x", false).is_err());

        // Unique match succeeds
        let s1 = exec_edit_file(&f, "fn foo() { let a = 1; }", "fn foo() { let a = 42; }", false)
            .unwrap();
        assert_eq!(s1.replacements, 1);
        let after1 = std::fs::read_to_string(&f).unwrap();
        assert!(after1.contains("let a = 42;"));
        assert!(after1.contains("fn bar() { let a = 1; }"));

        // replace_all == true replaces every match
        let s2 = exec_edit_file(&f, "let a", "let b", true).unwrap();
        assert_eq!(s2.replacements, 2);
        let after2 = std::fs::read_to_string(&f).unwrap();
        assert_eq!(after2, "fn foo() { let b = 42; }\nfn bar() { let b = 1; }\n");
    }

    #[test]
    fn test_dual_token_telemetry_accounting_math() {
        let mut t = TokenTelemetry::new(32768);
        assert_eq!(t.naive_tok(), 0);
        assert_eq!(t.prefilled_tok(), 0);
        assert_eq!(t.skipped_pct(), 0.0);
        assert_eq!(t.attn_swa_tok(), 0);
        assert_eq!(t.attn_global_tok(), 0);
        assert_eq!(t.sparse_equiv_tok(), 0);

        // Short context (T = 512 <= 1024): SWA == Global == Sparse == 512
        t.sys_tok = 200;
        t.raw_text_tok = 212;
        t.generated_tok = 100;
        assert_eq!(t.naive_tok(), 512);
        assert_eq!(t.prefilled_tok(), 512);
        assert_eq!(t.attn_swa_tok(), 512);
        assert_eq!(t.attn_global_tok(), 512);
        assert!((t.attn_48l_avg() - 512.0).abs() < 1e-6);
        assert_eq!(t.sparse_equiv_tok(), 512);

        // Long context with massive `.ikv` hits:
        // sys 200 + raw 400 + gen 200 = 800 computed, mounted_ikv = 34,400 -> naive = 35,200!
        t.raw_text_tok = 400;
        t.generated_tok = 200;
        t.mounted_ikv_tok = 34_400;
        assert_eq!(t.naive_tok(), 35_200);
        assert_eq!(t.prefilled_tok(), 800);
        assert_eq!(t.skipped_tok(), 34_400);
        assert!((t.skipped_pct() - (34_400.0 / 35_200.0) * 100.0).abs() < 1e-6);
        assert_eq!(t.attn_swa_tok(), 1024);
        assert_eq!(t.attn_global_tok(), 35_200);
        let expected_48l = (40.0 * 1024.0 + 8.0 * 35_200.0) / 48.0;
        assert!((t.attn_48l_avg() - expected_48l).abs() < 1e-6);
        // Kv256k-Sparse: min(35200,1024) + min(34176, 64*128) + ceil(34176/128)
        //              = 1024 + 8192 + 267 = 9483
        assert_eq!(t.sparse_equiv_tok(), 1024 + 8192 + 267);
        assert!((t.fp16_full_kv_kib() - 35_200.0 * 32.0).abs() < 1e-6);
        assert!((t.ikv_equiv_kib() - 35_200.0 * 5.5).abs() < 1e-6);

        let bar = t.format_status_bar();
        assert!(bar.contains("35.2K naive"));
        assert!(bar.contains("800 computed"));
        assert!(bar.contains("97.7% skipped"));
        assert!(bar.contains("SWA 1.0K / Glob 35.2K"));
    }

    #[test]
    fn test_native_inkling_tool_declare_and_parsing() {
        // 1. tool_declare schema must be valid JSON containing all 7 tools
        let schema = parse_json(build_tool_declare_json()).expect("valid tool_declare JSON");
        match schema {
            super::tools::JsonValue::Array(items) => assert_eq!(items.len(), 7),
            other => panic!("expected array of 7 tool specs, got {other:?}"),
        }

        // 2. Native Inkling `{"name":"...","args":{...}}` format
        let c1 = parse_native_tool_call(
            "list_files",
            r#"{"name":"list_files","args":{"path":"."}}"#,
        )
        .unwrap();
        assert_eq!(
            c1,
            ParsedToolCall::ListFiles {
                path: ".".into(),
                max_depth: 6,
            }
        );

        // 3. Flat format `{"name":"list_files","path":"."}` (seen in live Inkling output)
        let c2 = parse_native_tool_call("list_files", r#"{"name":"list_files","path":"."}"#)
            .unwrap();
        assert_eq!(c2, c1);

        // 4. Header-hint-only args `{"path":"a.js","content":"hi"}` + trailing comma tolerance
        let c3 = parse_native_tool_call(
            "write_file",
            r#"{"path":"a.js","content":"hi",}"#,
        )
        .unwrap();
        assert_eq!(
            c3,
            ParsedToolCall::WriteFile {
                path: "a.js".into(),
                content: "hi".into(),
            }
        );
    }

    // ------------------------------------------------------------------
    // Edit history & undo tests (CPU-only)
    // ------------------------------------------------------------------

    fn setup_undo_workspace(label: &str) -> (TestDir, PathBuf, std::sync::Arc<std::sync::Mutex<ShadowStore>>) {
        let root = TestDir::new(label);
        let workdir = root.path().join("ws");
        std::fs::create_dir_all(workdir.join("sub")).unwrap();
        let workdir_canon = std::fs::canonicalize(&workdir).unwrap();
        let shadow_dir = workdir_canon.join(".shadow-ikv");
        let store = ShadowStore::open(workdir_canon.clone(), shadow_dir).unwrap();
        (root, workdir_canon, std::sync::Arc::new(std::sync::Mutex::new(store)))
    }

    #[test]
    fn test_edit_history_lifo_undo_and_empty_stack() {
        use super::tui::{undo_record, EditHistory, EditRecord};

        let (_root, workdir, shadow) = setup_undo_workspace("undo_lifo");
        let f = workdir.join("sub/a.txt");
        std::fs::write(&f, "old\n").unwrap();

        // First record: an edit_file on an existing file.
        let edit_rec = EditRecord {
            canonical_path: f.clone(),
            rel_path: "sub/a.txt".to_string(),
            tool: "edit_file".to_string(),
            previous_contents: Some("old\n".to_string()),
            new_contents: "new\n".to_string(),
        };
        // Second record: a write_file creating a brand-new file.
        let new_f = workdir.join("sub/created.txt");
        std::fs::write(&new_f, "brand new\n").unwrap();
        let write_rec = EditRecord {
            canonical_path: new_f.clone(),
            rel_path: "sub/created.txt".to_string(),
            tool: "write_file".to_string(),
            previous_contents: None,
            new_contents: "brand new\n".to_string(),
        };

        let mut history = EditHistory::default();
        history.push(edit_rec);
        history.push(write_rec);
        assert_eq!(history.len(), 2);

        // LIFO: write_file (new file) is undone first.
        let rec = history.pop().expect("pop one");
        assert_eq!(rec.tool, "write_file");
        let report = undo_record(&rec, &shadow).unwrap();
        assert!(report.contains("removed newly created file"), "{report}");
        assert!(!new_f.exists(), "newly created file must be removed");

        // Then the edit_file undo restores previous contents.
        let rec = history.pop().expect("pop two");
        assert_eq!(rec.tool, "edit_file");
        std::fs::write(&f, "new\n").unwrap(); // simulate the file now containing post-edit content
        let report = undo_record(&rec, &shadow).unwrap();
        assert!(report.contains("restored previous contents"), "{report}");
        assert_eq!(std::fs::read_to_string(&f).unwrap(), "old\n");

        // Empty stack: pop returns None (handled by caller with friendly message).
        assert!(history.pop().is_none());
        assert!(history.is_empty());
    }

    #[test]
    fn test_undo_record_marks_shadow_stale_and_removes_new_entry() {
        use super::tui::{undo_record, EditRecord};
        use super::shadow::ShadowState;

        let (_root, workdir, shadow) = setup_undo_workspace("undo_shadow");
        let f = workdir.join("tracked.txt");
        std::fs::write(&f, "v1\n").unwrap();
        {
            let mut s = shadow.lock().unwrap();
            let _ = s.scan_workspace();
        }
        assert!(shadow.lock().unwrap().entry("tracked.txt").is_some());

        // Undo an edit that modified the file.
        let rec = EditRecord {
            canonical_path: f.clone(),
            rel_path: "tracked.txt".to_string(),
            tool: "edit_file".to_string(),
            previous_contents: Some("v1\n".to_string()),
            new_contents: "v2\n".to_string(),
        };
        std::fs::write(&f, "v2\n").unwrap();
        undo_record(&rec, &shadow).unwrap();
        let st = shadow.lock().unwrap();
        match st.entry("tracked.txt").map(|e| &e.status) {
            Some(ShadowState::Stale) | Some(ShadowState::Queued) | Some(ShadowState::Error(_)) => {}
            other => panic!("expected shadow to be stale/queued after undo, got {other:?}"),
        }
        drop(st);

        // Undo a write_file that created a new file: shadow entry should disappear.
        let new_f = workdir.join("fresh.txt");
        std::fs::write(&new_f, "x\n").unwrap();
        {
            let mut s = shadow.lock().unwrap();
            let _ = s.scan_workspace();
        }
        let rec = EditRecord {
            canonical_path: new_f.clone(),
            rel_path: "fresh.txt".to_string(),
            tool: "write_file".to_string(),
            previous_contents: None,
            new_contents: "x\n".to_string(),
        };
        undo_record(&rec, &shadow).unwrap();
        assert!(!new_f.exists());
        assert!(shadow.lock().unwrap().entry("fresh.txt").is_none());
    }

    #[test]
    fn test_format_diff_modified_and_new_file() {
        use super::tui::format_diff;

        // Modified file: shows - removed and + added lines with line numbers.
        let old = "line one\nline two\nline three\n";
        let new = "line one\nLINE TWO\nline three\n";
        let d = format_diff(Some(old), new);
        assert!(d.contains("-") && d.contains("line two"), "{d}");
        assert!(d.contains("+") && d.contains("LINE TWO"), "{d}");
        assert!(d.contains("line one"), "context should be shown: {d}");

        // Newly created file: all lines are additions.
        let d = format_diff(None, "alpha\nbeta\n");
        assert!(d.contains("+"), "{d}");
        assert!(d.contains("alpha"), "{d}");
        assert!(d.contains("beta"), "{d}");
        assert!(!d.contains("- "), "new file must not contain removals: {d}");
    }
}
