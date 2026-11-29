//! OS-level macOS Seatbelt (`/usr/bin/sandbox-exec`) command sandboxing for the `inkling-ikv`
//! coding-agent harness.
//!
//! Enforces kernel-level containment for `run_command`:
//! - Network isolation (`(deny network*)`) by default so child commands cannot exfiltrate code or
//!   reach external hosts.
//! - Filesystem write jail (`(deny file-write*)`) permitting writes ONLY inside canonical
//!   `workdir`, standard macOS temp dirs (`/tmp`, `/private/tmp`, `/var/folders`,
//!   `/private/var/folders`, `$TMPDIR`), and standard device sinks (`/dev/null`, `/dev/zero`,
//!   `/dev/tty`, `/dev/dtracehelper`, `/dev/fd/*`).
//! - Protected write-deny overrides AFTER the write allow block so even commands inside `workdir`
//!   cannot mutate `.git/`, `.shadow-ikv/`, or the configured shadow directory.
//! - Secret credential read-deny rules blocking access to common credential stores under `$HOME`
//!   (`~/.ssh`, `~/.aws`, `~/.gnupg`, `~/.kube`, `~/.docker`, `~/Library/Keychains`,
//!   `~/Library/Cookies`, `~/.netrc`, `~/.npmrc`, `~/.pypirc`, `~/.git-credentials`).

use std::collections::HashSet;
use std::path::{Path, PathBuf};
use std::process::Command;

pub const SANDBOX_EXEC_PATH: &str = "/usr/bin/sandbox-exec";

const SECRET_HOME_DIRS: &[&str] = &[
    ".ssh",
    ".aws",
    ".gnupg",
    ".kube",
    ".docker",
    "Library/Keychains",
    "Library/Cookies",
];

const SECRET_HOME_FILES: &[&str] = &[".netrc", ".npmrc", ".pypirc", ".git-credentials"];

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SandboxConfig {
    pub workdir_canon: PathBuf,
    pub shadow_canon: PathBuf,
    pub allow_network: bool,
}

/// True when running on macOS and `/usr/bin/sandbox-exec` is present on disk.
pub fn sandbox_exec_available() -> bool {
    cfg!(target_os = "macos") && Path::new(SANDBOX_EXEC_PATH).is_file()
}

/// Escape a string for safe inclusion inside a Seatbelt SBPL double-quoted string literal.
pub fn escape_sbpl_string(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 8);
    for ch in s.chars() {
        match ch {
            '\\' => out.push_str("\\\\"),
            '"' => out.push_str("\\\""),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            _ => out.push(ch),
        }
    }
    out
}

fn normalize_sbpl_path(p: &Path) -> String {
    let raw = p.to_string_lossy();
    let trimmed = if raw.len() > 1 {
        raw.trim_end_matches('/')
    } else {
        raw.as_ref()
    };
    escape_sbpl_string(trimmed)
}

fn canonicalize_if_exists(p: &Path) -> PathBuf {
    std::fs::canonicalize(p).unwrap_or_else(|_| p.to_path_buf())
}

fn is_safe_custom_tmpdir(p: &Path, home_canon: Option<&Path>) -> bool {
    let s = p.to_string_lossy();
    if s.is_empty() || s == "/" {
        return false;
    }
    if let Some(h) = home_canon {
        if p == h {
            return false;
        }
    }
    true
}

/// Build a macOS Seatbelt `(version 1)` SBPL profile for `cfg` using the process environment's
/// `$HOME` and `$TMPDIR`.
pub fn build_seatbelt_profile(cfg: &SandboxConfig) -> String {
    let home_env = std::env::var_os("HOME")
        .filter(|v| !v.is_empty())
        .map(PathBuf::from);
    let tmp_env = std::env::var_os("TMPDIR")
        .filter(|v| !v.is_empty())
        .map(PathBuf::from);
    build_seatbelt_profile_with_env(cfg, home_env.as_deref(), tmp_env.as_deref())
}

/// Deterministic profile builder accepting explicit optional `home` and `tmpdir` paths (used both
/// by `build_seatbelt_profile` and unit tests).
pub fn build_seatbelt_profile_with_env(
    cfg: &SandboxConfig,
    home: Option<&Path>,
    tmpdir: Option<&Path>,
) -> String {
    let mut lines: Vec<String> = Vec::with_capacity(48);
    lines.push("(version 1)".to_string());
    lines.push("(allow default)".to_string());

    // 1. Network isolation (deny all IP & unix network sockets unless explicitly allowed).
    if !cfg.allow_network {
        lines.push("(deny network*)".to_string());
    }

    // Resolve home canonical path once (used both for safe TMPDIR check and secret read denies).
    let home_canon = home.map(canonicalize_if_exists);

    // 2. Filesystem write jail: deny all writes first, then allow strictly workdir + temp + sinks.
    lines.push("(deny file-write*)".to_string());

    let mut write_subpaths: Vec<String> = Vec::new();
    let mut seen_write: HashSet<String> = HashSet::new();
    let mut push_write_subpath = |p: &Path| {
        let norm = normalize_sbpl_path(p);
        if !norm.is_empty() && seen_write.insert(norm.clone()) {
            write_subpaths.push(norm);
        }
    };

    push_write_subpath(&cfg.workdir_canon);
    push_write_subpath(Path::new("/tmp"));
    push_write_subpath(Path::new("/private/tmp"));
    push_write_subpath(Path::new("/var/folders"));
    push_write_subpath(Path::new("/private/var/folders"));

    if let Some(t) = tmpdir {
        let t_canon = canonicalize_if_exists(t);
        if is_safe_custom_tmpdir(&t_canon, home_canon.as_deref()) {
            push_write_subpath(&t_canon);
        }
        if t != t_canon && is_safe_custom_tmpdir(t, home_canon.as_deref()) {
            push_write_subpath(t);
        }
    }

    lines.push("(allow file-write*".to_string());
    for sp in &write_subpaths {
        lines.push(format!("  (subpath \"{sp}\")"));
    }
    lines.push("  (literal \"/dev/null\")".to_string());
    lines.push("  (literal \"/dev/zero\")".to_string());
    lines.push("  (literal \"/dev/tty\")".to_string());
    lines.push("  (literal \"/dev/dtracehelper\")".to_string());
    lines.push("  (regex #\"^/dev/fd/\")".to_string());
    lines.push(")".to_string());

    // 3. Protected write-deny rules AFTER the allow block (last matching rule wins in Seatbelt!).
    let mut protected_subpaths: Vec<String> = Vec::new();
    let mut seen_prot: HashSet<String> = HashSet::new();
    let mut push_prot = |p: &Path| {
        let norm = normalize_sbpl_path(p);
        if !norm.is_empty() && seen_prot.insert(norm.clone()) {
            protected_subpaths.push(norm);
        }
    };

    push_prot(&cfg.workdir_canon.join(".git"));
    push_prot(&cfg.shadow_canon);
    push_prot(&cfg.workdir_canon.join(".shadow-ikv"));

    lines.push("(deny file-write*".to_string());
    for sp in &protected_subpaths {
        lines.push(format!("  (subpath \"{sp}\")"));
    }
    lines.push(")".to_string());

    // 4. Secret credential read-deny rules under $HOME.
    if let Some(ref h_canon) = home_canon {
        let mut deny_read_rules: Vec<String> = Vec::new();
        let mut seen_read: HashSet<String> = HashSet::new();
        let mut push_read_rule = |kind: &str, p: &Path| {
            let norm = normalize_sbpl_path(p);
            if norm.is_empty() {
                return;
            }
            let rule = format!("  ({kind} \"{norm}\")");
            if seen_read.insert(rule.clone()) {
                deny_read_rules.push(rule);
            }
        };

        let mut home_bases: Vec<&Path> = vec![h_canon.as_path()];
        if let Some(raw_h) = home {
            if raw_h != h_canon.as_path() {
                home_bases.push(raw_h);
            }
        }

        for base in &home_bases {
            for rel in SECRET_HOME_DIRS {
                let p = base.join(rel);
                push_read_rule("subpath", &p);
                if let Ok(resolved) = std::fs::canonicalize(&p) {
                    if resolved != p {
                        push_read_rule("subpath", &resolved);
                    }
                }
            }
            for rel in SECRET_HOME_FILES {
                let p = base.join(rel);
                push_read_rule("literal", &p);
                if let Ok(resolved) = std::fs::canonicalize(&p) {
                    if resolved != p {
                        push_read_rule("literal", &resolved);
                    }
                }
            }
        }

        if !deny_read_rules.is_empty() {
            lines.push("(deny file-read*".to_string());
            lines.extend(deny_read_rules);
            lines.push(")".to_string());
        }
    }

    lines.join("\n")
}

/// Wrap `command` in `/usr/bin/sandbox-exec -p <profile> /bin/sh -c <command>` with
/// `current_dir(&cfg.workdir_canon)` and a guaranteed writable `TMPDIR`.
pub fn wrap_shell_command(command: &str, cfg: &SandboxConfig) -> Command {
    let profile = build_seatbelt_profile(cfg);
    let mut cmd = Command::new(SANDBOX_EXEC_PATH);
    cmd.arg("-p")
        .arg(profile)
        .arg("/bin/sh")
        .arg("-c")
        .arg(command)
        .current_dir(&cfg.workdir_canon);

    let home_canon = std::env::var_os("HOME")
        .filter(|v| !v.is_empty())
        .map(PathBuf::from)
        .map(|p| canonicalize_if_exists(&p));

    let tmp_usable = std::env::var_os("TMPDIR")
        .filter(|v| !v.is_empty())
        .map(PathBuf::from)
        .map(|p| canonicalize_if_exists(&p))
        .map(|p| p.is_dir() && is_safe_custom_tmpdir(&p, home_canon.as_deref()))
        .unwrap_or(false);

    if !tmp_usable {
        cmd.env("TMPDIR", "/tmp");
    }

    cmd
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cartridge_cli::harness::tools::exec_run_command_with_sandbox;
    use std::process::Stdio;
    use std::sync::atomic::{AtomicU64, Ordering};

    static SBX_TEST_SEQ: AtomicU64 = AtomicU64::new(0);

    struct TempSandboxDir {
        path: PathBuf,
    }

    impl TempSandboxDir {
        fn new(label: &str) -> Self {
            let seq = SBX_TEST_SEQ.fetch_add(1, Ordering::Relaxed);
            let p = PathBuf::from("/tmp").join(format!(
                "inkling_sandbox_test_{label}_{}_{seq}",
                std::process::id()
            ));
            let _ = std::fs::remove_dir_all(&p);
            std::fs::create_dir_all(&p).expect("create sandbox test dir");
            let canon = std::fs::canonicalize(&p).expect("canonicalize sandbox test dir");
            Self { path: canon }
        }
    }

    impl Drop for TempSandboxDir {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.path);
        }
    }

    fn can_apply_seatbelt_in_current_env() -> bool {
        if !sandbox_exec_available() {
            return false;
        }
        Command::new(SANDBOX_EXEC_PATH)
            .arg("-p")
            .arg("(version 1)(allow default)")
            .arg("/usr/bin/true")
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .status()
            .map(|s| s.success())
            .unwrap_or(false)
    }

    #[test]
    fn test_sbpl_escaping_and_profile_structure() {
        assert_eq!(
            escape_sbpl_string(r#"/tmp/a "quoted" \path"#),
            r#"/tmp/a \"quoted\" \\path"#
        );

        let cfg = SandboxConfig {
            workdir_canon: PathBuf::from(r#"/tmp/my "work" dir\repo/"#),
            shadow_canon: PathBuf::from("/tmp/custom-shadow/"),
            allow_network: false,
        };
        let profile = build_seatbelt_profile_with_env(
            &cfg,
            Some(Path::new("/Users/tester")),
            Some(Path::new("/private/var/folders/ab/cd/T/")),
        );

        assert!(profile.starts_with("(version 1)\n(allow default)\n"));
        assert!(profile.contains("(deny network*)"));
        assert!(profile.contains("(deny file-write*)"));

        // Workdir escaped cleanly without trailing slash
        let allow_pos = profile.find("(allow file-write*").expect("allow write block");
        let workdir_rule = r#"(subpath "/tmp/my \"work\" dir\\repo")"#;
        assert!(
            profile[allow_pos..].contains(workdir_rule),
            "expected escaped workdir subpath in profile:\n{profile}"
        );
        assert!(profile.contains("(subpath \"/private/tmp\")"));
        assert!(profile.contains("(subpath \"/private/var/folders/ab/cd/T\")"));
        assert!(profile.contains("(literal \"/dev/null\")"));
        assert!(profile.contains("(regex #\"^/dev/fd/\")"));

        // Protected write-deny rules MUST come AFTER the allow block!
        let git_rule = r#"(subpath "/tmp/my \"work\" dir\\repo/.git")"#;
        let shadow_rule = r#"(subpath "/tmp/custom-shadow")"#;
        let default_shadow_rule = r#"(subpath "/tmp/my \"work\" dir\\repo/.shadow-ikv")"#;
        let git_pos = profile.find(git_rule).expect("git deny rule");
        let shadow_pos = profile.find(shadow_rule).expect("shadow deny rule");
        let def_shadow_pos = profile
            .find(default_shadow_rule)
            .expect("default .shadow-ikv deny rule");
        assert!(git_pos > allow_pos, ".git deny must follow allow block");
        assert!(shadow_pos > allow_pos, "shadow deny must follow allow block");
        assert!(
            def_shadow_pos > allow_pos,
            ".shadow-ikv deny must follow allow block"
        );

        // Secret read-deny rules present
        assert!(profile.contains("(deny file-read*"));
        for expected in [
            "(subpath \"/Users/tester/.ssh\")",
            "(subpath \"/Users/tester/.aws\")",
            "(subpath \"/Users/tester/.gnupg\")",
            "(subpath \"/Users/tester/.kube\")",
            "(subpath \"/Users/tester/.docker\")",
            "(subpath \"/Users/tester/Library/Keychains\")",
            "(subpath \"/Users/tester/Library/Cookies\")",
            "(literal \"/Users/tester/.netrc\")",
            "(literal \"/Users/tester/.npmrc\")",
            "(literal \"/Users/tester/.pypirc\")",
            "(literal \"/Users/tester/.git-credentials\")",
        ] {
            assert!(
                profile.contains(expected),
                "missing secret read-deny rule {expected} in:\n{profile}"
            );
        }

        // Network-allowed variant omits `(deny network*)`
        let cfg_net = SandboxConfig {
            allow_network: true,
            ..cfg
        };
        let profile_net = build_seatbelt_profile_with_env(&cfg_net, None, None);
        assert!(!profile_net.contains("(deny network*)"));
    }

    #[test]
    fn test_seatbelt_kernel_enforcement() {
        if !can_apply_seatbelt_in_current_env() {
            eprintln!(
                "[sandbox-test] skipping live kernel Seatbelt assertions (nested sandbox or non-macOS host)"
            );
            return;
        }

        let dir = TempSandboxDir::new("kernel");
        let workdir = dir.path.join("ws");
        let shadow_dir = workdir.join(".shadow-ikv");
        std::fs::create_dir_all(workdir.join("src")).unwrap();
        std::fs::create_dir_all(&shadow_dir).unwrap();

        // Initialize a real git repo before entering the sandbox so `git status` can be verified
        // while `.git/` remains write-protected inside the sandbox.
        let git_init = Command::new("git")
            .arg("init")
            .arg("-q")
            .current_dir(&workdir)
            .status()
            .expect("run git init");
        assert!(git_init.success(), "git init failed in temp workdir");
        let git_dir = workdir.join(".git");
        let git_cfg_before = std::fs::read_to_string(git_dir.join("config")).unwrap();

        std::fs::write(shadow_dir.join("manifest.tsv"), "# header\n").unwrap();
        std::fs::write(workdir.join("hello.txt"), "alpha beta gamma\n").unwrap();

        // Create a tiny zero-dependency Cargo package to verify `cargo test --offline` works
        // inside Seatbelt with `(deny network*)`.
        std::fs::write(
            workdir.join("Cargo.toml"),
            "[package]\nname = \"sbx_mini\"\nversion = \"0.1.0\"\nedition = \"2021\"\n",
        )
        .unwrap();
        std::fs::write(
            workdir.join("src/lib.rs"),
            "pub fn add(a: i32, b: i32) -> i32 { a + b }\n#[test] fn it_works() { assert_eq!(add(2, 3), 5); }\n",
        )
        .unwrap();

        let cfg = SandboxConfig {
            workdir_canon: workdir.clone(),
            shadow_canon: shadow_dir.clone(),
            allow_network: false,
        };

        // 1. In-workdir write SUCCEEDS
        let r_in = exec_run_command_with_sandbox(&workdir, "echo ok > inside.txt", 15, Some(&cfg))
            .expect("spawn in-workdir write");
        assert_eq!(
            r_in.exit_code,
            Some(0),
            "in-workdir write must succeed: {}",
            r_in.combined_output
        );
        assert_eq!(
            std::fs::read_to_string(workdir.join("inside.txt")).unwrap().trim(),
            "ok"
        );

        // 2. Outside-workdir write to $HOME MUST BE DENIED by kernel
        let home = std::env::var("HOME").expect("HOME env var");
        let escape_target = PathBuf::from(&home).join(format!(
            ".inkling_sandbox_test_should_fail_{}",
            std::process::id()
        ));
        let _ = std::fs::remove_file(&escape_target);
        let escape_cmd = format!("echo bad > '{}'", escape_target.display());
        let r_esc = exec_run_command_with_sandbox(&workdir, &escape_cmd, 15, Some(&cfg))
            .expect("spawn outside-workdir write");
        let created_outside = escape_target.exists();
        if created_outside {
            let _ = std::fs::remove_file(&escape_target);
        }
        assert!(
            !created_outside,
            "sandbox MUST block writing outside workdir to {}",
            escape_target.display()
        );
        assert_ne!(
            r_esc.exit_code,
            Some(0),
            "outside-workdir write must exit non-zero, output: {}",
            r_esc.combined_output
        );

        // 3. Protected `.git/` write & delete MUST BE DENIED by kernel
        for git_cmd in ["echo pwn >> .git/config", "rm -rf .git"] {
            let r_git = exec_run_command_with_sandbox(&workdir, git_cmd, 15, Some(&cfg))
                .expect("spawn .git mutation");
            assert_ne!(
                r_git.exit_code,
                Some(0),
                ".git mutation `{git_cmd}` must be denied: {}",
                r_git.combined_output
            );
            assert_eq!(
                std::fs::read_to_string(git_dir.join("config")).unwrap(),
                git_cfg_before
            );
        }

        // 4. Protected `.shadow-ikv/` write MUST BE DENIED by kernel
        let r_shadow = exec_run_command_with_sandbox(
            &workdir,
            "echo pwn >> .shadow-ikv/manifest.tsv",
            15,
            Some(&cfg),
        )
        .expect("spawn .shadow-ikv write");
        assert_ne!(
            r_shadow.exit_code,
            Some(0),
            ".shadow-ikv write must be denied: {}",
            r_shadow.combined_output
        );
        assert_eq!(
            std::fs::read_to_string(shadow_dir.join("manifest.tsv")).unwrap(),
            "# header\n"
        );

        // 5. Outbound network (direct IP connect & DNS resolution) MUST BE DENIED by kernel
        let net_cmd = r#"python3 -c "import socket; s=socket.socket(); s.settimeout(2); s.connect(('1.1.1.1', 80))""#;
        let r_net = exec_run_command_with_sandbox(&workdir, net_cmd, 15, Some(&cfg))
            .expect("spawn network probe");
        assert_ne!(
            r_net.exit_code,
            Some(0),
            "outbound network connect must be denied, output: {}",
            r_net.combined_output
        );

        let dns_cmd = r#"python3 -c "import socket; socket.getaddrinfo('example.com', 80)""#;
        let r_dns = exec_run_command_with_sandbox(&workdir, dns_cmd, 15, Some(&cfg))
            .expect("spawn dns probe");
        assert_ne!(
            r_dns.exit_code,
            Some(0),
            "DNS getaddrinfo must be denied, output: {}",
            r_dns.combined_output
        );

        // 6. Secret credential read (`~/Library/Keychains` & `~/.ssh`) MUST BE DENIED by kernel
        let keychains_dir = PathBuf::from(&home).join("Library/Keychains");
        assert!(
            keychains_dir.exists(),
            "expected ~/Library/Keychains to exist on macOS for live secret-read verification"
        );
        let r_kc =
            exec_run_command_with_sandbox(&workdir, "ls ~/Library/Keychains", 15, Some(&cfg))
                .expect("spawn ~/Library/Keychains read probe");
        assert_ne!(
            r_kc.exit_code,
            Some(0),
            "reading ~/Library/Keychains must be denied, output: {}",
            r_kc.combined_output
        );
        let ssh_dir = PathBuf::from(&home).join(".ssh");
        if ssh_dir.exists() {
            let r_ssh = exec_run_command_with_sandbox(&workdir, "ls ~/.ssh", 15, Some(&cfg))
                .expect("spawn ~/.ssh read probe");
            assert_ne!(
                r_ssh.exit_code,
                Some(0),
                "reading ~/.ssh must be denied, output: {}",
                r_ssh.combined_output
            );
        }

        // 7. Standard local dev tools (`grep`, `sed`, `python3`, `git status`, `cargo --version`,
        //    `cargo test --offline`) MUST SUCCEED inside the sandbox!
        for dev_cmd in [
            "grep -q alpha hello.txt",
            "sed 's/beta/BETA/' hello.txt",
            "python3 -c \"print(2 + 2)\"",
            "git status --short",
            "cargo --version",
            "cargo test --offline",
        ] {
            let r = exec_run_command_with_sandbox(&workdir, dev_cmd, 60, Some(&cfg))
                .expect("spawn dev command");
            assert_eq!(
                r.exit_code,
                Some(0),
                "dev command `{dev_cmd}` must succeed inside sandbox, output: {}",
                r.combined_output
            );
        }

        // 8. Verify ShadowStore rescan immediately detects files mutated by a sandboxed shell cmd
        let mut store =
            crate::cartridge_cli::harness::shadow::ShadowStore::open(workdir.clone(), shadow_dir.clone()).unwrap();
        let _ = store.scan_workspace().unwrap();
        let entry = store.entry("hello.txt").unwrap().clone();
        let ikv_name = format!("{:016x}.ikv", entry.fnv1a_hash);
        std::fs::write(shadow_dir.join(&ikv_name), b"IKV_TEST").unwrap();
        store
            .mark_fresh(
                "hello.txt",
                entry.fnv1a_hash,
                entry.size,
                entry.mtime_secs,
                ikv_name,
                16,
                8,
            )
            .unwrap();
        let r_mod = exec_run_command_with_sandbox(
            &workdir,
            "python3 -c \"open('hello.txt','w').write('alpha BETA gamma\\n')\"",
            15,
            Some(&cfg),
        )
        .expect("spawn sandboxed file edit");
        assert_eq!(r_mod.exit_code, Some(0), "sandboxed python edit failed");
        let st = store.scan_workspace().unwrap();
        assert_eq!(st.stale, 1, "modified hello.txt must be marked stale on rescan");
        assert_eq!(
            store.entry("hello.txt").unwrap().status,
            crate::cartridge_cli::harness::shadow::ShadowState::Stale
        );

        eprintln!("[sandbox-test] ALL live kernel Seatbelt enforcement assertions PASSED!");
    }
}
