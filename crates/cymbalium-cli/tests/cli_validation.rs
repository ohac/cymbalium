//! CLI end-to-end validation and unsupported-feature rejection tests.

use std::path::PathBuf;
use std::process::Command;

fn cli_bin() -> PathBuf {
    PathBuf::from(env!("CARGO_BIN_EXE_cymbalium"))
}

fn workspace_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .unwrap()
        .parent()
        .unwrap()
        .to_path_buf()
}

#[test]
fn cli_info_and_validate_succeed_on_preset() {
    let root = workspace_root();
    let preset = root.join("presets/cy4_natural_ride.json");

    let out = Command::new(cli_bin())
        .args(["info", preset.to_str().unwrap(), "--stochastic", "medium"])
        .output()
        .expect("run cymbalium info");
    assert!(
        out.status.success(),
        "stderr: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    let stdout = String::from_utf8_lossy(&out.stdout);
    assert!(stdout.contains("Preset ID"));
    assert!(stdout.contains("Hertz Stick"));
    assert!(stdout.contains("Deferred (CY6c)"));

    let out_v = Command::new(cli_bin())
        .args(["validate", preset.to_str().unwrap()])
        .output()
        .expect("run cymbalium validate");
    assert!(out_v.status.success());
    assert!(String::from_utf8_lossy(&out_v.stdout).contains("sha256_verified=true"));
}

#[test]
fn cli_explicitly_rejects_unimplemented_cy6c_features() {
    let root = workspace_root();
    let preset = root.join("presets/cy4_natural_ride.json");
    let p_str = preset.to_str().unwrap();

    for bad_args in [
        vec![
            "render-hit",
            "--mode",
            p_str,
            "--out",
            "/tmp/unused.wav",
            "--quality",
            "full",
        ],
        vec![
            "render-hit",
            "--mode",
            p_str,
            "--out",
            "/tmp/unused.wav",
            "--strike-model",
            "brush",
        ],
        vec![
            "render-hit",
            "--mode",
            p_str,
            "--out",
            "/tmp/unused.wav",
            "--strike-model",
            "mallet",
        ],
        vec![
            "render-hit",
            "--mode",
            p_str,
            "--out",
            "/tmp/unused.wav",
            "--sizzle",
        ],
        vec![
            "render-hit",
            "--mode",
            p_str,
            "--out",
            "/tmp/unused.wav",
            "--hihat",
        ],
    ] {
        let out = Command::new(cli_bin())
            .args(&bad_args)
            .output()
            .expect("run cymbalium");
        assert!(
            !out.status.success(),
            "expected failure for args {:?}",
            bad_args
        );
        let stderr = String::from_utf8_lossy(&out.stderr);
        assert!(
            stderr.contains("Unsupported feature") || stderr.contains("CY6c"),
            "unexpected stderr for {:?}: {}",
            bad_args,
            stderr
        );
    }
}
