//! CLI end-to-end validation for CY6a/CY6b/CY6c presets, Hi-Hat, Full SAV, and invalid option rejection.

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
fn cli_info_and_validate_succeed_on_single_shell_and_hihat_presets() {
    let root = workspace_root();
    let ride = root.join("presets/cy4_natural_ride.json");
    let crash16 = root.join("presets/cy5_crash_16_thin.json");
    let hihat = root.join("presets/cy5_hihat_14_pair.json");

    for p in [&ride, &crash16, &hihat] {
        let out_i = Command::new(cli_bin())
            .args(["info", p.to_str().unwrap()])
            .output()
            .expect("run cymbalium info");
        assert!(
            out_i.status.success(),
            "info failed for {}: {}",
            p.display(),
            String::from_utf8_lossy(&out_i.stderr)
        );

        let out_v = Command::new(cli_bin())
            .args(["validate", p.to_str().unwrap()])
            .output()
            .expect("run cymbalium validate");
        assert!(
            out_v.status.success(),
            "validate failed for {}: {}",
            p.display(),
            String::from_utf8_lossy(&out_v.stderr)
        );
        assert!(
            String::from_utf8_lossy(&out_v.stdout).contains("sha256_ok=true")
                || String::from_utf8_lossy(&out_v.stdout).contains("sha256_verified=true")
        );
    }
}

#[test]
fn cli_rejects_invalid_combinations_and_future_deferred_features() {
    let root = workspace_root();
    let plate32 = root.join("presets/cy1_plate_32.json");
    let hihat = root.join("presets/cy5_hihat_14_pair.json");

    // Plate 32 has no CMYN nonlinear_manifest -> --quality full must fail explicitly!
    let out_no_nl = Command::new(cli_bin())
        .args([
            "render-hit",
            "--mode",
            plate32.to_str().unwrap(),
            "--out",
            "/tmp/unused_cy6c.wav",
            "--quality",
            "full",
        ])
        .output()
        .expect("run cymbalium");
    assert!(!out_no_nl.status.success());
    assert!(String::from_utf8_lossy(&out_no_nl.stderr).contains("nonlinear_manifest"));

    // Hi-Hat does not support --quality full -> must fail explicitly!
    let out_hh_full = Command::new(cli_bin())
        .args([
            "render-hit",
            "--mode",
            hihat.to_str().unwrap(),
            "--out",
            "/tmp/unused_cy6c.wav",
            "--quality",
            "full",
        ])
        .output()
        .expect("run cymbalium");
    assert!(!out_hh_full.status.success());

    // Deferred CY7 flags must fail explicitly
    for bad in ["--clap", "--vst3", "--gui", "--functone-abi"] {
        let out = Command::new(cli_bin())
            .args([
                "render-hit",
                "--mode",
                plate32.to_str().unwrap(),
                "--out",
                "/tmp/unused_cy6c.wav",
                bad,
            ])
            .output()
            .expect("run cymbalium");
        assert!(!out.status.success(), "expected failure for {bad}");
    }

    // Invalid backend must fail explicitly
    let out_bad_backend = Command::new(cli_bin())
        .args([
            "render-hit",
            "--mode",
            plate32.to_str().unwrap(),
            "--out",
            "/tmp/unused_cy6d.wav",
            "--backend",
            "gpu-cuda",
        ])
        .output()
        .expect("run cymbalium");
    assert!(!out_bad_backend.status.success());
    assert!(String::from_utf8_lossy(&out_bad_backend.stderr).contains("backend"));
}

#[test]
fn cli_list_presets_and_id_lookup_with_backends() {
    let root = workspace_root();
    let presets_dir = root.join("presets");

    let out_list = Command::new(cli_bin())
        .args([
            "list-presets",
            "--presets-dir",
            presets_dir.to_str().unwrap(),
        ])
        .output()
        .expect("run list-presets");
    assert!(
        out_list.status.success(),
        "list-presets failed: {}",
        String::from_utf8_lossy(&out_list.stderr)
    );
    let stdout = String::from_utf8_lossy(&out_list.stdout);
    assert!(stdout.contains("cy4_natural_ride"));
    assert!(stdout.contains("cy5_hihat_14_pair"));

    // Resolve by preset ID from /tmp without absolute repo paths in the preset arg
    let out_info = Command::new(cli_bin())
        .current_dir("/tmp")
        .args([
            "info",
            "cy1_plate_32",
            "--presets-dir",
            presets_dir.to_str().unwrap(),
            "--backend",
            "f32",
        ])
        .output()
        .expect("run info by id");
    assert!(
        out_info.status.success(),
        "info by id failed: {}",
        String::from_utf8_lossy(&out_info.stderr)
    );
    assert!(String::from_utf8_lossy(&out_info.stdout).contains("backend=f32"));
}
