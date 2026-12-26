# CY6a 完了結果報告 — Cymbalium Rust DSP Foundation

- **バージョン**: `cymbalium 0.1.0-cy6a`
- **ツールチェイン**: `rustc 1.99.1` / `cargo 1.99.0` / NixOS `flake.nix` (`CARGO_BUILD_JOBS=2`, `nice -n 15`)
- **外部クレート依存**: **0（`std` のみ）** / **`unsafe` コード: 0（`unsafe_code = "forbid"`）**
- **Functone 非依存**: `cymbalium-core` は Functone 固有の型・ABI・Q4.28 表現へ一切依存しない。

---

## 1. 実装構成

- **Workspace**:
  - [Cargo.toml](../Cargo.toml)（workspace lints: `unsafe_code = "forbid"`, `clippy::all = "warn"`）
  - [flake.nix](../flake.nix) & [tools/run_dev.sh](../tools/run_dev.sh)（NixOS 開発シェル・`CARGO_BUILD_JOBS=2`・単一スレッド環境変数）
- **`crates/cymbalium-core`**:
  - `mode_bank`: バージョン管理モード形式 `cymbalium-modebank-v1`（JSON Manifest + Little-Endian `f64` `CMYM` v1 バイナリ、サイズ上限・非有限値・単調半径グリッド・不足減衰・SHA-256 厳密検証、仮想ハンマリング混合ブロック `C_blk^T` 空間評価）
  - `resonator`: 状態保持型 `f64` スカラー線形二次 ZOH モーダル共振器（任意サンプルレート対応・`0.495 * fs` Nyquist 折り返し防止ミュート・ブロック長非依存・`reset`・機械エネルギー計測）
  - `strike`: 一方向 Hertz 近似打撃パルス・ゾーン適応・JSON イベント列パーサ
  - `wav`: 原子的 24-bit PCM Mono WAV 出力・ピーク正規化・Peak/RMS/クリップ診断
  - `json` & `sha256`: 外部クレート非依存の厳密 RFC 8259 JSON パーサおよび FIPS 180-4 SHA-256
- **`crates/cymbalium-cli`**:
  - `cymbalium info <mode_or_preset.json>`
  - `cymbalium validate <mode_or_preset.json>`
  - `cymbalium render-hit --mode <path> --out <wav> [...]`
  - `cymbalium render-events --mode <path> --events <json> --out <wav> [...]`
- **変換・検証ツール**:
  - [tools/export_modes.py](../tools/export_modes.py): `cymbal-lab` から 6 楽器を `assets/modes/` と `presets/` へエクスポート
  - [tools/compare_python_rust.py](../tools/compare_python_rust.py): 同一データ・同一アルゴリズム・同一イベントでの Python (`f64`) vs Rust (`f64`) 数値一致検証

---

## 2. Python (`f64`) vs Rust (`f64` スカラー) 数値比較結果（48 kHz / PCM24 / Mono）

全 6 楽器（CY1 32/128 Modes、CY3 Classic Ride、CY4 Natural Ride、CY5 Bright Ride、CY5 18" Medium Crash）で比較：

| Case | 楽器 / パターン | Modes | Mixing Blocks | Dur [s] | SNR [dB] | Max Sample Err (PCM24) | Peak 差 [dB] | Centroid 差 [Hz] | Rust DSP [s] | Rust RTF |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `C01` | CY1 Plate 32 Modes (Multi-Zone) | 32 | 0 | 5.50 | **266.1** | **`0.00e+00`** | `0.00000` | `0.000` | 0.0107 | `0.0019x` |
| `C02` | CY1 Plate 128 Modes (Multi-Zone) | 128 | 0 | 5.50 | **160.4** | **`1.19e-07`** (1 LSB) | `0.00000` | `0.000` | 0.0381 | `0.0069x` |
| `C03` | CY3 Classic Ride (Jazz Swing) | 512 | 6 | 7.03 | **271.6** | **`0.00e+00`** | `0.00000` | `0.000` | 0.1907 | `0.0271x` |
| `C04` | CY4 Natural Ride (Jazz Swing) | 512 | 6 | 7.03 | **273.0** | **`0.00e+00`** | `0.00000` | `0.000` | 0.1907 | `0.0271x` |
| `C05` | CY5 Bright Ride (Jazz Swing) | 512 | 6 | 7.03 | **275.2** | **`0.00e+00`** | `0.00000` | `0.000` | 0.1963 | `0.0279x` |
| `C06` | CY5 18" Medium Crash (Soft+Hard) | 512 | 6 | 5.50 | **273.7** | **`0.00e+00`** | `0.00000` | `0.000` | 0.1564 | `0.0284x` |

- **6 楽器中 5 楽器で 24-bit PCM WAV が全サンプル `0.00e+00`（ビット完全一致）**、残り 1 楽器（`C02`）も 24-bit 量子化 1 LSB（`1.19e-07`, `SNR = 160.4 dB`）。支配周波数差・Centroid 差・$T_{60}$ 差はすべて実質 `0.0`。
- **ブロック長非依存性（`37` vs `512` vs `4096`）**: **ビット完全一致（同一 SHA-256）**。
- **再レンダリング再現性**: **ビット完全一致（同一 SHA-256）**。
- **15 秒長時間数値安定性**: `cy4_natural_ride` 強打 15.0 秒を `0.405 s`（`RTF = 0.0270x`）で完走、NaN/Inf 0 件、自然な減衰（`early RMS = 5.89e-2 -> late RMS = 9.87e-8`, `-115.5 dB`）。
- **スタンドアロン Rust CLI Peak RSS（512 モード Jazz Swing）**: **`13.14 MB`**（Python 実行時 `~250–725 MB` 比で大幅省メモリ）。
  - 注記: CY6a の `f64` スカラー実装は参照正確性を優先し、BLAS ルックアップ表を持たず L1 キャッシュ常駐の SoA 状態で `RTF = 0.027x`（実時間 37 倍速）を達成。CY6d の `f32` / SIMD 化でさらに 4〜8 倍高速化を見込む。

---

## 3. 品質ゲート検証結果

- `cargo fmt --all -- --check`: **PASS**
- `cargo clippy --workspace --all-targets -- -D warnings`: **PASS（警告 0 件）**
- `cargo test --workspace`: **PASS（9/9: 単体テスト 7 件 + 実モード統合テスト 2 件）**
- `cargo build --release`: **PASS（4.33 s、`CARGO_BUILD_JOBS=2`、`nice -n 15`）**
- ライセンス・来歴確認: [licensing-and-provenance.md](licensing-and-provenance.md) に整理済み（MIT_CLEAN 3 楽器と公開前確認対象 3 楽器を明確に分離）。

---

## 4. CY6b への引き継ぎ事項

1. **双方向 Hertz スティック接触**（`f64` サブステップ積分、片側圧縮のみ $F_c \ge 0$、振動中再打撃の状態反映）。
2. **確率的 DSP 層 A〜E および Independent OU Modal Drift**（SplitMix64 + Xoshiro256++、固定制御量子 48 sample、直交 Givens 拡散、高域モード RMS 連動シマー）。
3. **Ride / Crash 主要 Preset の整備**（`Light / Minimal-Hertz / Standard` 品質 Tier 分離、`cy3_classic` / `cy4_natural` / `cy5_bright` / `cy5_crash_16_thin` / `cy5_crash_18_medium`）。
4. **公開前チェック**: `REVIEW_BEFORE_PUBLIC_MIT` タグ付き Preset の再較正または分離方針をユーザーと確認する。
