# CY6c 試聴記録（ユーザー主観評価）

- **記録日**: 2026-12-26
- **対象バージョン**: `cymbalium 0.3.0-cy6c`（Rust `f64` スカラー参照実装）
- **対象 WAV**: `outputs/wav/cy6c/`（48 kHz / PCM24 / Mono、SHA-256 記録済み: [cy6c_wav_hashes.json](../outputs/metadata/cy6c_wav_hashes.json)）
- **集計**: **良い 14 / 普通 0 / 不自然 0 / 未評価 7**（合計 21 本）

## 個別評価（原文記録）

### Dual-Shell Hi-Hat (`H01`–`H06`)
- `H01` Closed: **良い**
- `H02` Half-open: **良い**
- `H03` Open＋Shimmer: **良い**
- `H04` 改良Pedal Chick: **良い**
- `H05` Open to Closed / Choke: **良い**
- `H06` 8th / 16th Groove: **良い**

### Mallet / Brush (`X01`–`X07`)
- `X01` Ride Soft Felt Mallet (Hertz): **未評価**
- `X02` Ride Hard Rubber Mallet (Hertz): **未評価**
- `X03` Ride Soft Felt Mallet (Smooth Pulse): **未評価**
- `X04` 18" Crash Soft Mallet Swell: **未評価**
- `X05` Brush Ride Jazz Swing (`ride_v2`): **未評価**
- `X06` Brush Ride Sweep / Swirl / Scrape: **未評価**
- `X07` Hi-Hat Brush Groove: **未評価**

> 注記: `X01`〜`X07` は未試聴・未評価として明示的に記録する（試聴済みとみなさない）。なお、`X01`〜`X04` は Python 参照実装と PCM24 ビット完全一致、`X05`〜`X07` は `ΔRMS = -0.06 〜 +0.21 dB` で数値検証済み。

### Sizzle (`S01`–`S03`)
- `S01` Rivet Sizzle Ride: **良い**
- `S02` Chain Sizzle Ride: **良い**
- `S03` Rivet Sizzle＋Brush: **良い**

### External Audio / Full SAV / 総合 (`E01`, `E02`, `N01`, `N02`, `M01`)
- `E01` External Percussive＋Noise＋Strike: **良い**
- `E02` Sustained Chord Resonator: **良い**
- `N01` 16インチ Crash Full SAV 強打: **良い**
- `N02` 16インチ Crash Standard＋Stochastic 強打: **良い**
- `M01` Ride＋Crash＋Hi-Hat 総合演奏: **良い**

## マイルストーン判定

- 上記 14 本の試聴評価（14/14 良い・不自然 0）および既存の数値検証結果に基づき、**CY6c を実装完了**として固定し、CY6d（最適化・Portable DSP・WASM・リリース準備）へ進む。
- CY6c の `f64` スカラー実装および全 WAV ハッシュ・数値参照（[cy6c_f64_reference.json](../outputs/metadata/cy6c_f64_reference.json)）を CY6d の正式な `F64Reference` 回帰基準として保持する。
