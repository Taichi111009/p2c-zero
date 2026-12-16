# P2C-Zero 設計仕様書（確定版）

## 1. 概要・プロジェクト目標・実行環境

### 1.1 プロジェクト方針
**`P2C-Zero`** は、C++17 と Arm NEON / `SDOT`（および開発環境向け AVX2 / スカラー）のみで構成された、外部 ML フレームワーク（Python / PyTorch 等）に一切依存しない自己対局オセロ AI プロジェクトである。
人間の棋譜・定跡データベース・既存最強エンジンの学習済み重みや教師データを一切使用せず、**重みオール 0（タブラ・ラサ）からの自己対局＋終盤完全読みオラクルのみ**で頂点を目指す。

### 1.2 実行・開発環境スペック
| 項目 | 本番・自己対局・学習サーバ（実機確認済み） | 開発環境 |
| :--- | :--- | :--- |
| **環境** | Oracle Cloud Always Free Ampere A1 (Ubuntu 24.04 ARM64) | x86-64 Linux (Antigravity Web 等) |
| **CPU** | Armv8.2-A Neoverse N1（物理 4 コア / 3.0 GHz / SMT なし） | x86-64 (AVX2 / スカラー) |
| **キャッシュ** | 64 KiB Private L1D / **1 MiB Private L2** / 32 MiB 物理ソケット共有 SLC | 環境依存 |
| **命令セット** | `asimd` (NEON), `asimddp` (`SDOT` 2 命令/cyc), `atomics` (ARMv8.1 LSE), `fphp`, `asimdhp` | `AVX2` またはスカラー参照 |
| **メモリ / ストレージ** | 24 GB RAM / 200 GB Block Volume（完全 CPU 完結・GPU なし） | — |
| **コンパイラ / ビルド** | `uname -m == aarch64`: `-O3 -mcpu=neoverse-n1 -flto` | `uname -m == x86_64`: `-O3 -march=native`（＋`aarch64-linux-gnu-g++` クロス構文検証） |

> **ハードウェア上の重要前提（Private L2 vs 共有 SLC）**:
> Ampere Altra の 32 MiB SLC は最大 80 コアの物理ソケット全体（他テナント含む）で共有されるため、ノイズやバンド幅競合を受けやすい。一方、**1 MiB L2 キャッシュは物理コア完全専有（無競合）**である。そのため、評価モデルやルックアップテーブルが「1 MiB Private L2（理想的には 64 KiB L1D）に収まるか否か」が 4 コア並列時の実効 NPS を大きく左右する。

### 1.3 言語・依存制約
- C++17 単一プロジェクト（標準ライブラリ + SIMD 組込みヘッダ + `std::thread` / OpenMP のみ）。
- `Makefile` で `uname -m` を自動判定し、`aarch64` / `x86_64` の最適ビルドと `aarch64-linux-gnu-g++` による ARM64 構文チェックターゲットを提供する。

---

## 2. リポジトリ・ディレクトリ構成

```text
p2c-zero/
├── docs/
│   └── DESIGN.md               # 本設計仕様書
├── Makefile                    # uname -m 自動判定 + aarch64 クロス構文チェック
├── src/
│   ├── core/
│   │   ├── types.hpp           # スコア定数・丸め関数・Sample32・MAX_MOVES
│   │   ├── board.hpp           # 盤面表現・合法手・着手・final_disc_diff
│   │   ├── bitboard_simd.hpp   # NEON / AVX2 / スカラー 3 バックエンド抽象層
│   │   ├── hash.hpp            # テーブルレス 64-bit ハッシュ + D4 正規化ハッシュ
│   │   └── thread_pool.hpp     # 常駐ワーカースレッドプール (LocalTrainerPool)
│   ├── search/
│   │   ├── tt.hpp              # ロックフリー 64B 4-way 置換表 (probe_st NEON / 並列 clear)
│   │   ├── stability.hpp       # Sound Stability (厳密確定石下界)
│   │   ├── mpc.hpp             # eg_d2 パリティ一致 MPC + パラメトリック LUT + CSV 読込
│   │   ├── endgame.hpp         # 終盤完全読みソルバー + LocalEndgameTT + last1..4
│   │   └── search.hpp          # SearchEngine<Eval> (PVS + EG-Ladder + LMR + CorrHist + Lazy SMP)
│   ├── eval/
│   │   ├── eval_interface.hpp  # ゼロコスト抽象インターフェース (CRTP/Concept)
│   │   ├── eval_common.hpp     # D4 軌道・機動力・確定石共通プリミティブ
│   │   ├── eval_baseline.hpp   # Milestone 1 検証用 (NullEval / MobilityEval)
│   │   ├── eval_ntuple.hpp     # 候補 A: FusedEntry16 + SDOT 統合評価
│   │   ├── eval_l2_hybrid.hpp  # 候補 B: Quadrant-Local + Global Dyadic-FM + 4-cell LUT
│   │   ├── eval_eofm.hpp       # 階層的 EO-FM (50 パターン + Sub-Tuple + Faithful σ)
│   │   ├── eval_p2core.hpp     # 主力 P2CoreV1/V2/V3Eval (16 型 64 パターン L2 常駐)
│   │   ├── endgame_mo.hpp      # 終盤 Move Ordering (EGMO v1/v2/v3)
│   │   └── midgame_mo.hpp      # 中盤 Move Ordering (MIDMO v3)
│   ├── train/
│   │   ├── ring_buffer.hpp     # V1 (24B) / V2 (32B Sample32) mmap リングバッファ
│   │   ├── selfplay.hpp        # DCR 自己対局 + RGSC (PRB) + PFSP + TreeStrap 回収
│   │   ├── trainer.hpp         # FusedNTupleTrainer / 共通損失・AdamW 基盤
│   │   ├── trainer_eofm.hpp    # P2-HPF-EOFM 学習器 (O(M) シャードスタンプ集約)
│   │   ├── trainer_p2core.hpp  # P2CoreV1/V2/V3 学習器 (Hier-IRLS-PCG + QAT + RCR)
│   │   ├── mlp_complete.hpp    # 終盤完全 MLP/QAT 補助
│   │   ├── open_dag.hpp        # 序盤 DAG 拡張リング構築
│   │   ├── fastgate_calibrator.hpp # FastGate しきい値自動校正
│   │   ├── mpc_calibrator.hpp  # 非循環 1 段 MPC・パラメトリック σ 校正器
│   │   └── quantize.hpp        # QAT + .p2z 出力 + FP32/INT8 誤差ゲート
│   ├── arena/
│   │   ├── xot.hpp             # XOT 開始局面ローダ・先後ペア対戦管理
│   │   ├── sprt.hpp            # Pentanomial SPRT 昇格判定
│   │   ├── arena.hpp           # XOT 自己対戦アリーナ
│   │   ├── spsa.hpp            # 20 変数 SPSA 探索パラメータチューナー
│   │   └── edax_driver.hpp     # Edax 4.7 GTP ベンチマーク・トレースドライバ
│   └── main.cpp
├── tests/                      # Layer 1〜4 CI テスト群
└── data/                       # ffo40_59.pos, xot_openings.txt, mpc_default.csv 等
```

---

## 3. 柱①：絶対にバグらない探索・終盤エンジン（Milestone 1）

### 3.1 完全単一スコア空間と安全丸め変換
スコア表現の変換バグを根絶するため、全体で以下の単一スケールを厳守する。

- **終盤ソルバー内部（`empties <= 15` 等）**: 純粋な整数石差 `[-64, +64]`。
- **中盤探索・置換表（TT）・学習データ**: `1 石 = 128` 単位の固定小数点整数 `[-8192, +8192]`。
  - `constexpr int SCORE_UNIT  = 128;`
  - `constexpr int SCORE_MAX   = 8192;` (`64 * 128`)
  - `constexpr int SCORE_INF   = 16000;`
  - `constexpr int SCORE_ABORT = 30000;`
- **終局石差ルール集約**: 両者連続パスまたは空きマス 0 の終局判定および公式ルール（勝者に空きマスを加算、引き分けは `0`）の計算は単一関数 `final_disc_diff(uint64_t P, uint64_t O)` に集約し、自己対局・終盤探索・テストのすべてで共有する。

#### C++17 負数安全丸め変換（`floor_div128` / `ceil_div128`）
C++17 では負数に対する `/`（ゼロ方向丸め）や `>>`（算術右シフトの実装定義依存）により、中盤ウィンドウ `[alpha, beta]` から終盤ウィンドウ `[a_eg, b_eg]` への変換で境界が潰れる危険がある（例: `-1 / 128 == 0`）。これを完全に防ぐため、意図を明確化したインライン関数を定義し、負数境界（`alpha = -1, beta = 0`、`alpha = -129, beta = -128` 等）を単体テストで検証する。

```cpp
inline constexpr int floor_div128(int x) noexcept {
    return (x >= 0) ? (x / 128) : -((-x + 127) / 128);
}

inline constexpr int ceil_div128(int x) noexcept {
    return (x >= 0) ? ((x + 127) / 128) : -((-x) / 128);
}
```
これにより、任意の整数 `alpha < beta` に対して常に `a_eg = floor_div128(alpha) < ceil_div128(beta) = b_eg` が保証され、終盤ソルバーの探索窓が退化しない。

### 3.2 デュアル SIMD 抽象層（`bitboard_simd.hpp`）とテーブルレスハッシュ（`hash.hpp`）
1. **3 バックエンド同一 I/F 隠蔽**: `__ARM_NEON` / `__AVX2__` / 純スカラー参照（検証オラクル）を共通ヘッダで抽象化し、着手生成・反転マスク・機動力計算・ポップカウントを提供する。Layer 1 CI で 100 万局面に対し全バックエンドのビット完全一致を検証する。
2. **Neoverse N1 固有の設計配慮**:
   - ARM64 には汎用 GPR の 1 命令 `popcnt` が無く、スカラー `__builtin_popcountll` は GPR ↔ NEON 転送を含めて **10〜12 サイクル**を要する。終盤の `last1..4` や機動力集計では可能な限り NEON レジスタ内に値を留め、`vcntq_u8`（2 命令/cyc）および `vpaddq` / `uaddlv` 系で処理する。
   - BMI2 (`PEXT`) は ARM64 に存在しないため依存しない。`calc_flip` 実装は **NEON 128-bit Kogge-Stone** と **ARM64 `rbit`（`__builtin_bitreverse64`）を用いた 4 方向 Hyperbola Quintessence** を Milestone 1 で実測比較し、高速な方を採用する。
3. **テーブルレス 64-bit 盤面ハッシュ（L1D 0 KiB 消費）**:
   - 行別 Zobrist テーブル（`8 × 256 × 8B × 2 = 32 KiB`）は Neoverse N1 の 64 KiB L1D の半分を消費し、評価 MLP 重み（45 KiB）と L1D を奪い合う。
   - オセロの盤面状態は `(P, O)` の 128 bit のみで完結するため、SplitMix64 / Wyhash 系の乗算 XOR ミキサー（あるいは ARM64 `CRC32X`＋最終ミキシング）による**テーブルレス直接ハッシュ**を採用する（約 6 サイクル・L1D 消費 0 KiB・x86-64/ARM64 で同一値）。
   - 未初期化の空 TT スロット `(0, 0)` との衝突を防ぐため、ハッシュ値生成時に必ず **`hash |= 1ULL`** を適用する。

### 3.3 ロックフリー 64B キャッシュライン置換表（`tt.hpp`）
- **構造**: 16B エントリ × 4-way = 64B バケット（`alignas(64)`）。
- **Torn Read 排除**: Bob Hyatt 式 XOR チェックサム（`std::atomic<uint64_t> key_xor_data`, `std::atomic<uint64_t> data`）。ARM64 では重たい 128-bit `CASP` を使わず、`memory_order_relaxed` の 64-bit atomic load/store のみで構成する。探索側では子ノードのハッシュ計算直後に `__builtin_prefetch(&tt[idx], 0, 1)` を発行してレイテンシを隠蔽する。

#### `data` 64-bit レイアウト（初期設計案 → 現行は 6.1 節参照）
| ビット範囲 | 幅 | フィールド名 | 内容・制約 |
| :--- | :---: | :--- | :--- |
| `[0..15]` | 16b | `score_lo` | `int16_t` 下界（`[-SCORE_INF, SCORE_MAX]`） |
| `[16..31]` | 16b | `score_hi` | `int16_t` 上界（`[-SCORE_MAX, SCORE_INF]`） |
| `[32..37]` | 6b | `depth` | 残り探索深さ（`0..63`） |
| `[38]` | 1b | `is_exact` | `1`: 終盤完全読み結果（`[-64, +64]`）、`0`: 中盤評価値（`1 石 = 128`） |
| `[39..41]` | 3b | `mpc_level` | `0`: 全幅探索、`1..7`: MPC カットレベル |
| `[42..48]` | 7b | `best_move` | 最善手スクエア（`0..63`, `64` = `MOVE_NONE`） |
| `[49..55]` | 7b | `second_move` | 第 2 候補手スクエア（`0..63`, `64` = `MOVE_NONE`） |
| `[56..62]` | 7b | `gen` | 探索世代 ID（現行実装は `gen` 4b + `cost` 5b、6.1 節参照） |
| `[63]` | 1b | `valid` | 有効フラグ（`1` = 占有、`0` = 空スロット） |

#### 境界汚染・タイムアウト安全規則
1. **異条件マージ禁止**: 既存エントリへ書込む際、`(depth, is_exact, mpc_level)` の 3 つ組が完全一致する場合のみ既存の `[score_lo, score_hi]` を維持して狭める（fail-high なら `score_lo` 更新、fail-low なら `score_hi` 更新、exact なら両方更新）。**1 ビットでも条件が異なる場合は、未更新側の境界を必ず `-SCORE_INF` または `+SCORE_INF` にリセット**し、MPC 選択探索の上下界が完全読みや深探索へ混入するバグを構造的に遮断する。
2. **タイムアウト即伝播**: 探索中断時（`SCORE_ABORT`）は一切 TT 書込みを行わず、全コールスタックを即座に巻き戻す。

### 3.4 5 段構成の終盤完全読みソルバー（`endgame.hpp`）
終盤ソルバーは評価器を一切保持せず、`kIncremental` 差分更新も呼び出さない。空きマス数に応じた 5 段構成で実装する：
1. **`empties == 1..4` (`last1..4`)**: αβ ウィンドウ付き専用展開＋空きマスリスト＋4 象限パリティ。
2. **`empties == 5..9`**: 4 象限パリティ＋簡易手順（TT 不使用で低オーバーヘッド）。
3. **`empties == 10..15`**: TT（`is_exact = 1`, 整数石差 × 128 スケールまたは変換格納）＋ **Sound Stability Cutoff** ＋ 簡易 Fastest-First（相手の合法手数のみによる昇順ソート）。
4. **`empties >= 16`**: TT ＋ **Sound Stability Cutoff** ＋ Enhanced Transposition Cutoff (ETC) ＋ フル Fastest-First。
5. **ルート接続**: 中盤評価器の予測値 $\hat{v}$ を中心とした Null-Window Search (NWS) のステップ探索で `[alpha, beta]` を確定する。

> **Stability Cutoff の健全性制約**: 確定石判定 `stability.hpp` は「真の確定石の厳密な部分集合（過大評価ゼロ）」のみを返す Sound な実装に限定し、常に Layer 2（1,000 問誤差 0）および Layer 3（FFO 20 問）で厳密解の一致を検証する。

### 3.5 中盤探索（PVS + `B4_HYBRID` + `eg_d2` MPC + 評価マージン連動 LMR）

#### 並列 2 モード分離
- **自己対局モード**: 1 コア 1 対局 × 4 独立スレッド（各スレッド専用 64 MiB TT）。スレッド間同期ロス 0。
- **対局・アリーナモード**: 4 スレッド Lazy SMP（共有ロックフリー 512 MiB TT、スレッド別 depth オフセットとシード揺らぎ）。

#### `B4_HYBRID`（Move Ordering）仕様
各ノードで合法手 $m_1, \dots, m_k$ に対して以下の優先度で並べる：
1. **最優先候補**: `TT best_move`（スコア `1 << 30`）→ `TT second_move`（`1 << 29`）→ キラー手 1/2（`1 << 28`, `1 << 27`）。
2. **残り深さ `depth <= 3`（高速軽量ソート）**:
   $$\text{order\_score}(m) = w_{\text{hist}} \cdot \text{history}[\text{ply}\%2][m] + w_{\text{pos}} \cdot \text{STATIC\_SQ\_BONUS}[m] - w_{\text{mob}} \cdot \text{opp\_mobility}(m)$$
3. **残り深さ `depth >= 4`（`B4_HYBRID`: 1-ply 浅評価ハイブリッド）**:
   未探索の非 TT/非キラー手について、実際に 1 手進めた子局面の `d = 0` 静的評価 $v_0(\text{child}(m))$ を取得し、ヒストリー・静的マス点・相手機動力と線形結合する（子ノード目線なので符号反転 $-\!v_0$）：
   $$\text{order\_score}(m) = -v_0(\text{child}(m)) + \alpha_{\text{hist}} \cdot \text{history}[\text{ply}\%2][m] + \alpha_{\text{pos}} \cdot \text{STATIC\_SQ\_BONUS}[m] - \alpha_{\text{mob}} \cdot \text{opp\_mobility}(m)$$

```cpp
// B4_HYBRID 擬似コード (非 TT / 非キラー手)
for (int i = special_count; i < num_moves; ++i) {
    Move m = moves[i];
    int base = history_score(m) + static_sq_bonus(m) - opp_mob_penalty(m);
    if (depth >= 4) {
        Board child = apply_move(board, m);
        int child_eval = eval.evaluate_no_inc(child.P, child.O, ply + 1).score; // 子視点
        moves_score[i] = -child_eval + (base >> 2);
    } else {
        moves_score[i] = base;
    }
}
```
※ 1-ply 浅評価で子局面の `evaluate` を呼ぶ際は `eval` のインクリメンタル状態を汚さない（または軽量フォワードパスを用いる）設計とし、候補 A での負荷バランスも PoC で検証する。

#### `eg_d2`（パリティ一致 `d/2` MPC）および動的 $t$ 仕様
- **浅深パリティ厳密一致スケジュール**: 探索深さ $d \in [3, 10]$ に対し、浅探索深さ $d_s$ を「$d/2$ 以下かつ $d$ と偶奇パリティが一致する最大整数」として以下の式で定義する：
  $$d_s = \lfloor d / 2 \rfloor - \left( (\lfloor d / 2 \rfloor \oplus d) \mathbin{\&} 1 \right)$$
  これにより、以下の **8 ペア** が厳密に生成される：
  - 奇数: `(1, 3), (1, 5), (3, 7), (3, 9)`
  - 偶数: `(2, 4), (2, 6), (4, 8), (4, 10)`
  （※素朴な `((d/2) & ~1) + (d & 1)` は `d=5` で `d_s=3` となり `d/2` を超えるため、上式を採用する）
- **カット条件**:
  - 予測スコア: $\text{mpc\_score} = a \cdot v_{d_s} + b$
  - 下限（Beta カット）: `mpc_score >= beta + ceil(t_eff * sigma)` なら fail-high（`beta` を返す）
  - 上限（Alpha カット）: `mpc_score <= alpha - ceil(t_eff * sigma)` なら fail-low（`alpha` を返す）
  - ただし実効しきい値係数 $t_{\text{eff}}$ は基本値（中盤校正値 $t_{\text{base}} \approx 1.25\text{–}1.30$）に、終盤接近時の動的引き上げ（`--mpc-dyn-t`: 例 `empties <= 24` から段階的に $t$ を加算し、完全読み直前の取りこぼしを防止）および 4.4 節の `Neural-MPC` 倍率を乗じて決定する。
- **実行時 CSV 読込仕様**:
  - `data/mpc_default.csv` または `--mpc-csv <path>` で実行時に読み込む。
  - 列フォーマット: `ply_bucket,depth,d_shallow,a,b,sigma`（線形回帰 $v_d \approx a \cdot v_{d_s} + b$ および残差標準偏差 $\sigma$）。

#### 【重要制約】静的 Razoring / Futility Pruning の不採用と LMR 制限
オセロは 1 手の着手による確定石・コーナー奪取や手詰まり連鎖の影響が大きく、**静的評価と浅深探索の 4 石超乖離が `24–32%`（`p99 = 15–28 石`）に達する**。そのためチェス型の静的 Razoring や Futility Pruning は探索の健全性を破壊する（Edax・Egaroucid とも不採用）。
よって本エンジンでは静的 Razoring / Futility Pruning を**完全に禁止**し、内部ノード評価値の再利用は以下の 2 点のみに厳格に限定する：
1. **手順並び替え（`B4_HYBRID`）**
2. **評価マージン連動 LMR（Safe Late Move Reduction）**:
   - 条件: `move_index >= 3 && depth >= 3 && !is_pv_node && (static_eval + 512 < alpha)`（`512 = 4.0 石`）を満たす場合のみ探索深さを `1-ply` 削減する。
   - **再探索義務**: 削減探索で `score > alpha`（fail-high）となった場合は、**必ずフル深さで再探索**して正確性を保証する。

### 3.6 Milestone 1 の段階的実装順（M1-a〜M1-d）と 4 層 CI ゲート
最初から全最適化を投入せず、以下の 4 段階を 1 つずつゲート通過させながら構築する：

1. **M1-a（正しさの土台）**:
   - スカラー参照ビットボード＋`final_disc_diff`＋`floor_div128`/`ceil_div128`＋パス符号反転＆負数境界単体テスト。
   - `bitboard_simd.hpp`（NEON / AVX2 / スカラー）実装＋**Layer 1 CI（100 万局面ビット完全一致 ＋ 標準オセロ Perft Mode 1 `d1..d10` 厳密一致：`d1=4, d2=12, d3=56, d4=244, d5=1,396, d6=8,200, d7=55,092, d8=390,216, d9=3,005,288, d10=24,571,284`）**。
   - 最小構成の終盤 αβ＋4 象限パリティ＋**Layer 2 CI（ランダム `empties=1..12` 1,000 局面での素朴ミニマックス誤差 0 照合）**。
2. **M1-b（TT＋FFO 軽量ベースライン確立）**:
   - テーブルレス 64-bit ハッシュ＋ロックフリー 64B 4-way TT＋NWS 終盤ドライバを実装。
   - **Layer 3-pre CI（最適化前ベースラインとして軽量サブセット FFO #40–47 の厳密石差一致＋基準時間計測）**。
3. **M1-c（終盤高速化の段階投入 — 1 機能ごとに Layer 2 + Layer 3 再通過）**:
   - ① `last1..4` 展開＋空きマスリスト
   - ② Fastest-First（簡易 → フル）＋TT ムーブオーダリング
   - ③ Sound Stability Cutoff
   - ④ ETC＋TT プリフェッチ
   - **Layer 3 CI（FFO #40–59 全 20 問完走＋厳密石差一致＋合計所要時間短縮の実測確認）**。
4. **M1-d（中盤 PVS＋Lazy SMP＋ファズゲート）**:
   - 中盤 PVS＋`MobilityEval`＋`B4_HYBRID`＋`eg_d2` CSV MPC＋評価マージン連動 LMR＋`SCORE_ABORT` 即伝播＋4 スレッド Lazy SMP。
   - **Layer 4 CI（4 スレッド 1–5ms 強制タイムアウト 10,000 回ファズテスト：クラッシュ・ハング・TT 破損・不正スコア 0 件）**。

---

## 4. 柱②：評価アーキテクチャと探索統合（Milestone 2）

### 4.1 探索コアとのゼロコスト疎結合（CRTP / テンプレートポリシー）
葉評価は毎秒数百万〜数千万回呼ばれるため、ホットパスでの仮想関数（`virtual`）呼び出しを禁止し、`template <typename Eval> class SearchEngine` としてコンパイル時ポリモーフィズムで完全インライン化する。CLI およびアリーナ対戦時の切替のみ薄いランタイムラッパーで包む。

```cpp
struct EvalOutput {
    int16_t score;   // [-8192, +8192] (1 disc = 128)
    uint16_t sigma;  // 葉予測不確実性 (0 = 未使用 → CSV MPC にフォールバック)
};

// すべての評価器 (NullEval, MobilityEval, FusedNTupleEval, L2HybridEval) が満たす Concept
struct EvaluatorConcept {
    static constexpr bool kIncremental = false; // true のときのみ中盤で差分更新を呼ぶ
    static constexpr bool kHasSigma    = false;

    void reset(uint64_t P, uint64_t O);
    void make_move(uint64_t P, uint64_t O, int sq, uint64_t flipped);
    void unmake_move(uint64_t P, uint64_t O, int sq, uint64_t flipped);
    EvalOutput evaluate(uint64_t P, uint64_t O, int ply) const;
    // B4_HYBRID 等の非破壊・単発評価用（インクリメンタル状態を汚さない）
    EvalOutput evaluate_stateless(uint64_t P, uint64_t O, int ply) const;
};
```

### 4.2 候補 A（堅実な SIMD 解禁本線：`FusedEntry16` + `SDOT` 統合評価）
- **パターン融合テーブル**: 主要 24 パターン（Key-14 + Center-10）を `alignas(16) struct FusedEntry16 { int16_t w[4]; int8_t h[8]; };`（16 EO ブロック偶奇分離、総サイズ 61.44 MiB、探索時アクティブ領域 ~5 MiB）へ融合。`kIncremental = true` で中盤差分インデックス更新を行い、追加キャッシュミスなしで線形項＋非線形特徴を同時に得る。
- **特徴結合 & MLP**: Flood-Fill は廃止し、NEON Kogge-Stone 機動力系 16 特徴 ＋ 48 項 NEON `SCReLU` ＋ 転置重み `vdotq_laneq_s32` (`SDOT`) による `32→16→2` MLP（全 60 手番 45 KiB が L1D 常駐）。
- **PoC 注記**: アクティブ ~5 MiB（4 スレッド独立自己対局時 ~15–20 MiB）が Neoverse N1 の 1 MiB Private L2 から溢れて共有 SLC/DRAM 競合の影響を受ける度合いを実測で検証する。

### 4.3 候補 B（Private L2 常駐の脱 N-Tuple 本線：`Quadrant-Local + Global Dyadic-FM` ＋ `4-cell LUT Patch-Encoder`）
巨大 10 マス 3 進テーブル（数十 MiB）を完全に廃止し、**モデル全体 `< 512 KiB`（1 MiB Private L2 に 100% 収容・4 コア完全無競合）**に収める革新的アーキテクチャ。学習破綻リスクの高い STE ベース `BitHamming` は本線から除外し、以下の 2 モジュール＋統合 MLP で構成する。

#### モジュール 1：`Quadrant-Local + Global Dyadic-FM`
グローバル和のみの FM（$s = \sum v_i$）では「左上隅 × 上辺（隣接）」と「左上隅 × 下辺（対角反対側）」を区別できない問題を解決するため、2 階建ての FM を採用する：
1. **共通アトム埋め込み**: 全手番共有の 5〜6 マス $D_4$ 対称アトム埋め込み（$3^5=243$ / $3^6=729$ 状態、全重み `< 400 KiB` で Private L2 常駐）。
2. **Quadrant-Local FM（厳密 $D_4$ 同変）**: 4 象限 $k \in \{0, 1, 2, 3\}$ ごとに「その象限の隅＋隣接 2 辺＋対角線アトム」のみで局所和 $s_k = \sum_{i \in Q_k} v_i$ を作り、象限内 2 次交差項を算出する：
   $$q_k = \frac{1}{2} \left( s_k \odot s_k - \sum_{i \in Q_k} v_i \odot v_i \right)$$
   4 象限で同一の射影重みを共有することで厳密 $D_4$ 同変性を保ち、各象限の出力を `sum` および `max` で集約して「隅と辺の局所結合（ウイング・ストーナー等）」を捉える。
3. **Global FM**: 盤面全アトム和 $s$ から $q_{\text{global}} = \frac{1}{2}(s \odot s - \sum_i v_i \odot v_i)$ を $O(Md)$ で算出し、大局的な辺バランス・パリティ相互作用を捕捉する。
4. **FiLM 変調**: 盤面手数（`ply`）および手番偶奇パリティ依存の軽量 FiLM（スケール $\gamma$・シフト $\beta$）を変調適用する。
5. **整数オーバーフロー安全制約**:
   - 埋め込みベクトル $v_i$ は `int8_t`、和 $s, s_k$ は `int16_t` に保持する。
   - **2 乗および差分演算 $s^2 - \sum v_i^2$ は `int16_t` では飽和・オーバーフローするため、必ず NEON `vmull_s16` / `vmlsl_s16` を用いて `int32_t` で計算する**。その後、固定シフト＋飽和クランプ（`vqmovn_s32` / `vqmovn_s16`）により安全な `int8_t` 特徴量へ変換してから `SDOT` 層へ渡す。

#### モジュール 2：L1D 常駐 `4-cell LUT Patch-Encoder`（厳密 $D_4$ 鏡映共有）
1 マス違いで 30 石跳ぶ局所高次崖（Stoner Trap、辺の罠等）を STE なしの滑らかな勾配で捕捉するため、8 パッチ（4 隅 4×4 ＋ 4 辺 2×8）を 4 マス単位（$3^4 = 81$ 状態）に分解し、厳密 $D_4$ 対称な鏡映共有テーブルで符号化する：

- **テーブル構成（計 5 テーブル = `12.66 KiB` → 64 KiB L1D 完全常駐）**:
  - **4×4 隅パッチ（各 16 マス = 2×2 ブロック 4 分割）**: 主対角線での鏡映対称性を利用し、`外隅 2×2`（1 テーブル）・`隣接 2×2`（対称共有 1 テーブル）・`内隅 2×2`（1 テーブル）の **計 3 テーブル**（対角反転時の 4 マスビット順正規化のみ適用）。
  - **2×8 辺パッチ（各 16 マス = 2×2 ブロック 4 分割）**: 左右鏡映対称性を利用し、`辺外側 2×2`（共有 1 テーブル）・`辺中央 2×2`（共有 1 テーブル）の **計 2 テーブル**。
  - 総メモリ容量: `5 テーブル × 81 状態 × 32 B (int8_t[32]) = 12,960 B`（**`12.66 KiB`**）。
- **パッチ内計算フローとオーバーフロー安全制約**:
  1. 1 パッチあたり 4 つの `int8_t[32]` ルックアップ結果を **`int16_t` に拡張して加算**する（値域 `[-512, +508]` のため `int16_t` で絶対にオーバーフローしない）。
  2. `SCReLU`（`[0, 127]` クランプ後に 2 乗し、`int32_t` 経由または安全範囲で右シフトスケーリングして `int8_t` 化）を適用。
  3. 共有射影重みと `SDOT`（`int32_t` 累積）で圧縮射影し、4 隅・4 辺をそれぞれ `sum`/`max` 集約する。
- **推定推論コスト（3.0 GHz Neoverse N1・8 パッチ合計目安）**:
  - 射影 `32→8` 構成: 約 **144 cyc（~48 ns）**
  - 射影 `32→16` 構成: 約 **208 cyc（~69 ns）**
  - PoC マイクロベンチにて `32→8` と `32→16` の精度対速度トレードオフを比較決定する。

#### 統合ヘッド
`Dyadic-FM` 出力 ＋ `4-cell LUT Patch-Encoder` 集約出力 ＋ NEON Kogge-Stone 機動力系 16 特徴を結合し、`SDOT` MLP（`int32_t` 累積）を通して 2 次元出力 $(\hat{v}, \log\hat{\sigma}^2_{\text{leaf}})$ を得る。

### 4.4 両案共通の探索統合ギミック：`Neural-MPC`
評価器出力ヘッドを 2 次元 $(\hat{v}, \log\hat{\sigma}^2_{\text{leaf}})$ とし、盤面状態の決定論的関数として葉予測の不確実性 $\hat{\sigma}(s)$ を出力する（同一局面に対し同一値となるため PVS/TT と無矛盾）。

1. **学習時の「平均ヘッド餓死」防止（Stop-Gradient β-NLL 対策）**:
   - 素朴なガウス NLL を同時最適化すると、難解な局面で $\hat{v}$ の誤差を減らす代わりに $\hat{\sigma}^2$ を膨張させて勾配 $1/\hat{\sigma}^2 \to 0$ で価値学習を停滞させてしまう。
   - **確定仕様**: 価値ヘッド $\hat{v}$ は**純粋な Huber 損失のみ**で学習し、不確実性ヘッド $\log\hat{\sigma}^2_{\text{leaf}}$ は **`sg(hat_v)`（Stop-Gradient）の残差** $r^2 = (y - \text{sg}(\hat{v}))^2$ の対数分散回帰のみで学習する（共有トランクへの不確実性ヘッドからの逆伝播も原則遮断、または極小重み `0.05` に制限する）。
2. **探索時の安全な適用方法**:
   - $\hat{\sigma}(s)$ の絶対値は終局石差残差の分散であり、MPC に必要な深浅探索差 $\text{Var}(v_d - v_{d_s} \mid s)$ とはスケールが異なる。
   - よって探索時は直接 $\hat{\sigma}(s)$ を用いず、CSV 校正済みの $\sigma_{\text{base}}(d, d_s, \text{ply})$ に対する**クランプ済み無次元倍率**として乗算する：
     $$\sigma_{\text{eff}}(s) = \sigma_{\text{base}}(d, d_s, \text{ply}) \times \text{clip}\!\left(\frac{\hat{\sigma}(s)}{\bar{\sigma}[\text{ply}]},\; 0.6,\; 1.8\right)$$
   - `depth >= mpc_min_depth`（`d >= 3`）でのみ発動し、追加コストを最小化する。

### 4.5 候補 A vs 候補 B の公平な A/B PoC 検証プロトコル
Milestone 1 完了直後に、同一の `SearchEngine<Eval>` 上で候補 A と候補 B を以下の 2 軸で厳密比較する：
1. **実機マイクロベンチ（1 スレッド & 4 スレッド同時実行）**:
   - `perf stat -e cycles,instructions,l2d_cache_refill` を用いて、1 評価あたりのレイテンシ（ns）、L2 キャッシュミス率、および実探索 NPS（`d=6`, `d=8`）を測定。
2. **同一ウォールクロック予算のタブラ・ラサ対決（4 コア・各 4〜6 時間）**:
   - 全重み 0・同一乱数シード・同一探索設定から並列学習を実行し、(a) ホールドアウト終盤厳密局面に対する MAE 推移（サンプル効率）、(b) 経過時間ごとの Edax Lv.1 / Lv.5 勝率、(c) 候補 A vs 候補 B 直接対決（XOT 200 局ペア）の Elo 差で評価する。

---

## 5. 柱③：C++17 ネイティブ学習・自己進化ループ（Milestone 3）

### 5.1 24B `mmap` リングバッファ（パディング 0）
`mmap` ファイル上で 1 億局面 = `2,400,000,000 B`（`2.24 GiB`）を保持する。末尾の 1B 空きを `search_depth` に割り当て、アラインメントパディングをゼロにする：

```cpp
struct alignas(8) TrainingSample {
    uint64_t P;             // +0  (8B) 手番石ビットボード
    uint64_t O;             // +8  (8B) 相手石ビットボード
    int16_t  search_score;  // +16 (2B) 探索スコア (1石=128)
    int8_t   final_diff;    // +18 (1B) 最終石差 ([-64, +64])
    uint8_t  ply;           // +19 (1B) 手数 (0..60)
    uint8_t  flags;         // +20 (1B) ビットフラグ
    uint8_t  search_depth;  // +21 (1B) この局面の探索深さ
    uint16_t gen_id;        // +22 (2B) 生成世代 ID
};
static_assert(sizeof(TrainingSample) == 24, "TrainingSample must be exactly 24 bytes");
```

- **`flags` ビット定義**:
  - `bit 0` (`FLAG_ENDGAME_EXACT`): 終盤完全読み済みの厳密値（`search_score == final_diff * 128`）
  - `bit 1` (`FLAG_OFFPOLICY_TRUNCATE`): 以降の未来手番で探索的悪手が指されたため、`final_diff` を教師に使わず `λ = 1.0`（`search_score` のみ）を強制するフラグ
  - `bit 2` (`FLAG_GAME_END`): 対局の最終サンプル（連続記録での Bellman 整合計算用境界）
  - `bit 3` (`FLAG_AFTER_PASS`): 直前に相手パスが発生して同一手番が連続した局面（**自己対局では合法手 0 のパス局面自体は記録せず、相手パス後に同一手番が連続した次の局面 $s_{t+1}$ に本フラグを立てる**）

### 5.2 4 コア並列学習器（ミニバッチ勾配マージ ＋ 分割 AdamW）
- **Hogwild! 不採用**: 候補 B のような密・L2 常駐モデル（`< 512 KiB`）では、Hogwild! による 4 コア同時書込みがキャッシュライン・ピンポンと AdamW モーメント `(m, v)` 破損を引き起こすため不採用とする。
- **採用方式（決定論的ミニバッチ勾配マージ）**:
  1. バッチサイズ `B = 1024`（各コア 256 局面担当）を各スレッドローカルの勾配バッファで並列計算する（候補 A の疎 N-Tuple 部はスレッドローカル `(index, grad)` リストに蓄積）。
  2. スレッドバリア同期。
  3. 全パラメータ配列（および候補 A のパターン ID 空間）を 4 分割し、4 コア並列で勾配リダクション＋AdamW パラメータ更新を実行する。
  - これによりロック競合ゼロ・L2 フレンドリー・**完全な決定論的再現性**を確保する。
- **損失関数と正則化**:
  - 主価値損失: $\mathcal{L}_{\text{Huber}}(\hat{v}(s),\, y_{\text{target}})$、ここで `FLAG_OFFPOLICY_TRUNCATE` が立っていない限り $y_{\text{target}} = (1 - \lambda) \cdot (\text{final\_diff} \times 128) + \lambda \cdot \text{search\_score}$。
  - Bellman 整合正則化: 連続保存された対局内次局面 $s_{t+1}$（`!FLAG_GAME_END` 時）との整合項。符号規則は **`s_{t+1}` に `FLAG_AFTER_PASS` が立っていれば同符号（$+\hat{v}(s_{t+1})$）、立っていなければ反転（$-\hat{v}(s_{t+1})$）** とする。
  - Stop-Gradient 不均一分散 NLL（4.4 節）。
  - $D_4$ 対称軌道共有 ＋ 出力バイアスの $O(1)$ ヘッド正規化（全重みのゼロ中心化）。

### 5.3 軽量 QAT（Quantization-Aware Training）＆ `.p2z` 誤差ゲート
- **量子化戦略**:
  - 候補 A の線形 `int16` 重みは学習後量子化（PTQ）で十分低劣化。
  - `int8` 埋め込みテーブルおよび `SDOT` MLP 重みは、実装が単純で劣化しない **軽量 QAT** を採用する：
    1. `SCReLU(x) = clamp(x, 0, 1)^2` により活性化値域を固定。
    2. 毎更新ステップでの重みクリッピング `[-W_max, W_max]`。
    3. エポック後半のみ、Forward パスで `int8` 量子化丸め（Backward は STE）を有効化。
- **`.p2z` エクスポート自動検証ゲート**:
  学習完了後に量子化バイナリ `.p2z` を書き出した直後、検証用 10,000 局面に対して **FP32 推論値 vs INT8 `SDOT` 実機推論値** の最大誤差および RMS 誤差を自動計測し、許容閾値を超えた場合は昇格をブロックする。

### 5.4 タブラ・ラサ 4 段階自動カリキュラム & オフポリシー汚染防止
1. **Gen 0 ブートストラップ（探索退化回避）**:
   - 全重み 0 の状態で `d=4` 探索を行うと全葉が `0` を返し、合法手リストの先頭手ばかり選んで局面に極端な偏りが生じる。
   - したがって **Gen 0 のみ**、`empties == 12`（または `14`）まで一様ランダム対局を行い、そこから終盤完全読みオラクルで厳密 `final_diff` を生成し、初期重み（Gen 1）を学習してから探索ループへ移行する。
2. **多様性ノイズとオフポリシー汚染の厳格防止**:
   - **原則ルール**: 探索多様性のためのランダム化は **序盤 `ply 0..8` に限定**し、`ply >= 9` の中盤では **最善手から `0.5 石`（`64` 単位）以内の僅差手のみに対するタイブレーク揺らぎ**だけを許可する（大悪手による `final_diff` の汚染を構造的に防ぐ）。
   - **オプション拡張時の強制ルール**: もし実験的に中盤で大悪手を含む探索的行動（$\epsilon$-greedy 等）を有効化する場合は、その悪手が指された手番より前の全サンプルに **`FLAG_OFFPOLICY_TRUNCATE`** を付与し、学習時のターゲットを強制的に **`λ = 1.0`（`search_score` のみ）** へ切り替えることを必須とする。
   - **パス局面符号反転テスト**: パス発生時に手番とスコア符号が正しく反転（二重反転や未反転を起こさない）ことを単体テストで検証する。
3. **4 段階自動カリキュラム**:
   - **Phase 0（Gen 1〜）**: `d = 4` + 12 空き完全読み、MPC OFF、$\lambda = 0.0$（線形または共通アトム立ち上げ）。
   - **Phase 1**: `d = 6` + 14 空き完全読み、CSV MPC 自動校正 ON、$\lambda = 0.3 \to 0.5$。
   - **Phase 2**: 非線形層（`SCReLU` / `Dyadic-FM` / `4-cell LUT`）の Zero-Init 合流、`eg_d2` MPC、$\lambda = 0.5 \to 0.65$。
   - **Phase 3**: `d = 8` + 16 空き完全読み、`--mpc-dyn-t` + `Neural-MPC`、$\lambda = 0.65 \to 0.75$。

### 5.5 昇格判定（Pentanomial SPRT）＆ Edax 4.6 定点観測
- **世代昇格ゲート（Pentanomial SPRT）**:
  - 同一の XOT 開始局面を先後入れ替えて **2 局ペア**で対局し、ペア単位の結果 `(WW, WD, DD/WL, LD, LL)` による Pentanomial SPRT で判定する。
  - パラメータ: `elo0 = 0, elo1 = 15, alpha = 0.05, beta = 0.05`。
  - 対局上限: Phase 0–2 は **600 局（300 ペア）**、微差勝負となる Phase 3 は **1,000 局（500 ペア）**（LLR 閾値到達で早期終了）。
- **外部ベンチマーク定点観測（ARM64 ビルド Edax 4.6）**:
  - クラウド共有 CPU のジッタによる測定ブレを排するため、時間制限ではなく **Edax 固定深さ（`-l 1` → `-l 5` → `-l 10` → `-l 15`）** との XOT 200 局（100 ペア）を自動実行する。
  - 勝率・平均石差・Elo 推定値を CSV へ継続記録し、勝率しきい値達成で観測レベルを自動昇格する。

---

## 6. 現行主力アーキテクチャ・実装仕様（Phase E1〜E25 同期版）

### 6.1 置換表（TT）64-bit 現行レイアウトと高速化（`src/search/tt.hpp`）
- **現行 `data` 64-bit ビットレイアウト（15-bit 2 の補数スコア＋`cost` 5b＋`gen` 4b）**:
  | ビット範囲 | 幅 | フィールド名 | 内容・制約 |
  | :--- | :---: | :--- | :--- |
  | `[0..14]` | 15b | `score_lo` | 15-bit 符号付き下界（`[-SCORE_INF, +SCORE_INF]`、`SCORE_INF = 16000 <= 16383`） |
  | `[15..29]` | 15b | `score_hi` | 15-bit 符号付き上界（`[-SCORE_INF, +SCORE_INF]`） |
  | `[30..35]` | 6b | `depth` | 残り探索深さ（`0..63`） |
  | `[36]` | 1b | `is_exact` | `1`: 終盤完全読み、`0`: 中盤評価値 |
  | `[37..39]` | 3b | `mpc_level` | `0`: 全幅、`1..7`: MPC カットレベル |
  | `[40..46]` | 7b | `best_move` | 最善手スクエア（`0..63`, `64` = `MOVE_NONE`） |
  | `[47..53]` | 7b | `second_move` | 第 2 候補手（`0..63`, `64` = `MOVE_NONE`） |
  | `[54..57]` | 4b | `gen` | 探索世代 ID（`0..15`） |
  | `[58..62]` | 5b | `cost` | サブツリーコスト `floor(log2(delta_nodes | 1))`（`0..31`） |
  | `[63]` | 1b | `valid` | `1` = 有効エントリ、`0` = 空スロット |
- **置換保護・高速経路**:
  - **3+1 Exact 保護・世代減衰**: 4-way バケット内で Exact エントリと高コスト・新世代エントリを保護し、浅い低コスト探索による深い既存エントリの追い出しを防止。
  - **1T 非 atomic NEON 経路（`probe_st` / `store_st`）**: `num_threads <= 1` 時は 4-way 鍵比較を NEON レジスタで一括判定し、LSE/atomic オーバーヘッドを排除。
  - **高速 `clear()`**: 探索間静止時の全消去は `std::memset` を使用し、65,536 バケット以上では `clear(num_threads)` で並列ゼロクリアを行う。

### 6.2 探索エンジン現行仕様（`src/search/mpc.hpp`, `src/search/search.hpp`, `src/search/endgame.hpp`）
- **パリティ一致 `eg_d2` スケジュール（現行 14 ペア `d = 3..16`）**:
  - `eg_d2_shallow_depth(d)` を非後退の半深さ式 $d_s = 2 \cdot \lfloor d / 4 \rfloor + (d \mathbin{\&} 1)$ に改定（`d=3→1, 4→2, 5→3, 6→2, 7→3, 8→4, 9→5, 10→4, 11→5, 12→6, 13→7, 14→6, 15→7, 16→8`）。
  - **パラメトリック MPC LUT（`MpcTable`）**: 非循環 1 段（$a = 1, b = 0$）校正により導出した連続進行度モデル $\sigma_{\text{mid}}(p, d, d_s)$ およびパリティ分離・PAVA 単調回帰 $\sigma_{\text{eg}}(e, d_s)$ を `mid_sigma_lut_` / `mid_sigma_ds0_lut_` / `mid_sigma_rec_lut_` へ事前展開し、`inv_a` による乗算化でホットパスの除算・超越関数を排除。
- **中盤・終盤統合探索**:
  - **TT 先行プローブ化**: `pvs()` 内部ノードおよび `pvs_depth2_nws()` で `bb::get_moves(P, O)` より先に TT プローブを実行し、TT カットオフ時は合法手生成を遅延・回避。
  - **飛び級終盤ラダー＋空き別借用予算**: 残時間・推定到達可能深さに応じた飛び級終盤ステージ進行と、`exact_borrow_budget_ms()` / `can_borrow_exact()`（`<=17e` 無条件許可、`18e >= 25ms` 等）による時間切れ防止。
  - **4-Table Multi-Correction History（Phase E24）**: 探索内オンライン残差校正テーブル（`corner_cx_[2][2048]`, `edge_[2][2048]`, `center_[2][2048]`, `cont_[2][8][65]`、約 26.1 KiB L1D 常駐）。
  - **終盤ソルバー（`endgame.hpp`）**: `LocalEndgameTT`（5..6 空き専用 L1D テーブル＋7..10 空きテーブル）、`last1..4`、Sound Stability Cutoff（伝播ゼロ時は 2 回目 `popcount` 回避）、`MAX_MOVES = 40` 静的配列上限。

### 6.3 主力評価器 `P2CoreV3Eval` と Move Ordering（`src/eval/eval_p2core.hpp`, `src/eval/endgame_mo.hpp`, `src/eval/midgame_mo.hpp`）
- **`P2CoreV3Eval`（16 型 64 パターン・800,442 状態・Private L2 常駐）**:
  - **混合量子化テーブル**: 13 型（10 セル系・767,637 B）を `int8_t`、3 型（8–9 セル系・65,610 B）を `int16_t` に保持し、ステージ別 3 群シフト（`stage_shift_a/b/c`）でスケーリング。1 ステージあたり **`833,664 B`（`814.125 KiB < 1 MiB Private L2`）**。
  - **グローバル特徴・非線形ヘッド**: `surplus[65]`、`parity_lut[16]`、`potmob_diff[65]`、`edge_stab_diff[33]` に加え、D4 同変 4 象限 Bilinear ヘッド（`qb_w[8]`）を統合。
  - **不確実性テーブル分離**: 不確実性 `var[]` は `VarStageTable` へ分離し、通常推論の L2 キャッシュフットプリントから隔離（`var_sum == 0` は Sigma 未使用センチネル）。
  - **NEON ゼロスタック最適化**: `delta_pow3_x2` 事前 2 倍化、`compute_d1_regs()` / `eval_score_from_regs()` によるレジスタ完結計算、`apply_move_delta_copy()` の 1–2 枚返し特殊化。
- **Move Ordering**: `EGMO3`（終盤 4 型 14 パターン・16 レーンパディング・91,854 状態）および `MIDMO3`（中盤 6 ステージ 2-Q NEON 手並替え）を `SearchEngine` に統合。

### 6.4 現行学習パイプライン・チューナー（`src/train/`, `src/arena/`）
- **V2 リングバッファ（`Sample32`, 32B）とデータ分割**:
  - `ring_buffer.hpp` の `MmapRingBufferV2`（32B `Sample32`、TreeStrap 片側境界センチネル `S32_LAM_TS_EXACT/UPPER/LOWER` 対応）。
  - `hash_board_d4_canonical(P, O)` によるアーキテクチャ非依存の D4 正規化盤面ハッシュを用い、Train/Val 95/5 分割の軌道リークを構造的に遮断。
- **タブラ・ラサ自己対局（`selfplay.hpp`）**:
  - DCR Clean v6 に加え、軽量 RGSC（`ForkPosition` リプレイバッファ）、PFSP（相手プール勝率連動選択）、および TreeStrap(αβ) 片側境界サンプル回収を搭載。
- **学習器（`trainer_p2core.hpp`, `trainer_eofm.hpp`, `core/thread_pool.hpp`）**:
  - 共通常駐スレッドプール `LocalTrainerPool`（`core/thread_pool.hpp`）により毎ステップのスレッド再生成を排除。
  - `P2CoreV3` 向け **Multi-Scale Hier-IRLS-PCG v2** ＋ **Fine-60 STE QAT** ＋ **RCR `ListCE(σ)`**（`AdamScratch` と 2 レーン偶奇インプレース平滑化で 60-stage RAM を ~0.9 GiB 削減、1T == 4T ビット一致維持）。
  - `EoFmTrainer` のシャード事前振り分け＋$O(M)$ スタンプ配列集約化。
- **ハイパーパラメータ最適化・ビルド**:
  - `spsa.hpp`: 20 変数 SPSA 探索パラメータチューナー（G1/G2 4T インプロセス対戦＋D4 隔離検証）。
  - `Makefile`: `make pgo` にて出力バイナリパス統一＋`-Werror=missing-profile` によるプロファイル適用保証を実装。
