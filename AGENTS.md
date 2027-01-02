# AGENTS.md — P2C-Zero

## 概要・現チャンピオン構成
- ARM64 Neoverse N1（1 MiB Private L2, NEON）向け完全タブラ・ラサ Othello エンジン（C++17, `-fno-rtti`）。
- 現チャンピオン: `p2core_v3`（`v38a_allgen7 H=32 Dual-SCReLU mob=1`, `e9b0e38`, `fg=1.52`, `SC1.5`, `--eg-wld-first`, NoTracer Rich-PGO）
  - 均衡 1,200 局対 Edax 4.7（3.0s 1T）: **`63.25% / +94.3 Elo`**（Holdout `62.08%` / XOT `64.42%`, 黒番 `68.42%`, 白番 `58.08%`, `AvgDiff=+1.43`, `ExactReach=100.0%`, `ExactErr(<=18e)=0/9734`, 中盤 `7.27 MNPS`）。
  - 重み: `runs/p2core_e56a_gen11_allgen7/p2core_v38a_allgen7_ds32_mob_h.p2z`
  - MPC: `runs/p2core_e56a_gen11_allgen7/p2core_v38a_allgen7_ds32_mob_h_g6_uampc.csv`
  - パラメータ: `runs/p2core_e46_clean_sc15_1200g/v27a_e46_clean_sc15.txt`
  - MO: `runs/p2core_e16b/eg_mo_v3_1st.egmo`, `runs/p2core_e24b_midmo/mid_mo_v2_gen2.midmo`

## ディレクトリ・主要モジュール地図
- `src/core/`
  - `types.hpp` — `SCORE_UNIT=128`, `MAX_MOVES=40`, `Sample32`
  - `bitboard_simd.hpp` — NEON/GPR 合法手・反転（`FlipContextHybrid`）
  - `board.hpp` — 盤面・`compute_parity`
  - `hash.hpp` — Zobrist ハッシュ・D4 正規化盤面ハッシュ
  - `thread_pool.hpp` — 常駐 `LocalTrainerPool`
- `src/eval/`
  - `eval_interface.hpp`, `eval_baseline.hpp`, `eval_common.hpp` — 共通概念・`NullEval`/`MobilityEval`・SDOT 補助
  - `endgame_mo.hpp` (`EGMO3`), `midgame_mo.hpp` (`MidMo`) — 終盤／中盤 1-ply MO
  - `eval_p2core.hpp` — ファサード（本体は `src/eval/p2core/`）
  - `p2core/{types,weights_io,eval_d1_batch,eval_linear_neon,eval_ds32_neon,eval_scalar_ref}.hpp`
- `src/search/`
  - `tt.hpp` — 64B SoA ロックフリー TT（NEON `probe_st`）
  - `stability.hpp` — 安定石・二辺カット
  - `mpc.hpp` — パラメトリック MPC LUT & UA-MPC
  - `endgame.hpp` — 18e 完全読みソルバ（LocalTT・パリティ順）
  - `search.hpp` — ファサード（本体は `src/search/detail/`）
  - `detail/{config_params,root_clock_wld,root_workers,move_order,leaf_d1_d3,mpc_probe,pvs_core}.hpp`
- `src/train/`
  - `ring_buffer.hpp` — `MmapRingBufferV2` + `.own` サイドカー
  - `open_dag.hpp`, `selfplay.hpp`, `reanalyze.hpp`, `mpc_calibrator.hpp`
  - `trainer_p2core.hpp` — ファサード（本体は `src/train/p2core/`）
  - `p2core/{config,hier_map,dataset_distill,phase1_adamw,phase2_ds32_a,phase2_ds32_b,phase3_qat_export}.hpp`
- `src/arena/` — `xot.hpp`, `sprt.hpp`, `arena.hpp`, `edax_driver.hpp`, `spsa.hpp`
- `src/cli/` — `common.hpp`, `cmd_train_mo.hpp`, `cmd_train_data.hpp`, `cmd_eval_bench.hpp`（`src/main.cpp` は薄いディスパッチャ）

## 現役 CLI サブコマンド（11 本）
`selfplay-dcr`, `gen-open-dag`, `train-p2core`, `calibrate-mpc`, `train-eg-mo`, `train-mid-mo`, `arena`, `bench-edax`, `bench-ffo`, `spsa-tune`, `reanalyze-ring`

## ビルド・CI・PGO
- 全ビルド・静的解析・全 9 CI: `make -j$(nproc) all && make check-arm64 && make test`
- NoTracer Rich-PGO（40 ペア `xot_openings.txt` + FFO d=20 + open20 d=18 + EG 5 問、`-fno-peel-loops -fno-tracer`）: `make pgo`
- 参照タグ（削除前コード）: `archive/pre-cleanup-1be679a`

## 厳守ルール
1. **Neoverse N1 64 KiB L1I クリフ**：ホットループのテンプレート複製・過度なインライン展開・`[[gnu::noinline]]` 境界破壊は禁止。変更時は FFO `d=20` / `open20 d=18` の実時間・`perf stat` を確認すること。
2. **Holdout 非リーク**：`data/xot_holdout_300.txt` は最終 1,200 局 Edax ゲート専用。開発・SPSA・PGO・SPRT では使用厳禁。
3. **8 強教師の読込み・推論互換維持**：`v18/v22a`（FM16）・`v23b/v26a`（DS16）・`v27a/v29a/v30a/v31a`（DS32）の全 `.p2z` ロード＋推論パスを壊さないこと（`src/eval/p2core/`）。
4. **検証ゲート厳守**：非等価な枝刈り変更は高検出力 SPRT（STC→LTC, 独立序盤）で確認し、退行・偽陽性は速やかにリバートして記録すること。
