#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <memory>
#include <sstream>
#include <string>
#include <type_traits>
#include <vector>

#include "arena/arena.hpp"
#include "arena/edax_driver.hpp"
#include "arena/sprt.hpp"
#include "arena/xot.hpp"
#include "core/types.hpp"
#include "eval/eval_baseline.hpp"
#include "eval/eval_l2_hybrid.hpp"
#include "eval/eval_ntuple.hpp"
#include "search/mpc.hpp"
#include "train/mpc_calibrator.hpp"
#include "train/quantize.hpp"
#include "train/ring_buffer.hpp"
#include "train/selfplay.hpp"
#include "train/trainer.hpp"

namespace fs = std::filesystem;

namespace {

enum class ModelKind {
    Null,
    Mobility,
    CandALinear,
    CandAFull,
    CandAAuto,
    CandB8,
    CandB16
};

inline bool parse_model_kind(const std::string& s, ModelKind& out) {
    if (s == "null")            { out = ModelKind::Null; return true; }
    if (s == "mobility")        { out = ModelKind::Mobility; return true; }
    if (s == "cand_a_lin")      { out = ModelKind::CandALinear; return true; }
    if (s == "cand_a")          { out = ModelKind::CandAFull; return true; }
    if (s == "cand_a_auto")     { out = ModelKind::CandAAuto; return true; }
    if (s == "cand_b8")         { out = ModelKind::CandB8; return true; }
    if (s == "cand_b16")        { out = ModelKind::CandB16; return true; }
    return false;
}

inline const char* model_kind_name(ModelKind mk) noexcept {
    switch (mk) {
        case ModelKind::Null:        return "null";
        case ModelKind::Mobility:    return "mobility";
        case ModelKind::CandALinear: return "cand_a_lin";
        case ModelKind::CandAFull:   return "cand_a";
        case ModelKind::CandAAuto:   return "cand_a_auto";
        case ModelKind::CandB8:      return "cand_b8";
        case ModelKind::CandB16:     return "cand_b16";
    }
    return "unknown";
}

struct ArgParser {
    int argc;
    char** argv;

    bool has_flag(const std::string& key) const {
        for (int i = 2; i < argc; ++i) {
            if (key == argv[i]) return true;
        }
        return false;
    }

    std::string get_str(const std::string& key, const std::string& def = "") const {
        for (int i = 2; i + 1 < argc; ++i) {
            if (key == argv[i]) return std::string(argv[i + 1]);
        }
        return def;
    }

    int get_int(const std::string& key, int def) const {
        const std::string v = get_str(key);
        return v.empty() ? def : std::atoi(v.c_str());
    }

    double get_double(const std::string& key, double def) const {
        const std::string v = get_str(key);
        return v.empty() ? def : std::atof(v.c_str());
    }

    uint64_t get_u64(const std::string& key, uint64_t def) const {
        const std::string v = get_str(key);
        return v.empty() ? def : std::strtoull(v.c_str(), nullptr, 10);
    }
};

template <typename Fn>
inline bool dispatch_eval(ModelKind mk, const std::string& weights_path, Fn&& fn) {
    using namespace p2c::eval;
    switch (mk) {
        case ModelKind::Null: {
            fn(NullEval{});
            return true;
        }
        case ModelKind::Mobility: {
            fn(MobilityEval{});
            return true;
        }
        case ModelKind::CandALinear:
        case ModelKind::CandAFull: {
            const bool nonlin = (mk == ModelKind::CandAFull);
            auto w = std::make_shared<FusedNTupleEval::Weights>();
            if (!weights_path.empty()) {
                bool file_nonlin = nonlin;
                if (!w->load_p2z(weights_path, &file_nonlin)) {
                    std::fprintf(stderr, "Error: failed to load Cand A .p2z from '%s'\n", weights_path.c_str());
                    return false;
                }
            }
            fn(FusedNTupleEval(w, nonlin));
            return true;
        }
        case ModelKind::CandAAuto: {
            bool file_nonlin = false;
            auto w = std::make_shared<FusedNTupleEval::Weights>();
            if (!weights_path.empty()) {
                if (!w->load_p2z(weights_path, &file_nonlin)) {
                    std::fprintf(stderr, "Error: failed to load Cand A .p2z from '%s'\n", weights_path.c_str());
                    return false;
                }
            }
            fn(FusedNTupleEval(w, file_nonlin));
            return true;
        }
        case ModelKind::CandB8: {
            auto w = std::make_shared<L2HybridEval<8>::Weights>();
            if (!weights_path.empty() && !w->load_p2z(weights_path)) {
                std::fprintf(stderr, "Error: failed to load Cand B(32->8) .p2z from '%s'\n", weights_path.c_str());
                return false;
            }
            fn(L2HybridEval<8>(w));
            return true;
        }
        case ModelKind::CandB16: {
            auto w = std::make_shared<L2HybridEval<16>::Weights>();
            if (!weights_path.empty() && !w->load_p2z(weights_path)) {
                std::fprintf(stderr, "Error: failed to load Cand B(32->16) .p2z from '%s'\n", weights_path.c_str());
                return false;
            }
            fn(L2HybridEval<16>(w));
            return true;
        }
    }
    return false;
}

inline int cmd_selfplay(const ArgParser& ap) {
    ModelKind mk = ModelKind::Null;
    const std::string model_str = ap.get_str("--model", "cand_b8");
    if (!parse_model_kind(model_str, mk)) {
        std::fprintf(stderr, "Unknown --model '%s'\n", model_str.c_str());
        return 1;
    }

    const std::string ring_path   = ap.get_str("--ring", "replay.ring");
    const uint64_t    ring_cap    = ap.get_u64("--ring-cap", 1000000ULL);
    const std::string weights     = ap.get_str("--weights", "");
    const std::string mpc_csv     = ap.get_str("--mpc-csv", "");

    p2c::train::MmapRingBuffer ring;
    if (!ring.open(ring_path, ring_cap, ap.has_flag("--truncate"))) {
        std::fprintf(stderr, "Error: cannot open ring buffer '%s'\n", ring_path.c_str());
        return 1;
    }

    p2c::search::MpcTable mpc;
    const p2c::search::MpcTable* mpc_ptr = nullptr;
    if (!mpc_csv.empty() && p2c::train::load_calibrated_mpc(mpc_csv, mpc)) {
        mpc_ptr = &mpc;
    }

    p2c::train::SelfPlayConfig cfg{};
    cfg.num_threads         = ap.get_int("--threads", 4);
    cfg.num_games           = ap.get_int("--games", 1000);
    cfg.tt_mb_per_thread    = static_cast<size_t>(ap.get_int("--tt-mb", 64));
    cfg.gen0_bootstrap      = ap.has_flag("--gen0");
    cfg.search_depth        = ap.get_int("--depth", 4);
    cfg.endgame_empties     = ap.get_int("--endgame", 12);
    cfg.mpc_enabled         = (mpc_ptr != nullptr);
    cfg.epsilon_greedy_prob = static_cast<float>(ap.get_double("--eps", 0.0));
    cfg.gen_id              = static_cast<uint16_t>(ap.get_int("--gen", 0));
    cfg.seed                = ap.get_u64("--seed", 0x5E1F91A7ULL);

    bool ok = dispatch_eval(mk, weights, [&](const auto& ev) {
        const auto st = p2c::train::run_selfplay(ev, mpc_ptr, ring, cfg);
        ring.sync();
        std::printf("SelfPlay[%s%s]: games=%llu samples=%llu (exact=%llu pass=%llu offpolicy=%llu) | "
                    "%.1f games/s, %.0f samples/s (%.2fs)\n",
                    model_kind_name(mk), cfg.gen0_bootstrap ? "/Gen0" : "",
                    static_cast<unsigned long long>(st.games_completed),
                    static_cast<unsigned long long>(st.samples_written),
                    static_cast<unsigned long long>(st.exact_samples),
                    static_cast<unsigned long long>(st.pass_samples),
                    static_cast<unsigned long long>(st.offpolicy_samples),
                    st.games_per_sec(), st.samples_per_sec(), st.elapsed_sec);
    });
    return ok ? 0 : 1;
}

template <typename TrainerT, typename SaveFn, typename LoadFn, typename GateFn>
inline int run_train_impl(TrainerT& tr, const ArgParser& ap,
                          SaveFn&& save_fp, LoadFn&& load_fp, GateFn&& gate_fn) {
    const std::string ring_path = ap.get_str("--ring", "replay.ring");
    const uint64_t    ring_cap  = ap.get_u64("--ring-cap", 1000000ULL);
    const std::string load_fp_p = ap.get_str("--load-fp", "");
    const std::string save_fp_p = ap.get_str("--save-fp", "weights.p2zfp");
    const std::string out_p2z   = ap.get_str("--export-p2z", "weights.p2z");

    p2c::train::MmapRingBuffer ring;
    if (!ring.open(ring_path, ring_cap, false) || ring.size() == 0) {
        std::fprintf(stderr, "Error: ring buffer '%s' missing or empty\n", ring_path.c_str());
        return 1;
    }

    if (!load_fp_p.empty() && !load_fp(tr, load_fp_p)) {
        std::fprintf(stderr, "Error: failed to load FP32 checkpoint '%s'\n", load_fp_p.c_str());
        return 1;
    }

    p2c::train::TrainConfig tcfg{};
    tcfg.batch_size        = ap.get_int("--batch", 1024);
    tcfg.num_threads       = ap.get_int("--threads", 4);
    tcfg.lr                = static_cast<float>(ap.get_double("--lr", 0.5));
    tcfg.lambda            = static_cast<float>(ap.get_double("--lambda", 0.5));
    tcfg.bellman_weight    = static_cast<float>(ap.get_double("--bellman", 0.05));
    tcfg.ply_smooth_lambda = static_cast<float>(ap.get_double("--smooth", 0.0));
    const int steps        = ap.get_int("--steps", 200);
    const double qat_frac  = ap.get_double("--qat-frac", 0.25);
    const uint64_t seed    = ap.get_u64("--seed", 0x7A411123ULL);
    const int val_n        = ap.get_int("--val-samples", 10000);
    const uint64_t win_sz  = ap.get_u64("--train-window", 0ULL);

    const double base_lr   = static_cast<double>(tcfg.lr);
    const int qat_start    = static_cast<int>(static_cast<double>(steps) * (1.0 - std::clamp(qat_frac, 0.0, 1.0)));
    p2c::train::BatchMetrics last_m{};
    const auto t0 = std::chrono::steady_clock::now();

    for (int s = 0; s < steps; ++s) {
        tcfg.qat_enabled = (s >= qat_start);
        tcfg.lr          = static_cast<float>(tcfg.qat_enabled ? (base_lr * 0.5) : base_lr);
        auto batch = p2c::train::detail::sample_batch_from_ring(ring, static_cast<size_t>(tcfg.batch_size),
                                                                seed + static_cast<uint64_t>(s) * 977ULL,
                                                                win_sz);
        last_m = tr.train_step(batch, tcfg);
    }
    const auto t1 = std::chrono::steady_clock::now();
    const double sec = std::chrono::duration<double>(t1 - t0).count();

    if (!save_fp(tr, save_fp_p)) {
        std::fprintf(stderr, "Error: failed to save checkpoint '%s'\n", save_fp_p.c_str());
        return 1;
    }

    auto val_items = p2c::train::detail::sample_batch_from_ring(ring, static_cast<size_t>(val_n), seed ^ 0xBEEFULL, win_sz);
    std::vector<p2c::train::TrainingSample> vals;
    vals.reserve(val_items.size());
    for (const auto& it : val_items) vals.push_back(it.sample);

    const auto rep = gate_fn(tr, vals, out_p2z);
    std::printf("Train: steps=%d (%d samples/s) | RMSE=%.3f discs MAE=%.3f Loss=%.3f | "
                "QuantGate[%s] FP32_RMS=%.4f FP32_Max=%.4f QAT_RMS=%.4f QAT_Max=%.4f\n",
                steps,
                static_cast<int>((static_cast<double>(steps) * tcfg.batch_size) / std::max(sec, 1e-6)),
                last_m.rmse_discs, last_m.mae_discs, last_m.total_loss,
                rep.passed ? "PASS" : "FAIL",
                rep.rms_err_discs, rep.max_err_discs, rep.qat_rms_discs, rep.qat_max_discs);
    return rep.passed ? 0 : 2;
}

inline int cmd_train(const ArgParser& ap) {
    ModelKind mk = ModelKind::CandB8;
    const std::string model_str = ap.get_str("--model", "cand_b8");
    if (!parse_model_kind(model_str, mk)) {
        std::fprintf(stderr, "Unknown --model '%s'\n", model_str.c_str());
        return 1;
    }

    const uint64_t init_seed = ap.get_u64("--seed", 0xB2026001ULL);
    if (mk == ModelKind::CandALinear || mk == ModelKind::CandAFull) {
        const bool nonlin = (mk == ModelKind::CandAFull);
        p2c::train::FusedNTupleTrainer tr(nonlin);
        if (nonlin) tr.init_phase2_nonlinear(init_seed, true);
        else        tr.init_phase0_zero();
        return run_train_impl(
            tr, ap,
            [](const p2c::train::FusedNTupleTrainer& t, const std::string& p) {
                return p2c::train::save_checkpoint_cand_a(t, p);
            },
            [](p2c::train::FusedNTupleTrainer& t, const std::string& p) {
                return p2c::train::load_checkpoint_cand_a(t, p);
            },
            [](const p2c::train::FusedNTupleTrainer& t, const auto& vals, const std::string& p2z) {
                return p2c::train::verify_quantization_gate_cand_a(t, vals, p2z, 3.0, 12.0);
            }
        );
    }
    if (mk == ModelKind::CandB8) {
        p2c::train::L2HybridTrainer<8> tr(init_seed);
        return run_train_impl(
            tr, ap,
            [](const p2c::train::L2HybridTrainer<8>& t, const std::string& p) {
                return p2c::train::save_checkpoint_cand_b(t, p);
            },
            [](p2c::train::L2HybridTrainer<8>& t, const std::string& p) {
                return p2c::train::load_checkpoint_cand_b(t, p);
            },
            [](const p2c::train::L2HybridTrainer<8>& t, const auto& vals, const std::string& p2z) {
                return p2c::train::verify_quantization_gate_cand_b(t, vals, p2z, 3.0, 12.0);
            }
        );
    }
    if (mk == ModelKind::CandB16) {
        p2c::train::L2HybridTrainer<16> tr(init_seed);
        return run_train_impl(
            tr, ap,
            [](const p2c::train::L2HybridTrainer<16>& t, const std::string& p) {
                return p2c::train::save_checkpoint_cand_b(t, p);
            },
            [](p2c::train::L2HybridTrainer<16>& t, const std::string& p) {
                return p2c::train::load_checkpoint_cand_b(t, p);
            },
            [](const p2c::train::L2HybridTrainer<16>& t, const auto& vals, const std::string& p2z) {
                return p2c::train::verify_quantization_gate_cand_b(t, vals, p2z, 3.0, 12.0);
            }
        );
    }
    std::fprintf(stderr, "Model '%s' is not trainable.\n", model_str.c_str());
    return 1;
}

inline int cmd_calibrate_mpc(const ArgParser& ap) {
    ModelKind mk = ModelKind::CandB8;
    const std::string model_str = ap.get_str("--model", "cand_b8");
    if (!parse_model_kind(model_str, mk)) return 1;

    const std::string weights   = ap.get_str("--weights", "");
    const std::string ring_path = ap.get_str("--ring", "replay.ring");
    const uint64_t    ring_cap  = ap.get_u64("--ring-cap", 1000000ULL);
    const std::string out_csv   = ap.get_str("--out", "mpc_cal.csv");

    std::vector<p2c::train::TrainingSample> pool;
    p2c::train::MmapRingBuffer ring;
    if (ring.open(ring_path, ring_cap, false) && ring.size() > 0) {
        pool = p2c::train::collect_calib_pool(ring, 50000);
    } else {
        // Fallback: generate XOT midgame rollouts for calibration
        auto ops = p2c::arena::generate_xot_openings(256, 0xC411B00ULL);
        for (const auto& op : ops) {
            p2c::Board b = op.board;
            int ply = op.ply;
            for (int step = 0; step < 36; ++step) {
                uint64_t m = p2c::bb::get_moves(b.P, b.O);
                if (!m) {
                    if (!p2c::bb::get_moves(b.O, b.P)) break;
                    b = p2c::apply_pass(b);
                    continue;
                }
                pool.push_back(p2c::train::TrainingSample{
                    b.P, b.O, 0, 0, static_cast<uint8_t>(ply), 0, 0, 0
                });
                const int sq = p2c::bb::ctz(m);
                b = p2c::apply_move(b, sq, p2c::bb::calc_flip(b.P, b.O, sq));
                ++ply;
            }
        }
    }

    p2c::train::MpcCalibConfig mcfg{};
    mcfg.max_depth          = ap.get_int("--max-depth", 8);
    mcfg.samples_per_bucket = ap.get_int("--samples-per-bucket", 128);
    mcfg.num_threads        = ap.get_int("--threads", 4);

    bool ok = dispatch_eval(mk, weights, [&](const auto& ev) {
        const auto cr = p2c::train::calibrate_mpc(ev, pool, out_csv, mcfg);
        std::printf("CalibrateMPC[%s]: saved=%d pairs_fitted=%d nodes=%llu (%.2fs) -> %s\n",
                    model_kind_name(mk), cr.saved ? 1 : 0, cr.pairs_fitted,
                    static_cast<unsigned long long>(cr.nodes), cr.elapsed_sec, out_csv.c_str());
    });
    return ok ? 0 : 1;
}

inline int cmd_arena(const ArgParser& ap) {
    ModelKind mk_cand = ModelKind::CandB8;
    ModelKind mk_base = ModelKind::Null;
    if (!parse_model_kind(ap.get_str("--cand-model", "cand_b8"), mk_cand)) return 1;
    if (!parse_model_kind(ap.get_str("--base-model", "null"), mk_base)) return 1;

    const std::string cand_w     = ap.get_str("--cand-weights", "");
    const std::string base_w     = ap.get_str("--base-weights", "");
    const std::string xot_p      = ap.get_str("--xot", "data/xot_openings.txt");
    const std::string mpc_shared = ap.get_str("--mpc-csv", "");
    const std::string cand_mpc_p = ap.get_str("--cand-mpc-csv", mpc_shared);
    const std::string base_mpc_p = ap.get_str("--base-mpc-csv", mpc_shared);

    auto openings = p2c::arena::load_xot_openings(xot_p);
    if (openings.empty()) {
        openings = p2c::arena::generate_xot_openings(300);
    }

    p2c::search::MpcTable cand_mpc, base_mpc;
    const p2c::search::MpcTable* cand_mpc_ptr = nullptr;
    const p2c::search::MpcTable* base_mpc_ptr = nullptr;
    if (!cand_mpc_p.empty()) {
        if (!p2c::train::load_calibrated_mpc(cand_mpc_p, cand_mpc)) {
            std::fprintf(stderr, "Error: failed to load candidate MPC CSV '%s'\n", cand_mpc_p.c_str());
            return 1;
        }
        cand_mpc_ptr = &cand_mpc;
    }
    if (!base_mpc_p.empty()) {
        if (!p2c::train::load_calibrated_mpc(base_mpc_p, base_mpc)) {
            std::fprintf(stderr, "Error: failed to load baseline MPC CSV '%s'\n", base_mpc_p.c_str());
            return 1;
        }
        base_mpc_ptr = &base_mpc;
    }

    p2c::arena::ArenaConfig cfg{};
    cfg.depth           = ap.get_int("--depth", 4);
    cfg.time_limit_ms   = ap.get_int("--time-ms", 0);
    cfg.endgame_empties = ap.get_int("--endgame", 12);
    cfg.num_threads     = ap.get_int("--threads", 4);
    cfg.tt_mb           = static_cast<size_t>(ap.get_int("--tt-mb", 32));
    cfg.smp             = ap.has_flag("--smp");
    cfg.mpc_enabled     = (cand_mpc_ptr != nullptr || base_mpc_ptr != nullptr);
    cfg.sprt.elo0       = ap.get_double("--elo0", 0.0);
    cfg.sprt.elo1       = ap.get_double("--elo1", 15.0);
    cfg.sprt.max_games  = ap.get_int("--max-games", 600);

    bool ok2 = false;
    bool ok = dispatch_eval(mk_cand, cand_w, [&](const auto& c_ev) {
        ok2 = dispatch_eval(mk_base, base_w, [&](const auto& b_ev) {
            const auto res = p2c::arena::run_xot_arena(c_ev, cand_mpc_ptr, b_ev, base_mpc_ptr, openings, cfg);
            std::printf("%s (%.2fs, %llu nodes)\n",
                        res.sprt.format_summary().c_str(), res.elapsed_sec,
                        static_cast<unsigned long long>(res.total_nodes));
        });
    });
    return (ok && ok2) ? 0 : 1;
}

inline int cmd_bench_edax(const ArgParser& ap) {
    ModelKind mk = ModelKind::CandB8;
    if (!parse_model_kind(ap.get_str("--model", "cand_b8"), mk)) return 1;
    const std::string weights = ap.get_str("--weights", "");
    const std::string xot_p   = ap.get_str("--xot", "data/xot_openings.txt");
    const std::string mpc_p   = ap.get_str("--mpc-csv", "");

    auto openings = p2c::arena::load_xot_openings(xot_p);
    if (openings.empty()) openings = p2c::arena::generate_xot_openings(300);

    p2c::search::MpcTable mpc;
    const p2c::search::MpcTable* mpc_ptr = nullptr;
    if (!mpc_p.empty() && p2c::train::load_calibrated_mpc(mpc_p, mpc)) {
        mpc_ptr = &mpc;
    }

    p2c::arena::EdaxBenchConfig cfg{};
    cfg.edax_bin        = ap.get_str("--edax-bin", "/home/ubuntu/edax-reversi/bin/lEdax-armv8.2-a");
    cfg.eval_file       = ap.get_str("--edax-eval", "");
    cfg.edax_level      = ap.get_int("--edax-level", 1);
    cfg.num_pairs       = ap.get_int("--pairs", 100);
    cfg.engine_depth    = ap.get_int("--depth", 4);
    cfg.engine_time_ms  = ap.get_int("--time-ms", 0);
    cfg.endgame_empties = ap.get_int("--endgame", 12);
    cfg.num_threads     = ap.get_int("--threads", 4);
    cfg.tt_mb           = static_cast<size_t>(ap.get_int("--tt-mb", 32));
    cfg.mpc_enabled     = (mpc_ptr != nullptr);
    cfg.log_csv         = ap.get_str("--log", "");
    cfg.gen_id          = static_cast<uint32_t>(ap.get_int("--gen", 0));
    cfg.model_name      = model_kind_name(mk);

    if (!p2c::arena::EdaxProcess::is_available(cfg.edax_bin)) {
        std::fprintf(stderr, "Error: Edax binary not executable at '%s'\n", cfg.edax_bin.c_str());
        return 1;
    }

    bool ok = dispatch_eval(mk, weights, [&](const auto& ev) {
        const auto res = p2c::arena::run_edax_benchmark(ev, mpc_ptr, openings, cfg);
        std::printf("EdaxBench[-l %d, book=off]: Games=%d W=%d D=%d L=%d | WR=%.2f%% AvgDiff=%+.2f Elo=%.1f +/-%.1f (%.2fs)\n",
                    cfg.edax_level, res.games, res.wins, res.draws, res.losses,
                    res.win_rate * 100.0, res.avg_disc_diff, res.elo, res.elo_ci95, res.elapsed_sec);
    });
    return ok ? 0 : 1;
}

template <typename EvalT>
inline EvalT make_evolve_eval(const std::shared_ptr<typename EvalT::Weights>& w, bool eval_nonlin) {
    if constexpr (std::is_same_v<EvalT, p2c::eval::FusedNTupleEval>) {
        return EvalT(w, eval_nonlin);
    } else {
        (void)eval_nonlin;
        return EvalT(w);
    }
}

template <typename EvalT>
inline EvalT load_evolve_eval(const std::string& p2z_path, bool default_nonlin,
                              bool auto_from_file, bool& loaded_ok) {
    auto w = std::make_shared<typename EvalT::Weights>();
    bool use_nl = default_nonlin;
    loaded_ok = false;
    if (!p2z_path.empty() && fs::exists(p2z_path)) {
        if constexpr (std::is_same_v<EvalT, p2c::eval::FusedNTupleEval>) {
            bool file_nl = default_nonlin;
            loaded_ok = w->load_p2z(p2z_path, &file_nl);
            if (loaded_ok && auto_from_file) use_nl = file_nl;
        } else {
            loaded_ok = w->load_p2z(p2z_path);
        }
    }
    return make_evolve_eval<EvalT>(w, use_nl);
}

template <typename TrainerT, typename EvalT, typename SaveFpFn, typename LoadFpFn, typename GateFn>
inline int run_evolve_loop(const ArgParser& ap, TrainerT& tr,
                           SaveFpFn&& save_fp, LoadFpFn&& load_fp, GateFn&& gate_fn,
                           const std::string& model_name, bool eval_nonlin = true,
                           bool auto_phase2_nonlin = false, uint64_t init_seed = 0xE7017E00ULL) {
    const std::string workdir      = ap.get_str("--workdir", "runs/evolve");
    const int         max_gens     = ap.get_int("--max-gens", 5);
    const double      max_seconds  = ap.get_double("--max-seconds", 0.0);
    const int         games_gen    = ap.get_int("--games-per-gen", 1000);
    const int         train_st     = ap.get_int("--train-steps", 400);
    const int         batch_sz     = ap.get_int("--batch", 1024);
    const int         sprt_games   = ap.get_int("--sprt-games", 600);
    const int         nthreads     = ap.get_int("--threads", 4);
    const uint64_t    ring_cap     = ap.get_u64("--ring-cap", 2000000ULL);
    const uint64_t    train_window = ap.get_u64("--train-window", 600000ULL);
    const int         p3_endgame   = ap.get_int("--p3-endgame", 14);
    const std::string xot_p        = ap.get_str("--xot", "data/xot_openings.txt");
    const std::string edax_bin     = ap.get_str("--edax-bin", "");
    const int         edax_pairs   = ap.get_int("--edax-pairs", 100);
    const double      base_lr      = ap.get_double("--lr", 0.5);
    const float       ply_smooth   = static_cast<float>(ap.get_double("--smooth", 0.0));

    fs::create_directories(workdir);
    auto openings = p2c::arena::load_xot_openings(xot_p);
    if (openings.empty()) openings = p2c::arena::generate_xot_openings(300);

    const std::string ring_path   = workdir + "/replay.ring";
    const std::string state_path  = workdir + "/state.txt";
    const std::string mpc_path    = workdir + "/mpc_cal.csv";
    const std::string champ_p2z   = workdir + "/champion.p2z";
    const std::string cand_p2z    = workdir + "/candidate.p2z";
    const std::string champ_fp    = workdir + "/champion.p2zfp";
    const std::string cand_fp     = workdir + "/candidate.p2zfp";
    const std::string evo_csv     = workdir + "/evolution_log.csv";

    p2c::train::MmapRingBuffer ring;
    if (!ring.open(ring_path, ring_cap, false)) {
        std::fprintf(stderr, "Error: cannot open ring '%s'\n", ring_path.c_str());
        return 1;
    }

    int start_gen = 0;
    int champ_gen = 0;
    int edax_lvl  = 1;
    bool cur_nonlin = eval_nonlin;
    {
        std::ifstream ifs(state_path);
        int nl_flag = cur_nonlin ? 1 : 0;
        if (ifs && (ifs >> start_gen >> champ_gen >> edax_lvl)) {
            if (ifs >> nl_flag) cur_nonlin = (nl_flag != 0);
            if (fs::exists(champ_fp)) {
                (void)load_fp(tr, champ_fp);
            }
            if constexpr (std::is_same_v<TrainerT, p2c::train::FusedNTupleTrainer>) {
                cur_nonlin = tr.use_nonlinear();
            }
            std::printf("Resuming evolve in '%s' at gen=%d champ_gen=%d edax_lvl=%d nonlin=%d (ring=%llu)\n",
                        workdir.c_str(), start_gen, champ_gen, edax_lvl, cur_nonlin ? 1 : 0,
                        static_cast<unsigned long long>(ring.size()));
        }
    }

    p2c::search::MpcTable mpc_tbl;
    bool has_mpc = fs::exists(mpc_path) && p2c::train::load_calibrated_mpc(mpc_path, mpc_tbl);
    const auto evolve_t0 = std::chrono::steady_clock::now();

    for (int gen = start_gen; gen < max_gens; ++gen) {
        // 4-stage automatic curriculum schedule
        int phase = 0;
        int sp_depth = 4;
        int eg_empties = 12;
        float lambda = 0.0f;
        int cur_sprt_max = sprt_games;
        if (gen >= 12) {
            phase = 3; sp_depth = 8; eg_empties = p3_endgame; lambda = 0.70f;
            cur_sprt_max = std::max(sprt_games, 1000);
        } else if (gen >= 6) {
            phase = 2; sp_depth = 6; eg_empties = 14; lambda = 0.55f;
        } else if (gen >= 2) {
            phase = 1; sp_depth = 6; eg_empties = 14; lambda = 0.35f;
        }
        const double lr_mult = (phase == 0) ? 1.0 : (phase == 1) ? 0.7 : (phase == 2) ? 0.4 : 0.2;
        const double phase_lr = base_lr * lr_mult;

        // Load champion weights for self-play
        bool champ_exists = false;
        EvalT champ_ev = load_evolve_eval<EvalT>(champ_p2z, cur_nonlin, auto_phase2_nonlin, champ_exists);

        p2c::train::SelfPlayConfig sp_cfg{};
        sp_cfg.num_threads     = nthreads;
        sp_cfg.num_games       = games_gen;
        sp_cfg.tt_mb_per_thread = 64;
        sp_cfg.gen0_bootstrap  = (gen == 0 && ring.size() == 0);
        sp_cfg.search_depth    = sp_depth;
        sp_cfg.endgame_empties = eg_empties;
        sp_cfg.mpc_enabled     = (phase >= 1 && has_mpc);
        sp_cfg.gen_id          = static_cast<uint16_t>(gen);
        sp_cfg.seed            = 0x5E1F0000ULL + static_cast<uint64_t>(gen) * 1337ULL;

        const auto sp_st = p2c::train::run_selfplay(champ_ev, sp_cfg.mpc_enabled ? &mpc_tbl : nullptr, ring, sp_cfg);
        ring.set_current_gen(static_cast<uint32_t>(gen));
        ring.sync();

        if (phase >= 1 && champ_exists) {
            auto pool = p2c::train::collect_calib_pool(ring, 40000, 0xC4100ULL + gen);
            p2c::train::MpcCalibConfig mc{};
            mc.max_depth = std::min(sp_depth, 10);
            mc.samples_per_bucket = 64;
            mc.num_threads = nthreads;
            const auto cr = p2c::train::calibrate_mpc(champ_ev, pool, mpc_path, mc, &mpc_tbl);
            has_mpc = cr.saved;
        }

        // Train candidate from current champion FP32 weights
        bool merged_phase2_this_gen = false;
        if constexpr (std::is_same_v<TrainerT, p2c::train::FusedNTupleTrainer>) {
            if (auto_phase2_nonlin && phase >= 2 && !tr.use_nonlinear()) {
                tr.init_phase2_nonlinear(init_seed ^ (0x94A5E2ULL + static_cast<uint64_t>(gen)), false);
                tr.set_use_nonlinear(true);
                cur_nonlin = true;
                merged_phase2_this_gen = true;
                std::printf("[Gen %d | %s] Phase 2 reached: merged linear weights into Zero-Init Nonlinear SDOT (2x train steps=%d)\n",
                            gen, model_name.c_str(), train_st * 2);
            }
        } else {
            (void)auto_phase2_nonlin;
            (void)init_seed;
        }

        const int gen_train_st = merged_phase2_this_gen ? (train_st * 2) : train_st;
        p2c::train::TrainConfig tcfg{};
        tcfg.batch_size        = batch_sz;
        tcfg.num_threads       = nthreads;
        tcfg.lr                = static_cast<float>(phase_lr);
        tcfg.lambda            = lambda;
        tcfg.bellman_weight    = (gen >= 1) ? 0.05f : 0.0f;
        tcfg.ply_smooth_lambda = ply_smooth;

        p2c::train::BatchMetrics last_m{};
        const int qat_start = (gen_train_st * 3) / 4;
        for (int s = 0; s < gen_train_st; ++s) {
            tcfg.qat_enabled = (s >= qat_start);
            tcfg.lr          = static_cast<float>(tcfg.qat_enabled ? (phase_lr * 0.5) : phase_lr);
            auto batch = p2c::train::detail::sample_batch_from_ring(
                ring, static_cast<size_t>(batch_sz), 0xA1B200ULL + static_cast<uint64_t>(gen * 10000 + s),
                train_window
            );
            last_m = tr.train_step(batch, tcfg);
        }

        (void)save_fp(tr, cand_fp);
        auto val_items = p2c::train::detail::sample_batch_from_ring(ring, 5000, 0x9999ULL + gen, train_window);
        std::vector<p2c::train::TrainingSample> vals;
        vals.reserve(val_items.size());
        for (const auto& it : val_items) vals.push_back(it.sample);
        const auto qrep = gate_fn(tr, vals, cand_p2z);

        bool promoted = false;
        double sprt_elo = 0.0;
        std::string sprt_str = "INIT";
        if (qrep.passed) {
            if (!champ_exists) {
                promoted = true;
                sprt_str = "BOOT_PROMOTE";
            } else {
                bool cand_ok = false;
                EvalT cand_ev = load_evolve_eval<EvalT>(cand_p2z, cur_nonlin, auto_phase2_nonlin, cand_ok);

                p2c::arena::ArenaConfig acfg{};
                acfg.depth           = sp_depth;
                acfg.endgame_empties = eg_empties;
                acfg.num_threads     = nthreads;
                acfg.tt_mb           = 32;
                acfg.mpc_enabled     = (phase >= 1 && has_mpc);
                acfg.sprt.max_games  = cur_sprt_max;
                const auto ar = p2c::arena::run_xot_arena(
                    cand_ev, acfg.mpc_enabled ? &mpc_tbl : nullptr,
                    champ_ev, acfg.mpc_enabled ? &mpc_tbl : nullptr,
                    openings, acfg
                );
                sprt_elo = ar.sprt.elo();
                sprt_str = p2c::arena::PentanomialSprt::state_str(ar.final_state);
                promoted = (ar.final_state == p2c::arena::SprtState::ACCEPT);
            }
        } else {
            sprt_str = "QUANT_FAIL";
            std::printf("[Gen %d | %s] QUANT_FAIL: n=%zu FP32_RMS=%.4f FP32_Max=%.4f | QAT_RMS=%.4f QAT_Max=%.4f\n",
                        gen, model_name.c_str(), qrep.num_positions,
                        qrep.rms_err_discs, qrep.max_err_discs,
                        qrep.qat_rms_discs, qrep.qat_max_discs);
        }

        if (promoted) {
            fs::copy_file(cand_p2z, champ_p2z, fs::copy_options::overwrite_existing);
            fs::copy_file(cand_fp,  champ_fp,  fs::copy_options::overwrite_existing);
            champ_gen = gen + 1;
        } else if (fs::exists(champ_fp)) {
            (void)load_fp(tr, champ_fp);
        }
        if constexpr (std::is_same_v<TrainerT, p2c::train::FusedNTupleTrainer>) {
            cur_nonlin = tr.use_nonlinear();
        }

        const int tested_edax_lvl = edax_lvl;
        double edax_wr = -1.0;
        if (p2c::arena::EdaxProcess::is_available(edax_bin)) {
            bool cw_ok = false;
            EvalT cur_champ = load_evolve_eval<EvalT>(champ_p2z, cur_nonlin, auto_phase2_nonlin, cw_ok);
            if (cw_ok) {
                p2c::arena::EdaxBenchConfig ec{};
                ec.edax_bin        = edax_bin;
                ec.edax_level      = tested_edax_lvl;
                ec.num_pairs       = edax_pairs;
                ec.engine_depth    = sp_depth;
                ec.endgame_empties = eg_empties;
                ec.num_threads     = nthreads;
                ec.mpc_enabled     = (phase >= 1 && has_mpc);
                ec.gen_id          = static_cast<uint32_t>(gen + 1);
                ec.model_name      = model_name;
                const auto er = p2c::arena::run_edax_benchmark(cur_champ, ec.mpc_enabled ? &mpc_tbl : nullptr, openings, ec);
                if (er.available) {
                    edax_wr = er.win_rate;
                    if (edax_wr >= 0.70) {
                        if (edax_lvl == 1) edax_lvl = 5;
                        else if (edax_lvl == 5) edax_lvl = 10;
                        else if (edax_lvl == 10) edax_lvl = 15;
                    }
                }
            }
        }

        {
            std::ofstream st_ofs(state_path);
            st_ofs << (gen + 1) << ' ' << champ_gen << ' ' << edax_lvl << ' ' << (cur_nonlin ? 1 : 0) << '\n';
        }
        {
            bool need_hdr = !fs::exists(evo_csv);
            std::ofstream lofs(evo_csv, std::ios::app);
            if (need_hdr) {
                lofs << "gen,phase,depth,samples_total,rmse_discs,qat_rms,sprt,sprt_elo,promoted,champ_gen,edax_lvl,edax_wr\n";
            }
            lofs << gen << ',' << phase << ',' << sp_depth << ',' << ring.size() << ','
                 << last_m.rmse_discs << ',' << qrep.qat_rms_discs << ','
                 << sprt_str << ',' << sprt_elo << ',' << (promoted ? 1 : 0) << ','
                 << champ_gen << ',' << tested_edax_lvl << ',' << edax_wr << '\n';
        }

        if (edax_wr >= 0.0) {
            std::printf("[Gen %d | %s | Phase %d d=%d lr=%.3f] selfplay=%llu games (%.0f samp/s) | RMSE=%.3f | %s (Elo=%.1f) | champ=%d | Edax[Lv.%d WR=%.1f%%]\n",
                        gen, model_name.c_str(), phase, sp_depth, phase_lr,
                        static_cast<unsigned long long>(sp_st.games_completed), sp_st.samples_per_sec(),
                        last_m.rmse_discs, sprt_str.c_str(), sprt_elo, champ_gen,
                        tested_edax_lvl, edax_wr * 100.0);
        } else {
            std::printf("[Gen %d | %s | Phase %d d=%d lr=%.3f] selfplay=%llu games (%.0f samp/s) | RMSE=%.3f | %s (Elo=%.1f) | champ=%d\n",
                        gen, model_name.c_str(), phase, sp_depth, phase_lr,
                        static_cast<unsigned long long>(sp_st.games_completed), sp_st.samples_per_sec(),
                        last_m.rmse_discs, sprt_str.c_str(), sprt_elo, champ_gen);
        }
        std::fflush(stdout);

        const double elapsed_wall = std::chrono::duration<double>(std::chrono::steady_clock::now() - evolve_t0).count();
        if (max_seconds > 0.0 && elapsed_wall >= max_seconds) {
            std::printf("Stopped evolve after gen %d: wall-clock limit %.1fs reached (elapsed=%.1fs)\n",
                        gen, max_seconds, elapsed_wall);
            std::fflush(stdout);
            break;
        }
    }
    return 0;
}

inline int cmd_evolve(const ArgParser& ap) {
    ModelKind mk = ModelKind::CandB8;
    const std::string model_str = ap.get_str("--model", "cand_b8");
    if (!parse_model_kind(model_str, mk)) return 1;
    const uint64_t seed = ap.get_u64("--seed", 0xE7017E00ULL);

    if (mk == ModelKind::CandB8) {
        p2c::train::L2HybridTrainer<8> tr(seed);
        return run_evolve_loop<p2c::train::L2HybridTrainer<8>, p2c::eval::L2HybridEval<8>>(
            ap, tr,
            [](const auto& t, const std::string& p) { return p2c::train::save_checkpoint_cand_b(t, p); },
            [](auto& t, const std::string& p) { return p2c::train::load_checkpoint_cand_b(t, p); },
            [](const auto& t, const auto& v, const std::string& p) {
                return p2c::train::verify_quantization_gate_cand_b(t, v, p, 3.0, 12.0);
            },
            model_str, true, false, seed
        );
    }
    if (mk == ModelKind::CandB16) {
        p2c::train::L2HybridTrainer<16> tr(seed);
        return run_evolve_loop<p2c::train::L2HybridTrainer<16>, p2c::eval::L2HybridEval<16>>(
            ap, tr,
            [](const auto& t, const std::string& p) { return p2c::train::save_checkpoint_cand_b(t, p); },
            [](auto& t, const std::string& p) { return p2c::train::load_checkpoint_cand_b(t, p); },
            [](const auto& t, const auto& v, const std::string& p) {
                return p2c::train::verify_quantization_gate_cand_b(t, v, p, 3.0, 12.0);
            },
            model_str, true, false, seed
        );
    }
    if (mk == ModelKind::CandAFull || mk == ModelKind::CandALinear || mk == ModelKind::CandAAuto) {
        const bool is_auto = (mk == ModelKind::CandAAuto);
        const bool nonlin  = (mk == ModelKind::CandAFull);
        p2c::train::FusedNTupleTrainer tr(nonlin);
        if (nonlin) tr.init_phase2_nonlinear(seed, true);
        else        tr.init_phase0_zero();
        return run_evolve_loop<p2c::train::FusedNTupleTrainer, p2c::eval::FusedNTupleEval>(
            ap, tr,
            [](const auto& t, const std::string& p) { return p2c::train::save_checkpoint_cand_a(t, p); },
            [](auto& t, const std::string& p) { return p2c::train::load_checkpoint_cand_a(t, p); },
            [](const auto& t, const auto& v, const std::string& p) {
                return p2c::train::verify_quantization_gate_cand_a(t, v, p, 3.0, 12.0);
            },
            model_str, nonlin, is_auto, seed
        );
    }
    std::fprintf(stderr, "Model '%s' is not supported for evolve.\n", model_str.c_str());
    return 1;
}

inline void print_usage() {
    std::printf(
        "P2C-Zero (C++17 x ARM64 NEON/SDOT Othello Engine)\n"
        "Usage: p2c_zero <subcommand> [options]\n\n"
        "Subcommands:\n"
        "  selfplay       Run 4-core independent self-play into mmap ring buffer\n"
        "  train          Train FP32 master weights, run QAT, save .p2zfp & verify .p2z gate (--train-window)\n"
        "  calibrate-mpc  Calibrate eg_d2 MPC linear regression table to CSV\n"
        "  arena          Play paired XOT Pentanomial SPRT match (--cand-mpc-csv / --base-mpc-csv)\n"
        "  bench-edax     Play fixed-depth XOT benchmark against Edax 4.6/4.7 (-book-usage off)\n"
        "  evolve         Run 4-stage curriculum loop (--model cand_a_auto|cand_b8, --max-seconds, --smooth, --train-window, --p3-endgame)\n"
    );
}

} // namespace

int main(int argc, char** argv) {
    if (argc < 2 || std::strcmp(argv[1], "--help") == 0 || std::strcmp(argv[1], "-h") == 0) {
        print_usage();
        return (argc < 2) ? 1 : 0;
    }

    const ArgParser ap{argc, argv};
    const std::string sub = argv[1];
    if (sub == "selfplay")      return cmd_selfplay(ap);
    if (sub == "train")         return cmd_train(ap);
    if (sub == "calibrate-mpc") return cmd_calibrate_mpc(ap);
    if (sub == "arena")         return cmd_arena(ap);
    if (sub == "bench-edax")    return cmd_bench_edax(ap);
    if (sub == "evolve")        return cmd_evolve(ap);

    std::fprintf(stderr, "Unknown subcommand '%s'\n", sub.c_str());
    print_usage();
    return 1;
}
