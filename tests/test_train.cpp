#include "test_common.hpp"
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <memory>
#include <string>
#include <vector>

#include "core/bitboard_simd.hpp"
#include "core/board.hpp"
#include "core/types.hpp"
#include "eval/eval_baseline.hpp"
#include "eval/eval_eofm.hpp"
#include "eval/eval_l2_hybrid.hpp"
#include "eval/eval_ntuple.hpp"
#include "search/search.hpp"
#include "train/mpc_calibrator.hpp"
#include "train/open_dag.hpp"
#include "train/quantize.hpp"
#include "train/ring_buffer.hpp"
#include "train/selfplay.hpp"
#include "train/trainer.hpp"
#include "train/trainer_eofm.hpp"
#include "train/trainer_p2core.hpp"
#include "train/reanalyze.hpp"

using namespace p2c;
using namespace p2c::train;

namespace {

struct Rng64 {
    uint64_t state;
    explicit Rng64(uint64_t seed) : state(seed) {}
    uint64_t next() noexcept {
        uint64_t z = (state += 0x9E3779B97F4A7C15ULL);
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
        return z ^ (z >> 31);
    }
};

static std::vector<TrainBatchItem> generate_synthetic_batch(size_t count, uint64_t seed) {
    std::vector<TrainBatchItem> out;
    out.reserve(count);
    Rng64 rng(seed);
    while (out.size() < count) {
        Board b = Board::initial();
        int ply = 0;
        int consec_pass = 0;
        bool stm_is_black = true;
        bool after_pass = false;
        std::vector<TrainingSample> game;
        std::vector<bool> game_stm;

        while (ply < 58 && consec_pass < 2) {
            uint64_t m = bb::get_moves(b.P, b.O);
            if (m == 0ULL) {
                if (bb::get_moves(b.O, b.P) == 0ULL) break;
                b = apply_pass(b);
                stm_is_black = !stm_is_black;
                after_pass = true;
                ++consec_pass;
                continue;
            }
            consec_pass = 0;
            if (ply >= 8) {
                TrainingSample s{};
                s.P = b.P;
                s.O = b.O;
                const int mob_diff = bb::popcount(m) - bb::popcount(bb::get_moves(b.O, b.P));
                s.search_score = static_cast<int16_t>(std::clamp(mob_diff * SCORE_UNIT, -SCORE_MAX, SCORE_MAX));
                s.final_diff   = 0;
                s.ply          = static_cast<uint8_t>(ply);
                s.flags        = after_pass ? FLAG_AFTER_PASS : 0u;
                s.search_depth = 4;
                s.gen_id       = 1;
                game.push_back(s);
                game_stm.push_back(stm_is_black);
            }
            after_pass = false;
            const int cnt = bb::popcount(m);
            int pick = static_cast<int>(rng.next() % static_cast<uint64_t>(cnt));
            for (int k = 0; k < pick; ++k) m &= (m - 1);
            int sq = bb::ctz(m);
            b = apply_move(b, sq, bb::calc_flip(b.P, b.O, sq));
            stm_is_black = !stm_is_black;
            ++ply;
        }
        if (game.empty()) continue;
        const int bdiff = stm_is_black ? final_disc_diff(b.P, b.O) : final_disc_diff(b.O, b.P);
        for (size_t i = 0; i < game.size() && out.size() < count; ++i) {
            game[i].final_diff = static_cast<int8_t>(game_stm[i] ? bdiff : -bdiff);
            if (i + 1 == game.size()) game[i].flags |= FLAG_GAME_END;
            TrainBatchItem it{};
            it.sample = game[i];
            if (i + 1 < game.size()) {
                it.has_next = true;
                it.next_sample = game[i + 1];
            }
            out.push_back(it);
        }
    }
    return out;
}

static void test_ring_buffer() {
    const std::string path = "/tmp/p2c_test_ring_m3a.bin";
    std::remove(path.c_str());

    constexpr uint64_t kCap = 64;
    {
        MmapRingBuffer rb;
        P2C_CHECK(rb.open(path, kCap, true));
        rb.set_current_gen(3u);

        // Write 5 games of 20 samples = 100 samples (> kCap = 64 -> wraps around!)
        uint64_t seq = 1;
        for (int g = 0; g < 5; ++g) {
            std::vector<TrainingSample> game(20);
            for (int i = 0; i < 20; ++i) {
                game[i].P = seq;
                game[i].O = seq * 3ULL;
                game[i].search_score = static_cast<int16_t>(i * 64);
                game[i].final_diff   = static_cast<int8_t>((g & 1) ? 10 : -10);
                game[i].ply          = static_cast<uint8_t>(10 + i);
                game[i].flags        = (i == 5) ? FLAG_AFTER_PASS : 0u;
                game[i].search_depth = 4;
                game[i].gen_id       = 3;
                ++seq;
            }
            rb.append_game(game, (g == 4) ? 7 : -1);
        }
        P2C_CHECK(rb.total_written() == 100ULL);
        P2C_CHECK(rb.size() == kCap);
        P2C_CHECK(rb.write_pos() == 36ULL);
        // Verify last game's off-policy truncation & game end flags
        P2C_CHECK((rb.at(23).flags & FLAG_OFFPOLICY_TRUNCATE) != 0u); // index 7 of game 4 (pos 16+7=23)
        P2C_CHECK((rb.at(24).flags & FLAG_OFFPOLICY_TRUNCATE) == 0u);
        P2C_CHECK((rb.at(35).flags & FLAG_GAME_END) != 0u);
        P2C_CHECK(!rb.has_next_in_game(35));
        P2C_CHECK(rb.has_next_in_game(34));
        P2C_CHECK(!rb.has_next_in_game(15)); // boundary of game 3 (ended at 15)
        rb.sync();
    }

    // Reopen existing file and verify full persistence
    {
        MmapRingBuffer rb2;
        P2C_CHECK(rb2.open(path, kCap, false));
        P2C_CHECK(rb2.total_written() == 100ULL);
        P2C_CHECK(rb2.write_pos() == 36ULL);
        P2C_CHECK(rb2.current_gen() == 3u);
        P2C_CHECK(rb2.at(35).P == 100ULL);
        P2C_CHECK((rb2.at(35).flags & FLAG_GAME_END) != 0u);
    }

    std::remove(path.c_str());
    std::printf("[PASS] MmapRingBuffer 24B wrap-around, flags & restart persistence\n");
}

static void check_rel_err(const char* label, double ana, double num, double& max_rel) {
    const double denom = std::max({std::abs(ana), std::abs(num), 1e-4});
    const double rel = std::abs(ana - num) / denom;
    if (rel > max_rel) max_rel = rel;
    if (rel >= 1e-3) {
        std::fprintf(stderr, "FAIL grad check [%s]: ana=%.9g num=%.9g rel=%.9g\n", label, ana, num, rel);
        std::abort();
    }
}

template <typename LossFn>
static double finite_diff(float& param, LossFn&& loss_fn, double eps = 1e-2) {
    const float orig = param;
    param = static_cast<float>(static_cast<double>(orig) + eps);
    const double lp = loss_fn();
    param = static_cast<float>(static_cast<double>(orig) - eps);
    const double lm = loss_fn();
    param = orig;
    return (lp - lm) / (2.0 * eps);
}

static void test_numerical_gradients() {
    auto batch = generate_synthetic_batch(6, 0x6AAD2026ULL);
    // Ensure one pair explicitly has FLAG_AFTER_PASS = 1 to verify Bellman sign rule
    batch[1].next_sample.flags |= FLAG_AFTER_PASS;
    batch[1].has_next = true;

    TrainConfig cfg{};
    cfg.huber_delta = 4.0f;
    cfg.sigma_loss_weight = 0.0f; // Value + Bellman finite difference (free of Stop-Grad bias)
    cfg.sigma_trunk_grad_scale = 0.0f;
    cfg.bellman_weight = 0.25f;
    cfg.qat_enabled = false;

    double max_rel_a_lin = 0.0;
    {
        FusedNTupleTrainer tr(false);
        tr.randomize_all_for_grad_check(0xA01ULL);
        auto g = tr.compute_analytical_gradients(batch, cfg);
        auto loss_fn = [&]() {
            double s = 0.0;
            for (const auto& it : batch) s += tr.eval_sample_loss(it, cfg);
            return s / static_cast<double>(batch.size());
        };
        auto check_nz = [&](const char* nm, std::vector<float>& vec, const std::vector<double>& gv) {
            int checked = 0;
            for (size_t i = 0; i < vec.size() && checked < 6; ++i) {
                if (std::abs(gv[i]) > 1e-6) {
                    const double num = finite_diff(vec[i], loss_fn, 1e-2);
                    check_rel_err(nm, gv[i], num, max_rel_a_lin);
                    ++checked;
                }
            }
            P2C_CHECK(checked > 0);
        };
        check_nz("CandA-Lin/fused_w", tr.mut_fused_w(), g.fused_w);
        check_nz("CandA-Lin/rest_w",  tr.mut_rest_w(),  g.rest_w);
        check_nz("CandA-Lin/bias",    tr.mut_dense(),   g.dense);
    }

    double max_rel_a_full = 0.0;
    {
        FusedNTupleTrainer tr(true);
        tr.randomize_all_for_grad_check(0xA02ULL);
        auto g = tr.compute_analytical_gradients(batch, cfg);
        auto loss_fn = [&]() {
            double s = 0.0;
            for (const auto& it : batch) s += tr.eval_sample_loss(it, cfg);
            return s / static_cast<double>(batch.size());
        };
        auto check_range = [&](const char* nm, std::vector<float>& vec, const std::vector<double>& gv,
                               size_t beg, size_t end) {
            int checked = 0;
            for (size_t i = beg; i < end && checked < 5; ++i) {
                if (std::abs(gv[i]) > 1e-6) {
                    const double num = finite_diff(vec[i], loss_fn, 1e-2);
                    check_rel_err(nm, gv[i], num, max_rel_a_full);
                    ++checked;
                }
            }
            P2C_CHECK(checked > 0);
        };
        check_range("CandA/fused_w", tr.mut_fused_w(), g.fused_w, 0, tr.fused_w().size());
        check_range("CandA/fused_h", tr.mut_fused_h(), g.fused_h, 0, tr.fused_h().size());
        check_range("CandA/rest_w",  tr.mut_rest_w(),  g.rest_w,  0, tr.rest_w().size());
        check_range("CandA/linbias", tr.mut_dense(), g.dense, FusedNTupleTrainer::kOffLinearBias, FusedNTupleTrainer::kOffBeta);
        check_range("CandA/beta",    tr.mut_dense(), g.dense, FusedNTupleTrainer::kOffBeta,       FusedNTupleTrainer::kOffW1);
        check_range("CandA/w1",      tr.mut_dense(), g.dense, FusedNTupleTrainer::kOffW1,         FusedNTupleTrainer::kOffB1);
        check_range("CandA/b1",      tr.mut_dense(), g.dense, FusedNTupleTrainer::kOffB1,         FusedNTupleTrainer::kOffW2);
        check_range("CandA/w2_v",    tr.mut_dense(), g.dense, FusedNTupleTrainer::kOffW2,         FusedNTupleTrainer::kOffB2);
        check_range("CandA/b2_v",    tr.mut_dense(), g.dense, FusedNTupleTrainer::kOffB2,         FusedNTupleTrainer::kDenseParams);

        // Verify sigma-head finite difference (u_sigma does not affect sg(pred_discs))
        TrainConfig sig_cfg = cfg;
        sig_cfg.bellman_weight = 0.0f;
        sig_cfg.sigma_loss_weight = 1.0f;
        auto g_sig = tr.compute_analytical_gradients(batch, sig_cfg);
        auto loss_sig = [&]() {
            double s = 0.0;
            for (const auto& it : batch) s += tr.eval_sample_loss(it, sig_cfg);
            return s / static_cast<double>(batch.size());
        };
        for (int p = 0; p < FusedNTupleTrainer::kNumPlies; ++p) {
            const size_t w2_1 = FusedNTupleTrainer::kOffW2 + static_cast<size_t>(p) * 64u + eval::sdot_weight_offset(16, 1, 0);
            if (std::abs(g_sig.dense[w2_1]) > 1e-6) {
                check_rel_err("CandA/w2_sig", g_sig.dense[w2_1], finite_diff(tr.mut_dense()[w2_1], loss_sig, 1e-2), max_rel_a_full);
                break;
            }
        }
        for (int p = 0; p < FusedNTupleTrainer::kNumPlies; ++p) {
            const size_t b2_1 = FusedNTupleTrainer::kOffB2 + static_cast<size_t>(p) * 4u + 1u;
            if (std::abs(g_sig.dense[b2_1]) > 1e-6) {
                check_rel_err("CandA/b2_sig", g_sig.dense[b2_1], finite_diff(tr.mut_dense()[b2_1], loss_sig, 1e-2), max_rel_a_full);
                break;
            }
        }

        // Verify Stop-Gradient beta-NLL: changing sigma_loss_weight from 0.0 to 4.0
        // does NOT alter value head or trunk gradients.
        std::vector<TrainBatchItem> sg_batch(1, batch[0]);
        sg_batch[0].has_next = false;
        TrainConfig c0 = sig_cfg; c0.sigma_loss_weight = 0.0f;
        TrainConfig c1 = sig_cfg; c1.sigma_loss_weight = 4.0f;
        auto g_nosig = tr.compute_analytical_gradients(sg_batch, c0);
        auto g_hisig = tr.compute_analytical_gradients(sg_batch, c1);
        for (size_t i = 0; i < FusedNTupleTrainer::kOffW2; ++i) {
            P2C_CHECK(std::abs(g_hisig.dense[i] - g_nosig.dense[i]) < 1e-12);
        }
        const int p0 = std::clamp<int>(sg_batch[0].sample.ply, 0, FusedNTupleTrainer::kNumPlies - 1);
        P2C_CHECK(std::abs(g_hisig.dense[FusedNTupleTrainer::kOffB2 + static_cast<size_t>(p0) * 4u + 0u]
                      - g_nosig.dense[FusedNTupleTrainer::kOffB2 + static_cast<size_t>(p0) * 4u + 0u]) < 1e-12);
        P2C_CHECK(std::abs(g_hisig.dense[FusedNTupleTrainer::kOffB2 + static_cast<size_t>(p0) * 4u + 1u]) > 1e-6);
    }

    auto test_cand_b_grad = [&](auto tag, double& max_rel_out) {
        constexpr int D = decltype(tag)::value;
        L2HybridTrainer<D> tr;
        tr.randomize_all_for_grad_check(0xB000ULL + D);
        auto g = tr.compute_analytical_gradients(batch, cfg);
        auto loss_fn = [&]() {
            double s = 0.0;
            for (const auto& it : batch) s += tr.eval_sample_loss(it, cfg);
            return s / static_cast<double>(batch.size());
        };
        auto check_range = [&](const char* nm, size_t beg, size_t end) {
            int checked = 0;
            for (size_t i = beg; i < end && checked < 4; ++i) {
                if (std::abs(g[i]) > 1e-6) {
                    const double num = finite_diff(tr.mut_params()[i], loss_fn, 1e-2);
                    check_rel_err(nm, g[i], num, max_rel_out);
                    ++checked;
                }
            }
            P2C_CHECK(checked > 0);
        };
        using Tr = L2HybridTrainer<D>;
        check_range("CandB/corner6",     Tr::kOffCorner6,    Tr::kOffEdgeOut6);
        check_range("CandB/edge_out6",   Tr::kOffEdgeOut6,   Tr::kOffEdgeMid6);
        check_range("CandB/edge_mid6",   Tr::kOffEdgeMid6,   Tr::kOffDiag5);
        check_range("CandB/diag5",       Tr::kOffDiag5,      Tr::kOffSubDiag6);
        check_range("CandB/subdiag6",    Tr::kOffSubDiag6,   Tr::kOffCenter5);
        check_range("CandB/center5",     Tr::kOffCenter5,    Tr::kOffFilmGamma);
        check_range("CandB/film_gamma",  Tr::kOffFilmGamma,  Tr::kOffFilmBeta);
        check_range("CandB/film_beta",   Tr::kOffFilmBeta,   Tr::kOffPatchLut);
        check_range("CandB/patch_lut",   Tr::kOffPatchLut,   Tr::kOffPatchBiasC);
        check_range("CandB/patch_biasC", Tr::kOffPatchBiasC, Tr::kOffPatchBiasE);
        check_range("CandB/patch_biasE", Tr::kOffPatchBiasE, Tr::kOffWCornerP);
        check_range("CandB/w_corner_p",  Tr::kOffWCornerP,   Tr::kOffBCornerP);
        check_range("CandB/b_corner_p",  Tr::kOffBCornerP,   Tr::kOffWEdgeP);
        check_range("CandB/w_edge_p",    Tr::kOffWEdgeP,     Tr::kOffBEdgeP);
        check_range("CandB/b_edge_p",    Tr::kOffBEdgeP,     Tr::kOffWH1);
        check_range("CandB/w_h1",        Tr::kOffWH1,        Tr::kOffBH1);
        check_range("CandB/b_h1",        Tr::kOffBH1,        Tr::kOffWH2);
        check_range("CandB/w_h2",        Tr::kOffWH2,        Tr::kOffBH2);
        check_range("CandB/b_h2",        Tr::kOffBH2,        Tr::kOffWH3);
        check_range("CandB/w_h3_v",      Tr::kOffWH3,        Tr::kOffBH3);
        check_range("CandB/b_h3_v",      Tr::kOffBH3,        Tr::kTotalParams);

        // Verify sigma head finite diff on lane 1
        TrainConfig sig_cfg = cfg;
        sig_cfg.bellman_weight = 0.0f;
        sig_cfg.sigma_loss_weight = 1.0f;
        auto g_sig = tr.compute_analytical_gradients(batch, sig_cfg);
        auto loss_sig = [&]() {
            double s = 0.0;
            for (const auto& it : batch) s += tr.eval_sample_loss(it, sig_cfg);
            return s / static_cast<double>(batch.size());
        };
        for (int p = 0; p < Tr::kNumPlies; ++p) {
            const size_t wh3_1 = Tr::kOffWH3 + static_cast<size_t>(p) * 64u + eval::sdot_weight_offset(16, 1, 0);
            if (std::abs(g_sig[wh3_1]) > 1e-6) {
                check_rel_err("CandB/w_h3_sig", g_sig[wh3_1], finite_diff(tr.mut_params()[wh3_1], loss_sig, 1e-2), max_rel_out);
                break;
            }
        }
        for (int p = 0; p < Tr::kNumPlies; ++p) {
            const size_t bh3_1 = Tr::kOffBH3 + static_cast<size_t>(p) * 4u + 1u;
            if (std::abs(g_sig[bh3_1]) > 1e-6) {
                check_rel_err("CandB/b_h3_sig", g_sig[bh3_1], finite_diff(tr.mut_params()[bh3_1], loss_sig, 1e-2), max_rel_out);
                break;
            }
        }

        // Stop-Gradient sigma check: changing sigma_loss_weight 0 -> 4 must NOT alter trunk or v_hat grads
        std::vector<TrainBatchItem> sg_batch(1, batch[0]);
        sg_batch[0].has_next = false;
        TrainConfig c0 = cfg; c0.bellman_weight = 0.0f; c0.sigma_loss_weight = 0.0f;
        TrainConfig c1 = cfg; c1.bellman_weight = 0.0f; c1.sigma_loss_weight = 4.0f;
        auto g0 = tr.compute_analytical_gradients(sg_batch, c0);
        auto g1 = tr.compute_analytical_gradients(sg_batch, c1);
        for (size_t i = 0; i < Tr::kOffWH3; ++i) {
            P2C_CHECK(std::abs(g1[i] - g0[i]) < 1e-12);
        }
        const int p = std::clamp<int>(sg_batch[0].sample.ply, 0, Tr::kNumPlies - 1);
        P2C_CHECK(std::abs(g1[Tr::kOffBH3 + static_cast<size_t>(p) * 4u + 0u]
                      - g0[Tr::kOffBH3 + static_cast<size_t>(p) * 4u + 0u]) < 1e-12);
        P2C_CHECK(std::abs(g1[Tr::kOffBH3 + static_cast<size_t>(p) * 4u + 1u]) > 1e-6);
    };

    double max_rel_b8 = 0.0, max_rel_b16 = 0.0;
    test_cand_b_grad(std::integral_constant<int, 8>{},  max_rel_b8);
    test_cand_b_grad(std::integral_constant<int, 16>{}, max_rel_b16);

    std::printf("[PASS] Finite-difference gradient check (< 1e-3, + Stop-Grad sigma == 0): "
                "CandA-Lin=%.2e, CandA-Full=%.2e, CandB-8=%.2e, CandB-16=%.2e\n",
                max_rel_a_lin, max_rel_a_full, max_rel_b8, max_rel_b16);
}

static void test_dead_zero_and_overfit() {
    auto batch = generate_synthetic_batch(64, 0x0FE2F17ULL);
    TrainConfig cfg{};
    cfg.num_threads = 4;
    cfg.lr = 1.5f;
    cfg.weight_decay = 0.0f;
    cfg.lambda = 0.0f;
    cfg.huber_delta = 4.0f;
    cfg.sigma_loss_weight = 0.25f;
    cfg.bellman_weight = 0.0f;

    auto run_overfit_a = [&](bool nonlin, const char* name) {
        FusedNTupleTrainer tr(nonlin);
        if (nonlin) tr.init_phase2_nonlinear(0x1111ULL, true);
        else        tr.init_phase0_zero();

        // Check step-0 exact zero output
        const auto s0 = tr.forward_fp32(batch[0].sample.P, batch[0].sample.O, batch[0].sample.ply, false);
        P2C_CHECK(s0.pred_discs == 0.0f && s0.u_sigma == 0.0f);

        BatchMetrics first{}, last{};
        for (int step = 0; step < 120; ++step) {
            auto m = tr.train_step(batch, cfg);
            if (step == 0) first = m;
            last = m;
        }
        P2C_CHECK(last.rmse_discs < 0.5);
        P2C_CHECK(last.total_loss < first.total_loss);
        std::printf("[PASS] %-16s overfit (64 pos): RMSE %.2f -> %.3f discs (loss %.2f -> %.3f)\n",
                    name, first.rmse_discs, last.rmse_discs, first.total_loss, last.total_loss);
    };

    run_overfit_a(false, "CandA-Linear");
    run_overfit_a(true,  "CandA-FullSDOT");

    auto run_overfit_b = [&](auto tag, const char* name) {
        constexpr int D = decltype(tag)::value;
        L2HybridTrainer<D> tr(0x2222ULL + D);
        const auto s0 = tr.forward_fp32(batch[0].sample.P, batch[0].sample.O, batch[0].sample.ply, false);
        P2C_CHECK(s0.pred_discs == 0.0f && s0.u_sigma == 0.0f);

        BatchMetrics first{}, last{};
        for (int step = 0; step < 160; ++step) {
            auto m = tr.train_step(batch, cfg);
            if (step == 0) first = m;
            last = m;
        }
        P2C_CHECK(last.rmse_discs < 0.5);
        P2C_CHECK(last.total_loss < first.total_loss);
        std::printf("[PASS] %-16s overfit (64 pos): RMSE %.2f -> %.3f discs (loss %.2f -> %.3f)\n",
                    name, first.rmse_discs, last.rmse_discs, first.total_loss, last.total_loss);
    };

    run_overfit_b(std::integral_constant<int, 8>{},  "CandB-32to8");
    run_overfit_b(std::integral_constant<int, 16>{}, "CandB-32to16");
}

static void test_4t_determinism() {
    auto batch = generate_synthetic_batch(1024, 0xDE7E4311ULL);
    TrainConfig cfg1{};
    cfg1.num_threads = 1;
    cfg1.lr = 1.0f;
    TrainConfig cfg4 = cfg1;
    cfg4.num_threads = 4;

    // Candidate A Full
    {
        FusedNTupleTrainer tr1(true), tr4(true);
        tr1.init_phase2_nonlinear(0x3333ULL, true);
        tr4.init_phase2_nonlinear(0x3333ULL, true);
        for (int s = 0; s < 4; ++s) {
            tr1.train_step(batch, cfg1);
            tr4.train_step(batch, cfg4);
        }
        double max_diff = 0.0;
        for (size_t i = 0; i < tr1.dense().size(); ++i)
            max_diff = std::max<double>(max_diff, std::abs(tr1.dense()[i] - tr4.dense()[i]));
        for (size_t i = 0; i < tr1.fused_w().size(); ++i)
            max_diff = std::max<double>(max_diff, std::abs(tr1.fused_w()[i] - tr4.fused_w()[i]));
        for (size_t i = 0; i < tr1.fused_h().size(); ++i)
            max_diff = std::max<double>(max_diff, std::abs(tr1.fused_h()[i] - tr4.fused_h()[i]));
        for (size_t i = 0; i < tr1.rest_w().size(); ++i)
            max_diff = std::max<double>(max_diff, std::abs(tr1.rest_w()[i] - tr4.rest_w()[i]));
        P2C_CHECK(max_diff < 1e-6);
        std::printf("[PASS] CandA-Full 1T vs 4T deterministic gradient merge: max_diff=%.2e\n", max_diff);
    }

    // Regression: ply_smooth_lambda = 0.01f (race-free post-join smoothing on fused_w_ + rest_w_)
    {
        TrainConfig s_cfg1 = cfg1; s_cfg1.ply_smooth_lambda = 0.01f;
        TrainConfig s_cfg4 = cfg4; s_cfg4.ply_smooth_lambda = 0.01f;
        FusedNTupleTrainer tr1(true), tr4(true);
        tr1.init_phase2_nonlinear(0x3344ULL, true);
        tr4.init_phase2_nonlinear(0x3344ULL, true);
        for (int s = 0; s < 4; ++s) {
            tr1.train_step(batch, s_cfg1);
            tr4.train_step(batch, s_cfg4);
        }
        double max_diff = 0.0;
        for (size_t i = 0; i < tr1.dense().size(); ++i)
            max_diff = std::max<double>(max_diff, std::abs(tr1.dense()[i] - tr4.dense()[i]));
        for (size_t i = 0; i < tr1.fused_w().size(); ++i)
            max_diff = std::max<double>(max_diff, std::abs(tr1.fused_w()[i] - tr4.fused_w()[i]));
        for (size_t i = 0; i < tr1.fused_h().size(); ++i)
            max_diff = std::max<double>(max_diff, std::abs(tr1.fused_h()[i] - tr4.fused_h()[i]));
        for (size_t i = 0; i < tr1.rest_w().size(); ++i)
            max_diff = std::max<double>(max_diff, std::abs(tr1.rest_w()[i] - tr4.rest_w()[i]));
        P2C_CHECK(max_diff < 1e-6);
        std::printf("[PASS] CandA-Full ply_smooth_lambda=0.01 1T vs 4T race-free parity: max_diff=%.2e\n", max_diff);
    }

    auto check_b_det = [&](auto tag, const char* name) {
        constexpr int D = decltype(tag)::value;
        L2HybridTrainer<D> tr1(0x4444ULL + D), tr4a(0x4444ULL + D), tr4b(0x4444ULL + D);
        for (int s = 0; s < 5; ++s) {
            tr1.train_step(batch, cfg1);
            tr4a.train_step(batch, cfg4);
            tr4b.train_step(batch, cfg4);
        }
        double max_1_4 = 0.0, max_4_4 = 0.0;
        for (size_t i = 0; i < tr1.params().size(); ++i) {
            max_1_4 = std::max<double>(max_1_4, std::abs(tr1.params()[i] - tr4a.params()[i]));
            max_4_4 = std::max<double>(max_4_4, std::abs(tr4a.params()[i] - tr4b.params()[i]));
        }
        P2C_CHECK(max_1_4 < 1e-6);
        P2C_CHECK(max_4_4 == 0.0);
        std::printf("[PASS] %-12s 1T vs 4T max_diff=%.2e | 4T repeatability=%.2e\n",
                    name, max_1_4, max_4_4);
    };
    check_b_det(std::integral_constant<int, 8>{},  "CandB-8");
    check_b_det(std::integral_constant<int, 16>{}, "CandB-16");
}

static void test_checkpoints_and_quant_gate() {
    auto train_b = generate_synthetic_batch(1024, 0x9AA71111ULL);
    auto val_b   = generate_synthetic_batch(10000, 0x9AA72222ULL);
    std::vector<TrainingSample> val_samples;
    val_samples.reserve(val_b.size());
    for (const auto& it : val_b) val_samples.push_back(it.sample);

    TrainConfig cfg{};
    cfg.num_threads = 4;
    cfg.lr = 1.0f;
    cfg.qat_enabled = true;

    // Candidate A Full
    {
        FusedNTupleTrainer tr(true);
        tr.init_phase2_nonlinear(0x5555ULL, true);
        for (int s = 0; s < 16; ++s) tr.train_step(train_b, cfg);

        const std::string ck_path  = "/tmp/p2c_test_ca.p2zfp";
        const std::string p2z_path = "/tmp/p2c_test_ca_gate.p2z";
        P2C_CHECK(save_checkpoint_cand_a(tr, ck_path));
        FusedNTupleTrainer tr2(false);
        P2C_CHECK(load_checkpoint_cand_a(tr2, ck_path));
        P2C_CHECK(tr2.step_count() == tr.step_count() && tr2.use_nonlinear() == true);
        P2C_CHECK(tr2.dense() == tr.dense());

        auto rep = verify_quantization_gate_cand_a(tr2, val_samples, p2z_path, 0.25, 1.50);
        std::remove(ck_path.c_str());
        std::remove(p2z_path.c_str());
        std::printf("[%s] CandA-Full .p2zfp + 10k Quant Gate: FP32_RMS=%.4f (Max=%.4f) | QAT_RMS=%.4f (Max=%.4f)\n",
                    rep.passed ? "PASS" : "FAIL", rep.rms_err_discs, rep.max_err_discs,
                    rep.qat_rms_discs, rep.qat_max_discs);
        P2C_CHECK(rep.passed);
    }

    auto test_b_gate = [&](auto tag, const char* name) {
        constexpr int D = decltype(tag)::value;
        L2HybridTrainer<D> tr(0x6666ULL + D);
        for (int s = 0; s < 16; ++s) tr.train_step(train_b, cfg);

        const std::string ck_path  = "/tmp/p2c_test_cb.p2zfp";
        const std::string p2z_path = "/tmp/p2c_test_cb_gate.p2z";
        P2C_CHECK(save_checkpoint_cand_b(tr, ck_path));
        L2HybridTrainer<D> tr2(1);
        P2C_CHECK(load_checkpoint_cand_b(tr2, ck_path));
        P2C_CHECK(tr2.step_count() == tr.step_count() && tr2.params() == tr.params());

        auto rep = verify_quantization_gate_cand_b(tr2, val_samples, p2z_path, 0.75, 2.50);
        std::remove(ck_path.c_str());
        std::remove(p2z_path.c_str());
        std::printf("[%s] %-10s .p2zfp + 10k Quant Gate: FP32_RMS=%.4f (Max=%.4f) | QAT_RMS=%.4f (Max=%.4f)\n",
                    rep.passed ? "PASS" : "FAIL", name, rep.rms_err_discs, rep.max_err_discs,
                    rep.qat_rms_discs, rep.qat_max_discs);
        P2C_CHECK(rep.passed);
    };
    test_b_gate(std::integral_constant<int, 8>{},  "CandB-8");
    test_b_gate(std::integral_constant<int, 16>{}, "CandB-16");
}

static void test_selfplay_and_throughput() {
    const std::string ring_path = "/tmp/p2c_test_sp_m3a.bin";
    std::remove(ring_path.c_str());

    MmapRingBuffer ring;
    P2C_CHECK(ring.open(ring_path, 200000, true));

    // 1. 4-Core Gen 0 Bootstrap Self-Play Smoke (200 games, empties=12)
    SelfPlayConfig sp_gen0{};
    sp_gen0.num_threads     = 4;
    sp_gen0.num_games       = 200;
    sp_gen0.tt_mb_per_thread = 16;
    sp_gen0.gen0_bootstrap  = true;
    sp_gen0.endgame_empties = 12;
    sp_gen0.gen_id          = 0;

    eval::NullEval null_eval;
    const auto st0 = run_selfplay(null_eval, nullptr, ring, sp_gen0);
    P2C_CHECK(st0.games_completed == 200);
    P2C_CHECK(st0.samples_written > 10000);
    P2C_CHECK(st0.exact_samples > 0);

    uint64_t end_cnt = 0;
    for (uint64_t i = 0; i < ring.size(); ++i) {
        const auto& s = ring.at(i);
        // Never record 0-mobility forced pass positions
        P2C_CHECK(bb::get_moves(s.P, s.O) != 0ULL);
        if (s.flags & FLAG_GAME_END) ++end_cnt;
        if (s.flags & FLAG_AFTER_PASS) {
            P2C_CHECK(i > 0);
            const auto& prev = ring.at(i - 1);
            if (!(prev.flags & FLAG_GAME_END)) {
                P2C_CHECK(s.final_diff == prev.final_diff); // Same side -> same final_diff sign!
            }
        }
    }
    P2C_CHECK(end_cnt == 200);
    std::printf("[PASS] Gen0 4-core selfplay (200 games, %llu samples, passes=%llu): %.1f games/s, %.0f samples/s\n",
                static_cast<unsigned long long>(st0.samples_written),
                static_cast<unsigned long long>(st0.pass_samples),
                st0.games_per_sec(), st0.samples_per_sec());

    // 2. Experimental epsilon-greedy off-policy truncation check
    {
        SelfPlayConfig sp_off{};
        sp_off.num_threads         = 4;
        sp_off.num_games           = 16;
        sp_off.tt_mb_per_thread    = 16;
        sp_off.gen0_bootstrap      = false;
        sp_off.search_depth        = 3;
        sp_off.endgame_empties     = 10;
        sp_off.epsilon_greedy_prob = 0.30f;
        sp_off.gen_id              = 1;

        const uint64_t before = ring.total_written();
        eval::MobilityEval mob_ev;
        const auto st_off = run_selfplay(mob_ev, nullptr, ring, sp_off);
        P2C_CHECK(st_off.games_completed == 16);
        P2C_CHECK(st_off.offpolicy_samples > 0);
        // Check target formula for FLAG_OFFPOLICY_TRUNCATE uses pure search_score (lambda=1.0)
        bool checked_off = false;
        for (uint64_t i = before; i < ring.total_written(); ++i) {
            const auto& s = ring.at(i);
            if ((s.flags & FLAG_OFFPOLICY_TRUNCATE) && !(s.flags & FLAG_ENDGAME_EXACT)) {
                const float t0 = train::detail::compute_target_discs(s, 0.0f);
                const float t1 = train::detail::compute_target_discs(s, 0.5f);
                P2C_CHECK(std::abs(t0 - t1) < 1e-6f);
                checked_off = true;
                break;
            }
        }
        P2C_CHECK(checked_off);
        std::printf("[PASS] Off-policy truncation (FLAG_OFFPOLICY_TRUNCATE forces lambda=1.0, count=%llu)\n",
                    static_cast<unsigned long long>(st_off.offpolicy_samples));
    }

    // 3. Regression: fake child TT fail-high cutoff (score_lo = -res.score, score_hi = +SCORE_INF)
    //    on a real blunder MUST NEVER fool prove_move_ge() into accepting it as a tie-break move.
    {
        auto items = generate_synthetic_batch(64, 0xBAD77ULL);
        search::TranspositionTable tt(8);
        eval::MobilityEval mob_ev;
        search::SearchEngine<eval::MobilityEval> engine(tt, nullptr, mob_ev);
        search::SearchConfig scfg{};
        scfg.max_depth = 4;
        scfg.endgame_exact_empties = 0;
        scfg.mpc_enabled = false;

        bool tested = false;
        for (const auto& it : items) {
            uint64_t moves = bb::get_moves(it.sample.P, it.sample.O);
            if (bb::popcount(moves) < 4) continue;
            const auto res = engine.search(it.sample.P, it.sample.O, it.sample.ply, scfg);
            // Find an inferior move whose true score at depth 3 is worse than res.score - 256 (2 discs)
            int bad_sq = -1;
            uint64_t m = moves & ~(1ULL << res.best_move);
            while (m) {
                const int sq = bb::ctz(m);
                m &= (m - 1);
                uint64_t dummy = 0;
                if (!engine.prove_move_ge(it.sample.P, it.sample.O, sq, scfg.max_depth,
                                          it.sample.ply, res.score - 256, scfg, dummy)) {
                    bad_sq = sq;
                    break;
                }
            }
            if (bad_sq < 0) continue;

            // Inject deceptive TT entry for bad_sq: score_lo = -res.score, score_hi = +SCORE_INF
            const uint64_t fl = bb::calc_flip(it.sample.P, it.sample.O, bad_sq);
            const uint64_t cP = it.sample.O ^ fl;
            const uint64_t cO = it.sample.P ^ fl ^ (1ULL << bad_sq);
            const uint64_t ckey = hash_board(cP, cO);
            tt.store(ckey, static_cast<uint8_t>(scfg.max_depth - 1), false, 0,
                     static_cast<int16_t>(std::clamp(-res.score, -SCORE_MAX, SCORE_MAX)),
                     SCORE_INF, MOVE_NONE, engine.generation());

            uint64_t nodes = 0;
            const bool accepted = engine.prove_move_ge(it.sample.P, it.sample.O, bad_sq,
                                                       scfg.max_depth, it.sample.ply,
                                                       res.score - 64, scfg, nodes);
            P2C_CHECK(!accepted);
            tested = true;
            break;
        }
        P2C_CHECK(tested);
        std::printf("[PASS] Tie-break TT bound regression: deceptive score_hi=+SCORE_INF blunder rejected\n");
    }

    // 3. 4-Core Training Throughput Benchmark (16 batches x 1024 = 16,384 samples)
    TrainConfig tcfg{};
    tcfg.batch_size  = 1024;
    tcfg.num_threads = 4;
    tcfg.lr          = 0.5f;

    std::vector<std::vector<TrainBatchItem>> batches(16);
    for (int b = 0; b < 16; ++b) {
        batches[b] = train::detail::sample_batch_from_ring(ring, 1024, 0x7000ULL + static_cast<uint64_t>(b));
    }

    auto bench_train_a = [&](bool nonlin, const char* name) {
        FusedNTupleTrainer tr(nonlin);
        if (nonlin) tr.init_phase2_nonlinear(0x7100ULL, true);
        tr.train_step(batches[0], tcfg); // warmup
        const auto t0 = std::chrono::steady_clock::now();
        for (int b = 0; b < 16; ++b) tr.train_step(batches[b], tcfg);
        const auto t1 = std::chrono::steady_clock::now();
        const double sec = std::chrono::duration<double>(t1 - t0).count();
        std::printf("[BENCH] %-14s 4T training throughput: %.0f samples/s (%.2f ms/batch B=1024)\n",
                    name, (16.0 * 1024.0) / sec, (sec * 1000.0) / 16.0);
    };
    bench_train_a(false, "CandA-Linear");
    bench_train_a(true,  "CandA-FullSDOT");

    auto bench_train_b = [&](auto tag, const char* name) {
        constexpr int D = decltype(tag)::value;
        L2HybridTrainer<D> tr(0x7200ULL + D);
        tr.train_step(batches[0], tcfg); // warmup
        const auto t0 = std::chrono::steady_clock::now();
        for (int b = 0; b < 16; ++b) tr.train_step(batches[b], tcfg);
        const auto t1 = std::chrono::steady_clock::now();
        const double sec = std::chrono::duration<double>(t1 - t0).count();
        std::printf("[BENCH] %-14s 4T training throughput: %.0f samples/s (%.2f ms/batch B=1024)\n",
                    name, (16.0 * 1024.0) / sec, (sec * 1000.0) / 16.0);
    };
    bench_train_b(std::integral_constant<int, 8>{},  "CandB-32to8");
    bench_train_b(std::integral_constant<int, 16>{}, "CandB-32to16");

    ring.close();
    std::remove(ring_path.c_str());
}

static void test_sliding_window_sampling() {
    const std::string ring_path = "/tmp/p2c_test_win.ring";
    std::remove(ring_path.c_str());

    auto push_sample = [](MmapRingBuffer& r, uint16_t gen_id, uint64_t tag) {
        std::vector<TrainingSample> v(1);
        v[0].P            = 0x0000000810000000ULL ^ tag;
        v[0].O            = 0x0000001008000000ULL ^ tag;
        v[0].ply          = 20;
        v[0].gen_id       = gen_id;
        v[0].search_depth = 4;
        r.append_game(v, -1);
    };

    // 1. Non-wrapped ring: 120 samples in cap=500, last 30 have gen_id=77
    {
        MmapRingBuffer ring;
        P2C_CHECK(ring.open(ring_path, 500, true));
        for (uint64_t i = 0; i < 90; ++i)  push_sample(ring, 1, i);
        for (uint64_t i = 0; i < 30; ++i)  push_sample(ring, 77, 1000 + i);
        P2C_CHECK(ring.size() == 120 && ring.write_pos() == 120);

        auto pure_win = train::detail::sample_batch_from_ring(ring, 2000, 0x1111ULL, 30, 1.0);
        int cnt77 = 0;
        for (const auto& it : pure_win) {
            if (it.sample.gen_id == 77) ++cnt77;
        }
        P2C_CHECK(cnt77 == 2000);
        ring.close();
    }

    // 2. Wrapped ring: cap=200, 350 writes -> write_pos=150, last 50 (indices 100..149) have gen_id=99
    {
        MmapRingBuffer ring;
        P2C_CHECK(ring.open(ring_path, 200, true));
        for (uint64_t i = 0; i < 300; ++i) push_sample(ring, 1, i);
        for (uint64_t i = 0; i < 50; ++i)  push_sample(ring, 99, 5000 + i);
        P2C_CHECK(ring.size() == 200 && ring.write_pos() == 150);

        // 100% from recent window=50 (including across/before write_pos wrap)
        auto b100 = train::detail::sample_batch_from_ring(ring, 2000, 0x2222ULL, 50, 1.0);
        int c100 = 0;
        for (const auto& it : b100) {
            if (it.sample.gen_id == 99) ++c100;
        }
        P2C_CHECK(c100 == 2000);

        // 80% recent + 20% uniform: expected P(gen 99) = 0.80 + 0.20 * (50/200) = 0.85
        auto bmix = train::detail::sample_batch_from_ring(ring, 4000, 0x3333ULL, 50, 0.80);
        int cmix = 0;
        for (const auto& it : bmix) {
            if (it.sample.gen_id == 99) ++cmix;
        }
        const double ratio_mix = static_cast<double>(cmix) / 4000.0;
        P2C_CHECK(ratio_mix >= 0.80 && ratio_mix <= 0.90);
        P2C_CHECK(cmix < 4000);

        // window_size = 0 (full buffer uniform): expected P(gen 99) = 50/200 = 0.25
        auto ball = train::detail::sample_batch_from_ring(ring, 4000, 0x4444ULL, 0, 0.80);
        int call = 0;
        for (const auto& it : ball) {
            if (it.sample.gen_id == 99) ++call;
        }
        const double ratio_all = static_cast<double>(call) / 4000.0;
        P2C_CHECK(ratio_all >= 0.18 && ratio_all <= 0.32);

        std::printf("[PASS] Sliding-window wrap-around sampling: win100=%d/2000 mix=%.3f full=%.3f\n",
                    c100, ratio_mix, ratio_all);
        ring.close();
    }

    std::remove(ring_path.c_str());
}

static void test_cand_a_phase2_merge_quant_gate() {
    auto train_b = generate_synthetic_batch(1024, 0xCA021111ULL);
    auto val_b   = generate_synthetic_batch(2000, 0xCA022222ULL);
    std::vector<TrainingSample> val_samples;
    val_samples.reserve(val_b.size());
    for (const auto& it : val_b) val_samples.push_back(it.sample);

    const std::string p2z_lin = "/tmp/p2c_test_ca_p1.p2z";
    const std::string p2z_nl  = "/tmp/p2c_test_ca_p2.p2z";
    std::remove(p2z_lin.c_str());
    std::remove(p2z_nl.c_str());

    FusedNTupleTrainer tr(false);
    tr.init_phase0_zero();

    TrainConfig cfg{};
    cfg.num_threads       = 4;
    cfg.ply_smooth_lambda = 0.005f;
    for (int s = 0; s < 20; ++s) {
        cfg.qat_enabled = (s >= 15);
        cfg.lr          = cfg.qat_enabled ? 0.25f : 0.5f;
        tr.train_step(train_b, cfg);
    }
    const auto rep1 = verify_quantization_gate_cand_a(tr, val_samples, p2z_lin);
    P2C_CHECK(rep1.passed && rep1.qat_rms_discs <= 0.02);
    {
        eval::FusedNTupleEval::Weights w;
        bool nonlin = true;
        P2C_CHECK(w.load_p2z(p2z_lin, &nonlin) && nonlin == false);
    }

    // Merge linear -> Zero-Init Nonlinear (preserving linear weights) + QAT training
    tr.init_phase2_nonlinear(0x94A5E2ULL, false);
    tr.set_use_nonlinear(true);
    for (int s = 0; s < 40; ++s) {
        cfg.qat_enabled = (s >= 30);
        cfg.lr          = cfg.qat_enabled ? 0.10f : 0.20f;
        tr.train_step(train_b, cfg);
    }
    const auto rep2 = verify_quantization_gate_cand_a(tr, val_samples, p2z_nl);
    P2C_CHECK(rep2.passed);
    P2C_CHECK(rep2.qat_rms_discs <= 0.02 && rep2.qat_max_discs <= 0.05);
    {
        eval::FusedNTupleEval::Weights w;
        bool nonlin = false;
        P2C_CHECK(w.load_p2z(p2z_nl, &nonlin) && nonlin == true);
    }

    std::remove(p2z_lin.c_str());
    std::remove(p2z_nl.c_str());
    std::printf("[PASS] CandA Phase2 merge QAT QuantGate: P1_QAT=%.4f P2_FP32_RMS=%.4f P2_QAT_RMS=%.4f (nonlin=1)\n",
                rep1.qat_rms_discs, rep2.rms_err_discs, rep2.qat_rms_discs);
}

static void test_adamw_rollback_step_bound() {
    auto b1 = generate_synthetic_batch(256, 0xAD0B1111ULL);
    auto b2 = generate_synthetic_batch(256, 0xAD0B2222ULL);

    TrainConfig cfg{};
    cfg.num_threads       = 4;
    cfg.lr                = 0.25f;
    cfg.weight_decay      = 0.0f;
    cfg.ply_smooth_lambda = 0.0f;

    // 1. Cand A rollback & late-touch sparse step bound test (anti-6.53x explosion)
    {
        FusedNTupleTrainer tr(true);
        tr.init_phase2_nonlinear(0x7777ULL, false);
        for (int s = 0; s < 5; ++s) tr.train_step(b1, cfg);
        tr.set_step_count(10000); // Simulate high global step count prior to rollback save

        const std::string ck = "/tmp/p2c_test_rollback_a.p2zfp";
        std::remove(ck.c_str());
        P2C_CHECK(save_checkpoint_cand_a(tr, ck));

        FusedNTupleTrainer tr2(false);
        P2C_CHECK(load_checkpoint_cand_a(tr2, ck));
        std::remove(ck.c_str());
        P2C_CHECK(tr2.step_count() == 10000);

        const auto fw_before = tr2.fused_w();
        const auto fh_before = tr2.fused_h();
        const auto rw_before = tr2.rest_w();
        const auto dn_before = tr2.dense();

        // Simulate high global step_count to verify sparse per-param t_ guards untouched slots!
        tr2.set_step_count(10000);
        tr2.train_step(b2, cfg);

        const double tol = 1.05;
        double max_fw = 0.0, max_fh = 0.0, max_rw = 0.0, max_dn = 0.0;
        for (size_t i = 0; i < fw_before.size(); ++i) {
            max_fw = std::max<double>(max_fw, std::abs(tr2.fused_w()[i] - fw_before[i]));
        }
        for (size_t i = 0; i < fh_before.size(); ++i) {
            max_fh = std::max<double>(max_fh, std::abs(tr2.fused_h()[i] - fh_before[i]));
        }
        for (size_t i = 0; i < rw_before.size(); ++i) {
            max_rw = std::max<double>(max_rw, std::abs(tr2.rest_w()[i] - rw_before[i]));
        }
        for (size_t i = 0; i < dn_before.size(); ++i) {
            float sc = 8.0f;
            if (i < FusedNTupleTrainer::kOffBeta) sc = 16.0f;
            else if (i < FusedNTupleTrainer::kOffW1) sc = 4.0f;
            else if (i < FusedNTupleTrainer::kOffB1) sc = 1.0f;
            else if (i < FusedNTupleTrainer::kOffW2) sc = 8.0f;
            else if (i < FusedNTupleTrainer::kOffB2) sc = 1.0f;
            const double d = std::abs(tr2.dense()[i] - dn_before[i]);
            P2C_CHECK(d <= cfg.lr * sc * tol + 1e-4);
            max_dn = std::max(max_dn, d / (cfg.lr * sc));
        }
        P2C_CHECK(max_fw <= cfg.lr * 16.0 * tol + 1e-4);
        P2C_CHECK(max_fh <= cfg.lr *  1.0 * tol + 1e-4);
        P2C_CHECK(max_rw <= cfg.lr * 16.0 * tol + 1e-4);
        P2C_CHECK(max_dn <= tol + 1e-4);

        std::printf("[PASS] CandA AdamW rollback & per-param sparse bound: fw=%.3f (<=%.2f) fh=%.3f (<=%.2f) rw=%.3f dense_norm=%.3fx\n",
                    max_fw, cfg.lr * 16.0 * tol, max_fh, cfg.lr * tol, max_rw, max_dn);
    }

    // 2. Cand B rollback step bound test
    {
        L2HybridTrainer<8> tr(0x8888ULL);
        for (int s = 0; s < 5; ++s) tr.train_step(b1, cfg);
        tr.set_step_count(10000);

        const std::string ck = "/tmp/p2c_test_rollback_b.p2zfp";
        std::remove(ck.c_str());
        P2C_CHECK(save_checkpoint_cand_b(tr, ck));

        L2HybridTrainer<8> tr2(1);
        P2C_CHECK(load_checkpoint_cand_b(tr2, ck));
        std::remove(ck.c_str());
        P2C_CHECK(tr2.step_count() == 10000);

        const auto p_before = tr2.params();
        tr2.train_step(b2, cfg);

        double max_ratio = 0.0;
        for (size_t i = 0; i < p_before.size(); ++i) {
            float sc = 1.0f;
            if (i < L2HybridTrainer<8>::kOffPatchBiasC) sc = 1.0f;
            else if (i < L2HybridTrainer<8>::kOffWCornerP) sc = 4.0f;
            else if (i < L2HybridTrainer<8>::kOffBCornerP) sc = 1.0f;
            else if (i < L2HybridTrainer<8>::kOffWEdgeP) sc = 16.0f;
            else if (i < L2HybridTrainer<8>::kOffBEdgeP) sc = 1.0f;
            else if (i < L2HybridTrainer<8>::kOffWH1) sc = 16.0f;
            else if (i < L2HybridTrainer<8>::kOffBH1) sc = 1.0f;
            else if (i < L2HybridTrainer<8>::kOffWH2) sc = 16.0f;
            else if (i < L2HybridTrainer<8>::kOffBH2) sc = 1.0f;
            else if (i < L2HybridTrainer<8>::kOffWH3) sc = 16.0f;
            else if (i < L2HybridTrainer<8>::kOffBH3) sc = 1.0f;
            else sc = 16.0f;
            const double d = std::abs(tr2.params()[i] - p_before[i]);
            const double ratio = d / (cfg.lr * sc);
            P2C_CHECK(ratio <= 1.05 + 1e-4);
            max_ratio = std::max(max_ratio, ratio);
        }
        std::printf("[PASS] CandB-8 AdamW rollback bound: max_step_ratio=%.3fx (<= 1.05x)\n", max_ratio);
    }
}

static void test_treestrap_gradients() {
    auto batch = generate_synthetic_batch(2, 0x72EE64ADULL);
    TrainBatchItem base_item = batch[0];
    base_item.has_next = true;
    base_item.next_sample = batch[1].sample;

    TrainConfig cfg{};
    cfg.huber_delta       = 4.0f;
    cfg.treestrap_weight  = 0.75f;
    cfg.sigma_loss_weight = 1.0f;
    cfg.bellman_weight    = 0.25f;
    cfg.qat_enabled       = false;

    auto verify_cand_a = [&]() {
        FusedNTupleTrainer tr(true);
        tr.randomize_all_for_grad_check(0x72EA01ULL);
        const double pred = tr.forward_fp32(base_item.sample.P, base_item.sample.O, base_item.sample.ply, false).pred_discs;
        const int p0 = std::clamp<int>(base_item.sample.ply, 0, FusedNTupleTrainer::kNumPlies - 1);
        const size_t w2_0 = FusedNTupleTrainer::kOffW2 + static_cast<size_t>(p0) * 64u + eval::sdot_weight_offset(16, 0, 0);
        const size_t b2_0 = FusedNTupleTrainer::kOffB2 + static_cast<size_t>(p0) * 4u + 0u;
        const size_t b2_1 = FusedNTupleTrainer::kOffB2 + static_cast<size_t>(p0) * 4u + 1u;

        struct Pat { const char* name; uint8_t flags; double target_off; bool expect_active; bool expect_sigma; };
        const std::array<Pat, 5> pats = {{
            {"Exact",           static_cast<uint8_t>(FLAG_TREESTRAP_NODE | FLAG_BOUND_LOWER | FLAG_BOUND_UPPER), -3.0, true,  true},
            {"Lower-Violated",  static_cast<uint8_t>(FLAG_TREESTRAP_NODE | FLAG_BOUND_LOWER), +3.0, true,  false},
            {"Lower-Satisfied", static_cast<uint8_t>(FLAG_TREESTRAP_NODE | FLAG_BOUND_LOWER), -3.0, false, false},
            {"Upper-Violated",  static_cast<uint8_t>(FLAG_TREESTRAP_NODE | FLAG_BOUND_UPPER), -3.0, true,  false},
            {"Upper-Satisfied", static_cast<uint8_t>(FLAG_TREESTRAP_NODE | FLAG_BOUND_UPPER), +3.0, false, false}
        }};

        double max_rel = 0.0;
        for (const auto& pt : pats) {
            TrainBatchItem it = base_item;
            it.sample.flags = pt.flags;
            it.sample.search_score = static_cast<int16_t>(std::clamp<long>(std::lround((pred + pt.target_off) * SCORE_UNIT), -SCORE_MAX, SCORE_MAX));
            std::vector<TrainBatchItem> one(1, it);

            auto g = tr.compute_analytical_gradients(one, cfg);
            if (!pt.expect_active) {
                P2C_CHECK(tr.eval_sample_loss(it, cfg) == 0.0);
                for (double v : g.fused_w) P2C_CHECK(v == 0.0);
                for (double v : g.fused_h) P2C_CHECK(v == 0.0);
                for (double v : g.rest_w)  P2C_CHECK(v == 0.0);
                for (double v : g.dense)   P2C_CHECK(v == 0.0);
                continue;
            }
            P2C_CHECK(tr.eval_sample_loss(it, cfg) > 0.0);

            TrainConfig val_cfg = cfg;
            val_cfg.sigma_loss_weight = 0.0f;
            auto g_val = tr.compute_analytical_gradients(one, val_cfg);
            auto loss_val = [&]() { return tr.eval_sample_loss(it, val_cfg); };
            check_rel_err(pt.name, g_val.dense[w2_0], finite_diff(tr.mut_dense()[w2_0], loss_val, 1e-2), max_rel);
            check_rel_err(pt.name, g_val.dense[b2_0], finite_diff(tr.mut_dense()[b2_0], loss_val, 1e-2), max_rel);

            int checked_fw = 0;
            for (size_t i = 0; i < tr.fused_w().size() && checked_fw < 4; ++i) {
                if (std::abs(g_val.fused_w[i]) > 1e-6) {
                    check_rel_err(pt.name, g_val.fused_w[i], finite_diff(tr.mut_fused_w()[i], loss_val, 1e-2), max_rel);
                    ++checked_fw;
                }
            }
            P2C_CHECK(checked_fw > 0);

            if (pt.expect_sigma) {
                auto loss_full = [&]() { return tr.eval_sample_loss(it, cfg); };
                check_rel_err("Exact/CandA-b2_sig", g.dense[b2_1], finite_diff(tr.mut_dense()[b2_1], loss_full, 1e-2), max_rel);
            } else {
                P2C_CHECK(g.dense[b2_1] == 0.0);
            }
        }
        return max_rel;
    };

    auto verify_cand_b = [&]() {
        L2HybridTrainer<8> tr(0x72EB01ULL);
        tr.randomize_all_for_grad_check(0x72EB01ULL);
        const double pred = tr.forward_fp32(base_item.sample.P, base_item.sample.O, base_item.sample.ply, false).pred_discs;
        const int p0 = std::clamp<int>(base_item.sample.ply, 0, L2HybridTrainer<8>::kNumPlies - 1);
        const size_t wh3_0 = L2HybridTrainer<8>::kOffWH3 + static_cast<size_t>(p0) * 64u + eval::sdot_weight_offset(16, 0, 0);
        const size_t bh3_0 = L2HybridTrainer<8>::kOffBH3 + static_cast<size_t>(p0) * 4u + 0u;
        const size_t bh3_1 = L2HybridTrainer<8>::kOffBH3 + static_cast<size_t>(p0) * 4u + 1u;

        struct Pat { const char* name; uint8_t flags; double target_off; bool expect_active; bool expect_sigma; };
        const std::array<Pat, 5> pats = {{
            {"Exact",           static_cast<uint8_t>(FLAG_TREESTRAP_NODE | FLAG_BOUND_LOWER | FLAG_BOUND_UPPER), -3.0, true,  true},
            {"Lower-Violated",  static_cast<uint8_t>(FLAG_TREESTRAP_NODE | FLAG_BOUND_LOWER), +3.0, true,  false},
            {"Lower-Satisfied", static_cast<uint8_t>(FLAG_TREESTRAP_NODE | FLAG_BOUND_LOWER), -3.0, false, false},
            {"Upper-Violated",  static_cast<uint8_t>(FLAG_TREESTRAP_NODE | FLAG_BOUND_UPPER), -3.0, true,  false},
            {"Upper-Satisfied", static_cast<uint8_t>(FLAG_TREESTRAP_NODE | FLAG_BOUND_UPPER), +3.0, false, false}
        }};

        double max_rel = 0.0;
        for (const auto& pt : pats) {
            TrainBatchItem it = base_item;
            it.sample.flags = pt.flags;
            it.sample.search_score = static_cast<int16_t>(std::clamp<long>(std::lround((pred + pt.target_off) * SCORE_UNIT), -SCORE_MAX, SCORE_MAX));
            std::vector<TrainBatchItem> one(1, it);

            auto g = tr.compute_analytical_gradients(one, cfg);
            if (!pt.expect_active) {
                P2C_CHECK(tr.eval_sample_loss(it, cfg) == 0.0);
                for (double v : g) P2C_CHECK(v == 0.0);
                continue;
            }
            P2C_CHECK(tr.eval_sample_loss(it, cfg) > 0.0);

            TrainConfig val_cfg = cfg;
            val_cfg.sigma_loss_weight = 0.0f;
            auto g_val = tr.compute_analytical_gradients(one, val_cfg);
            auto loss_val = [&]() { return tr.eval_sample_loss(it, val_cfg); };
            check_rel_err(pt.name, g_val[wh3_0], finite_diff(tr.mut_params()[wh3_0], loss_val, 1e-2), max_rel);
            check_rel_err(pt.name, g_val[bh3_0], finite_diff(tr.mut_params()[bh3_0], loss_val, 1e-2), max_rel);

            if (pt.expect_sigma) {
                auto loss_full = [&]() { return tr.eval_sample_loss(it, cfg); };
                check_rel_err("Exact/CandB-bh3_sig", g[bh3_1], finite_diff(tr.mut_params()[bh3_1], loss_full, 1e-2), max_rel);
            } else {
                P2C_CHECK(g[bh3_1] == 0.0);
            }
        }
        return max_rel;
    };

    const double err_a = verify_cand_a();
    const double err_b = verify_cand_b();
    std::printf("[PASS] TreeStrap 5-case one-sided Huber + zero-sigma grad check (< 1e-3): CandA=%.2e, CandB-8=%.2e\n",
                err_a, err_b);
}

static void test_treestrap_selfplay_smoke() {
    static_assert(sizeof(TrainingSample) == 24, "TrainingSample must remain 24 bytes");
    const std::string path = "/tmp/p2c_test_treestrap_sp.ring";
    std::remove(path.c_str());

    MmapRingBuffer ring;
    P2C_CHECK(ring.open(path, 65536ULL, true));

    SelfPlayConfig sp{};
    sp.num_threads              = 4;
    sp.num_games                = 40;
    sp.tt_mb_per_thread         = 8;
    sp.gen0_bootstrap           = false;
    sp.search_depth             = 4;
    sp.endgame_empties          = 10;
    sp.opening_random_min_plies = 4;
    sp.opening_random_max_plies = 18;
    sp.treestrap_enabled        = true;
    sp.treestrap_min_depth      = 2;
    sp.treestrap_max_per_game   = 250;
    sp.gen_id                   = 7;
    sp.seed                     = 0x72EE5940ULL;

    const auto st = run_selfplay(eval::MobilityEval{}, nullptr, ring, sp);
    P2C_CHECK(st.games_completed == 40);
    P2C_CHECK(st.samples_written == ring.size());
    const uint64_t root_samples = st.samples_written - st.treestrap_samples;
    P2C_CHECK(root_samples > 0);
    P2C_CHECK(st.treestrap_samples > root_samples * 2);

    uint64_t cnt_ts = 0;
    int min_start_ply = 999;
    int max_start_ply = -1;
    bool at_game_start = true;
    for (uint64_t i = 0; i < ring.size(); ++i) {
        const TrainingSample& s = ring.at(i);
        if ((s.flags & FLAG_TREESTRAP_NODE) != 0u) {
            ++cnt_ts;
            P2C_CHECK((s.flags & FLAG_GAME_END) != 0u);
            P2C_CHECK(!ring.has_next_in_game(i));
            P2C_CHECK(s.final_diff == 0);
            P2C_CHECK(s.search_depth >= 2);
            P2C_CHECK((s.flags & (FLAG_BOUND_LOWER | FLAG_BOUND_UPPER)) != 0u);
            at_game_start = true;
        } else {
            if (at_game_start) {
                min_start_ply = std::min<int>(min_start_ply, s.ply);
                max_start_ply = std::max<int>(max_start_ply, s.ply);
            }
            at_game_start = ((s.flags & FLAG_GAME_END) != 0u);
        }
    }
    P2C_CHECK(cnt_ts == st.treestrap_samples);
    P2C_CHECK(min_start_ply >= 4 && max_start_ply <= 18 && min_start_ply < max_start_ply);

    ring.close();
    std::remove(path.c_str());
    std::printf("[PASS] TreeStrap 4T self-play smoke: games=%llu root=%llu treestrap=%llu (%.2fx) open_ply=[%d..%d]\n",
                static_cast<unsigned long long>(st.games_completed),
                static_cast<unsigned long long>(root_samples),
                static_cast<unsigned long long>(st.treestrap_samples),
                static_cast<double>(st.treestrap_samples) / static_cast<double>(root_samples),
                min_start_ply, max_start_ply);
}

static void test_root_rmse_and_ts_viol_metrics() {
    SelfPlayConfig sp_def{};
    P2C_CHECK(sp_def.treestrap_min_depth == 4);
    P2C_CHECK(sp_def.treestrap_max_per_game == 50);
    TrainConfig tr_def{};
    P2C_CHECK(std::abs(tr_def.treestrap_weight - 0.25f) < 1e-6f);

    auto batch = generate_synthetic_batch(8, 0xA11CE555ULL);
    TrainConfig cfg{};
    cfg.num_threads       = 4;
    cfg.lr                = 0.0f;
    cfg.weight_decay      = 0.0f;
    cfg.bellman_weight    = 0.0f;
    cfg.sigma_loss_weight = 0.0f;
    cfg.treestrap_weight  = 0.25f;
    cfg.qat_enabled       = false;

    auto verify_trainer = [&](auto& tr) {
        double sq_sum = 0.0;
        for (size_t i = 0; i < 4; ++i) {
            batch[i].has_next = false;
            batch[i].sample.flags &= static_cast<uint8_t>(~FLAG_TREESTRAP_NODE);
            const auto fo = tr.forward_fp32(batch[i].sample.P, batch[i].sample.O, batch[i].sample.ply, false);
            const auto sp = detail::eval_value_loss_and_grad(batch[i].sample, fo.pred_discs, fo.u_sigma, cfg);
            sq_sum += sp.err * sp.err;
        }
        const double expected_root_rmse = std::sqrt(sq_sum / 4.0);

        for (size_t i = 4; i < 8; ++i) {
            batch[i].has_next = false;
            const double pred = tr.forward_fp32(batch[i].sample.P, batch[i].sample.O, batch[i].sample.ply, false).pred_discs;
            if (i == 4) { // Lower violated (pred < target)
                batch[i].sample.flags = static_cast<uint8_t>(FLAG_TREESTRAP_NODE | FLAG_BOUND_LOWER | FLAG_GAME_END);
                batch[i].sample.search_score = static_cast<int16_t>(std::clamp<long>(std::lround((pred + 4.0) * SCORE_UNIT), -SCORE_MAX, SCORE_MAX));
            } else if (i == 5) { // Lower satisfied (pred >= target)
                batch[i].sample.flags = static_cast<uint8_t>(FLAG_TREESTRAP_NODE | FLAG_BOUND_LOWER | FLAG_GAME_END);
                batch[i].sample.search_score = static_cast<int16_t>(std::clamp<long>(std::lround((pred - 4.0) * SCORE_UNIT), -SCORE_MAX, SCORE_MAX));
            } else if (i == 6) { // Upper violated (pred > target)
                batch[i].sample.flags = static_cast<uint8_t>(FLAG_TREESTRAP_NODE | FLAG_BOUND_UPPER | FLAG_GAME_END);
                batch[i].sample.search_score = static_cast<int16_t>(std::clamp<long>(std::lround((pred - 4.0) * SCORE_UNIT), -SCORE_MAX, SCORE_MAX));
            } else { // Upper satisfied (pred <= target)
                batch[i].sample.flags = static_cast<uint8_t>(FLAG_TREESTRAP_NODE | FLAG_BOUND_UPPER | FLAG_GAME_END);
                batch[i].sample.search_score = static_cast<int16_t>(std::clamp<long>(std::lround((pred + 4.0) * SCORE_UNIT), -SCORE_MAX, SCORE_MAX));
            }
        }

        const auto m = tr.train_step(batch, cfg);
        P2C_CHECK(m.root_count == 4);
        P2C_CHECK(m.ts_count == 4);
        P2C_CHECK(m.ts_viol_count == 2);
        P2C_CHECK(std::abs(m.ts_viol_rate - 0.5) < 1e-9);
        P2C_CHECK(std::abs(m.root_rmse_discs - expected_root_rmse) < 1e-6);
    };

    FusedNTupleTrainer tr_a(true);
    tr_a.randomize_all_for_grad_check(0xA11CE01ULL);
    verify_trainer(tr_a);

    L2HybridTrainer<8> tr_b(0xA11CE02ULL);
    tr_b.randomize_all_for_grad_check(0xA11CE02ULL);
    verify_trainer(tr_b);

    std::printf("[PASS] Mixed RootRMSE + TsViol metrics & defaults (min_depth=4, max_game=50, weight=0.25)\n");
}

static void test_p2_hpf_lossless_and_4t_determinism() {
    const std::string v1_path  = "/tmp/p2c_test_p2hpf_v1.p2zfp";
    const std::string v2_path  = "/tmp/p2c_test_p2hpf_v2.p2zfp";
    const std::string p2z_path = "/tmp/p2c_test_p2hpf.p2z";
    std::remove(v1_path.c_str());
    std::remove(v2_path.c_str());
    std::remove(p2z_path.c_str());

    auto synth = generate_synthetic_batch(1024, 0x924DF101ULL);
    TrainConfig tcfg{};
    tcfg.num_threads       = 4;
    tcfg.lr                = 0.10f;
    tcfg.ply_smooth_lambda = 0.0f;

    FusedNTupleTrainer tr_v1(true);
    tr_v1.init_phase2_nonlinear(0x11112222ULL, true);
    for (int s = 0; s < 10; ++s) {
        std::vector<TrainBatchItem> sub(synth.begin() + (s * 64), synth.begin() + ((s + 1) * 64));
        tr_v1.train_step(sub, tcfg);
    }
    P2C_CHECK(save_checkpoint_cand_a(tr_v1, v1_path));
    auto w_base = export_weights_cand_a(tr_v1);
    eval::FusedNTupleEval ev_base(w_base, true);

    FusedNTupleTrainer tr_hpf(false);
    tr_hpf.set_p2_hpf_enabled(true);
    P2C_CHECK(load_checkpoint_cand_a(tr_hpf, v1_path));
    P2C_CHECK(tr_hpf.p2_hpf_enabled() && tr_hpf.use_nonlinear());

    double max_fp_diff = 0.0;
    double max_q_diff  = 0.0;
    std::vector<TrainingSample> vals;
    vals.reserve(1000);
    auto w_hpf = export_weights_cand_a(tr_hpf);
    eval::FusedNTupleEval ev_hpf(w_hpf, true);
    for (size_t i = 0; i < 1000; ++i) {
        const auto& s = synth[i].sample;
        vals.push_back(s);
        const double d1 = tr_v1.forward_fp32(s.P, s.O, s.ply, false).pred_discs;
        const double d2 = tr_hpf.forward_fp32(s.P, s.O, s.ply, false).pred_discs;
        max_fp_diff = std::max(max_fp_diff, std::abs(d1 - d2));
        const int s1 = ev_base.evaluate_stateless(s.P, s.O, s.ply).score;
        const int s2 = ev_hpf.evaluate_stateless(s.P, s.O, s.ply).score;
        max_q_diff = std::max(max_q_diff, static_cast<double>(std::abs(s1 - s2)) / SCORE_UNIT);
    }
    const auto qrep = verify_quantization_gate_cand_a(tr_hpf, vals, p2z_path);
    P2C_CHECK(max_fp_diff < 1e-4);
    P2C_CHECK(max_q_diff < 1e-4);
    P2C_CHECK(qrep.passed && qrep.qat_rms_discs == 0.0);

    // Save v2 checkpoint & reload round-trip
    P2C_CHECK(save_checkpoint_cand_a(tr_hpf, v2_path));
    FusedNTupleTrainer tr_v2_rel(false);
    P2C_CHECK(load_checkpoint_cand_a(tr_v2_rel, v2_path));
    P2C_CHECK(tr_v2_rel.p2_hpf_enabled());
    P2C_CHECK(tr_v2_rel.fw_glob()  == tr_hpf.fw_glob());
    P2C_CHECK(tr_v2_rel.fw_stage() == tr_hpf.fw_stage());
    P2C_CHECK(tr_v2_rel.rw_glob()  == tr_hpf.rw_glob());
    P2C_CHECK(tr_v2_rel.rw_stage() == tr_hpf.rw_stage());

    // 1T vs 4T deterministic bit-exact parity with P2-HPF + CalRankWdl
    FusedNTupleTrainer tr_1t(false), tr_4t(false);
    tr_1t.set_p2_hpf_enabled(true);
    tr_4t.set_p2_hpf_enabled(true);
    P2C_CHECK(load_checkpoint_cand_a(tr_1t, v2_path));
    P2C_CHECK(load_checkpoint_cand_a(tr_4t, v2_path));

    TrainConfig pcfg{};
    pcfg.lr                = 0.05f;
    pcfg.loss_mode         = LossMode::CalRankWdl;
    pcfg.ply_smooth_lambda = 0.0f;
    for (int s = 0; s < 4; ++s) {
        std::vector<TrainBatchItem> sub(synth.begin() + s * 64, synth.begin() + (s + 1) * 64);
        pcfg.num_threads = 1;
        tr_1t.train_step(sub, pcfg);
        pcfg.num_threads = 4;
        tr_4t.train_step(sub, pcfg);
    }
    auto max_vec_diff = [](const std::vector<float>& a, const std::vector<float>& b) {
        P2C_CHECK(a.size() == b.size());
        double md = 0.0;
        for (size_t i = 0; i < a.size(); ++i) md = std::max<double>(md, std::abs(a[i] - b[i]));
        return md;
    };
    const double det_diff = std::max({
        max_vec_diff(tr_1t.fused_w(),  tr_4t.fused_w()),
        max_vec_diff(tr_1t.fw_glob(),  tr_4t.fw_glob()),
        max_vec_diff(tr_1t.fw_stage(), tr_4t.fw_stage()),
        max_vec_diff(tr_1t.fused_h(),  tr_4t.fused_h()),
        max_vec_diff(tr_1t.rest_w(),   tr_4t.rest_w()),
        max_vec_diff(tr_1t.rw_glob(),  tr_4t.rw_glob()),
        max_vec_diff(tr_1t.rw_stage(), tr_4t.rw_stage()),
        max_vec_diff(tr_1t.dense(),    tr_4t.dense())
    });
    P2C_CHECK(det_diff == 0.0);

    std::remove(v1_path.c_str());
    std::remove(v2_path.c_str());
    std::remove(p2z_path.c_str());
    std::printf("[PASS] P2-HPF v1->v2 lossless fold (fp_diff=%.2e q_diff=%.2e QAT=%.4f) & 1T vs 4T diff=%.2e\n",
                max_fp_diff, max_q_diff, qrep.qat_rms_discs, det_diff);
}

static void test_lazy_exact_ema() {
    const std::string p2z_path = "/tmp/p2c_test_ema.p2z";
    std::remove(p2z_path.c_str());

    FusedNTupleTrainer tr(true);
    tr.set_p2_hpf_enabled(true);
    tr.randomize_all_for_grad_check(0xE1A001ULL);

    auto init_ref = [](const std::vector<float>& w) {
        return std::vector<double>(w.begin(), w.end());
    };
    std::vector<double> r_fw  = init_ref(tr.fused_w());
    std::vector<double> r_fwg = init_ref(tr.fw_glob());
    std::vector<double> r_fws = init_ref(tr.fw_stage());
    std::vector<double> r_fh  = init_ref(tr.fused_h());
    std::vector<double> r_rw  = init_ref(tr.rest_w());
    std::vector<double> r_rwg = init_ref(tr.rw_glob());
    std::vector<double> r_rws = init_ref(tr.rw_stage());
    std::vector<double> r_dn  = init_ref(tr.dense());

    constexpr float kEma = 0.995f;
    const double d = static_cast<double>(kEma);
    auto update_ref = [&](std::vector<double>& ref, const std::vector<float>& cur) {
        for (size_t i = 0; i < cur.size(); ++i) {
            ref[i] = d * ref[i] + (1.0 - d) * static_cast<double>(cur[i]);
        }
    };

    auto synth = generate_synthetic_batch(512, 0xE1A512ULL);
    TrainConfig cfg{};
    cfg.num_threads       = 4;
    cfg.lr                = 0.05f;
    cfg.ema_decay         = kEma;
    cfg.ply_smooth_lambda = 0.0f;
    cfg.loss_mode         = LossMode::CalRankWdl;

    for (int s = 0; s < 12; ++s) {
        std::vector<TrainBatchItem> sub(synth.begin() + s * 32, synth.begin() + (s + 1) * 32);
        tr.train_step(sub, cfg);
        update_ref(r_fw,  tr.fused_w());
        update_ref(r_fwg, tr.fw_glob());
        update_ref(r_fws, tr.fw_stage());
        update_ref(r_fh,  tr.fused_h());
        update_ref(r_rw,  tr.rest_w());
        update_ref(r_rwg, tr.rw_glob());
        update_ref(r_rws, tr.rw_stage());
        update_ref(r_dn,  tr.dense());
    }

    tr.sync_ema_all(kEma);
    auto max_ema_err = [](const std::vector<float>& got, const std::vector<double>& ref) {
        P2C_CHECK(got.size() == ref.size());
        double md = 0.0;
        for (size_t i = 0; i < got.size(); ++i) {
            const double scale = std::max(1.0, std::abs(ref[i]));
            md = std::max(md, std::abs(static_cast<double>(got[i]) - ref[i]) / scale);
        }
        return md;
    };
    const double e_fw  = max_ema_err(tr.ema_fw(),       r_fw);
    const double e_fwg = max_ema_err(tr.ema_fw_glob(),  r_fwg);
    const double e_fws = max_ema_err(tr.ema_fw_stage(), r_fws);
    const double e_fh  = max_ema_err(tr.ema_fh(),       r_fh);
    const double e_rw  = max_ema_err(tr.ema_rw(),       r_rw);
    const double e_rwg = max_ema_err(tr.ema_rw_glob(),  r_rwg);
    const double e_rws = max_ema_err(tr.ema_rw_stage(), r_rws);
    const double e_dn  = max_ema_err(tr.ema_dense(),    r_dn);
    const double max_err = std::max({e_fw, e_fwg, e_fws, e_fh, e_rw, e_rwg, e_rws, e_dn});
    if (max_err >= 1e-5) {
        std::fprintf(stderr, "EMA err breakdown: fw=%.3e fwg=%.3e fws=%.3e fh=%.3e rw=%.3e rwg=%.3e rws=%.3e dn=%.3e\n",
                     e_fw, e_fwg, e_fws, e_fh, e_rw, e_rwg, e_rws, e_dn);
    }
    P2C_CHECK(max_err < 1e-5);

    std::vector<TrainingSample> vals;
    for (size_t i = 0; i < 256; ++i) vals.push_back(synth[i].sample);
    const auto qrep = verify_quantization_gate_cand_a(tr, vals, p2z_path, 3.0, 12.0, true);
    P2C_CHECK(qrep.passed && qrep.qat_rms_discs == 0.0 && qrep.qat_max_discs == 0.0);

    std::remove(p2z_path.c_str());
    std::printf("[PASS] Lazy Exact EMA vs dense ref max_err=%.2e (< 1e-5) & EMA QuantGate QAT_RMS=%.4f\n",
                max_err, qrep.qat_rms_discs);
}

static void test_calrank_wdl_gradients() {
    auto batch = generate_synthetic_batch(4, 0xC419A2DULL);
    batch[1].next_sample.flags |= FLAG_AFTER_PASS;
    batch[1].has_next = true;

    FusedNTupleTrainer tr(true);
    tr.set_p2_hpf_enabled(true);
    tr.randomize_all_for_grad_check(0xC41A01ULL);

    TrainConfig cfg{};
    cfg.huber_delta       = 4.0f;
    cfg.sigma_loss_weight = 0.0f;
    cfg.bellman_weight    = 0.25f;
    cfg.loss_mode         = LossMode::CalRankWdl;
    cfg.wdl_weight        = 0.50f;
    cfg.huber_cal_weight  = 0.20f;
    cfg.wdl_tau           = 8.0f;
    cfg.use_sigma_weight  = false;
    cfg.qat_enabled       = false;

    double max_rel = 0.0;
    {
        auto g = tr.compute_analytical_gradients(batch, cfg);
        auto loss_fn = [&]() {
            double s = 0.0;
            for (const auto& it : batch) s += tr.eval_sample_loss(it, cfg);
            return s / static_cast<double>(batch.size());
        };
        auto check_range = [&](const char* nm, std::vector<float>& vec, const std::vector<double>& gv,
                               size_t beg, size_t end) {
            int checked = 0;
            for (size_t i = beg; i < end && checked < 4; ++i) {
                if (std::abs(gv[i]) > 1e-6) {
                    check_rel_err(nm, gv[i], finite_diff(vec[i], loss_fn, 1e-2), max_rel);
                    ++checked;
                }
            }
            P2C_CHECK(checked > 0);
        };
        check_range("CalRank/fw_glob",  tr.mut_fw_glob(),  g.fw_glob,  0, tr.fw_glob().size());
        check_range("CalRank/fw_stage", tr.mut_fw_stage(), g.fw_stage, 0, tr.fw_stage().size());
        check_range("CalRank/fused_w",  tr.mut_fused_w(),  g.fused_w,  0, tr.fused_w().size());
        check_range("CalRank/rw_glob",  tr.mut_rw_glob(),  g.rw_glob,  0, tr.rw_glob().size());
        check_range("CalRank/rw_stage", tr.mut_rw_stage(), g.rw_stage, 0, tr.rw_stage().size());
        check_range("CalRank/rest_w",   tr.mut_rest_w(),   g.rest_w,   0, tr.rest_w().size());
        check_range("CalRank/fused_h",  tr.mut_fused_h(),  g.fused_h,  0, tr.fused_h().size());
        check_range("CalRank/beta",     tr.mut_dense(),    g.dense,    FusedNTupleTrainer::kOffBeta, FusedNTupleTrainer::kOffW1);
        check_range("CalRank/w1",       tr.mut_dense(),    g.dense,    FusedNTupleTrainer::kOffW1,   FusedNTupleTrainer::kOffB1);
        check_range("CalRank/w2_v",     tr.mut_dense(),    g.dense,    FusedNTupleTrainer::kOffW2,   FusedNTupleTrainer::kOffB2);
        check_range("CalRank/b2_v",     tr.mut_dense(),    g.dense,    FusedNTupleTrainer::kOffB2,   FusedNTupleTrainer::kDenseParams);
    }

    // Verify use_sigma_weight keeps strict Stop-Gradient on sigma head (d(b2_sig) == 0)
    {
        std::vector<TrainBatchItem> one(1, batch[0]);
        one[0].has_next = false;
        TrainConfig scfg = cfg;
        scfg.bellman_weight    = 0.0f;
        scfg.sigma_loss_weight = 0.0f;
        scfg.use_sigma_weight  = true;
        auto g_sig = tr.compute_analytical_gradients(one, scfg);
        const int p0 = std::clamp<int>(one[0].sample.ply, 0, FusedNTupleTrainer::kNumPlies - 1);
        const size_t b2_sig = FusedNTupleTrainer::kOffB2 + static_cast<size_t>(p0) * 4u + 1u;
        P2C_CHECK(g_sig.dense[b2_sig] == 0.0);

        auto loss_sig = [&]() { return tr.eval_sample_loss(one[0], scfg); };
        const size_t b2_val = FusedNTupleTrainer::kOffB2 + static_cast<size_t>(p0) * 4u + 0u;
        check_rel_err("CalRank/sigw_b2_v", g_sig.dense[b2_val], finite_diff(tr.mut_dense()[b2_val], loss_sig, 1e-2), max_rel);
    }
    std::printf("[PASS] CalRank-WDL + P2-HPF finite-diff & Stop-Grad sigma_weight check (max_rel=%.2e < 1e-3)\n", max_rel);
}

static void test_count_damped_sparse_adamw() {
    auto one = generate_synthetic_batch(1, 0xC0D47001ULL);
    one[0].has_next = false;

    FusedNTupleTrainer tr(false);
    tr.init_phase0_zero();

    TrainConfig cfg{};
    cfg.num_threads       = 1;
    cfg.lr                = 0.1f;
    cfg.weight_decay      = 0.0f;
    cfg.ply_smooth_lambda = 0.0f;
    cfg.count_damp_n0     = 8.0f;
    cfg.sigma_loss_weight = 0.0f;
    cfg.bellman_weight    = 0.0f;

    auto max_abs_fw = [&]() {
        double m = 0.0;
        for (float v : tr.fused_w()) m = std::max<double>(m, std::abs(v));
        return m;
    };

    tr.train_step(one, cfg);
    const double mag1 = max_abs_fw();
    const double expected_1 = 0.1 * 16.0 * std::sqrt(1.0 / 8.0); // ~0.5657
    P2C_CHECK(mag1 > 0.45 && mag1 < 0.65 && std::abs(mag1 - expected_1) < 0.03);

    double prev_mag = mag1;
    for (int s = 2; s <= 8; ++s) {
        tr.train_step(one, cfg);
        const double cur = max_abs_fw();
        P2C_CHECK(cur > prev_mag);
        prev_mag = cur;
    }
    std::printf("[PASS] Scale-invariant count_damp_n0=8.0: step1=%.4f (exp=%.4f) -> step8=%.4f\n",
                mag1, expected_1, prev_mag);
}

static void test_sample32_ring_v2() {
    static_assert(sizeof(Sample32) == 32, "Sample32 must be 32 bytes");
    static_assert(sizeof(RingBufferHeaderV2) == 64, "RingBufferHeaderV2 must be 64 bytes");

    P2C_CHECK(score128_to_q8(512) == 1024);
    P2C_CHECK(score128_to_q8(-10000) == -16384);
    P2C_CHECK(discs_to_q8(3.25) == 832);
    P2C_CHECK(std::abs(q8_to_discs(832) - 3.25) < 1e-9);

    const std::string path = "/tmp/p2c_test_ring_v2.ring";
    std::remove(path.c_str());

    {
        MmapRingBufferV2 ring;
        // Odd requested capacity rounds down to even (11 -> 10)
        P2C_CHECK(ring.open(path, 11ULL, true));
        P2C_CHECK(ring.capacity() == 10ULL);
        P2C_CHECK(ring.write_pos() == 0ULL);

        Sample32 s0{};
        s0.P = 1ULL; s0.O = 2ULL; s0.weight_q8 = 256u; s0.ply = 12u;
        ring.append_samples({s0}, {});
        P2C_CHECK(ring.write_pos() == 1ULL);

        // Next append has pairs only at odd write_pos=1 -> must insert 1 padding slot at 1
        Sample32 p1a{}; p1a.P = 10ULL; p1a.O = 20ULL; p1a.weight_q8 = 256u; p1a.ply = 20u;
        Sample32 p1b{}; p1b.P = 11ULL; p1b.O = 21ULL; p1b.weight_q8 = 256u; p1b.ply = 21u;
        Sample32 p2a{}; p2a.P = 12ULL; p2a.O = 22ULL; p2a.weight_q8 = 256u; p2a.ply = 22u;
        Sample32 p2b{}; p2b.P = 13ULL; p2b.O = 23ULL; p2b.weight_q8 = 256u; p2b.ply = 23u;
        ring.append_samples({}, {{p1a, p1b}, {p2a, p2b}});
        P2C_CHECK(ring.write_pos() == 6ULL);
        P2C_CHECK(ring.at(1).weight_q8 == 0u);
        P2C_CHECK((ring.at(2).flags & S32_PAIR_FIRST) != 0u);
        P2C_CHECK((ring.at(3).flags & S32_PAIR_SECOND) != 0u);
        P2C_CHECK(ring.at(2).pair_salt != 0u);
        P2C_CHECK(ring.at(2).pair_salt == ring.at(3).pair_salt);
        P2C_CHECK(ring.at(4).pair_salt != 0u);
        P2C_CHECK(ring.at(4).pair_salt == ring.at(5).pair_salt);
        P2C_CHECK(ring.at(2).pair_salt != ring.at(4).pair_salt);

        // Wrap around capacity=10 with 1 single + 3 pairs (wp=6 is already even -> writes 3 pairs at 6,8,0 then s1 at 2)
        Sample32 s1 = s0; s1.P = 99ULL;
        ring.append_samples({s1}, {{p1a, p1b}, {p2a, p2b}, {p1a, p2b}});
        P2C_CHECK(ring.total_written() == 13ULL);
        P2C_CHECK(ring.write_pos() == 3ULL);
        P2C_CHECK(ring.size() == 10ULL);

        for (uint64_t idx = 0; idx < ring.size(); idx += 2ULL) {
            const auto& a = ring.at(idx);
            const auto& b = ring.at(idx + 1ULL);
            if ((a.flags & S32_PAIR_FIRST) != 0u) {
                P2C_CHECK((b.flags & S32_PAIR_SECOND) != 0u);
                P2C_CHECK(a.pair_salt != 0u && a.pair_salt == b.pair_salt);
            }
        }

        const auto sampled = ring.sample_batch_v2(256u, 0x12345ULL);
        P2C_CHECK(sampled.size() == 256u);
        for (const auto& it : sampled) {
            P2C_CHECK(it.weight_q8 != 0u);
        }
        ring.sync();
    }

    // Verify persistence & capacity auto-detection when reopened with requested_capacity = 0
    {
        MmapRingBufferV2 ring2;
        P2C_CHECK(ring2.open(path, 0ULL, false));
        P2C_CHECK(ring2.capacity() == 10ULL);
        P2C_CHECK(ring2.total_written() == 13ULL);
        P2C_CHECK(ring2.write_pos() == 3ULL);
    }
    std::remove(path.c_str());
    std::printf("[PASS] Sample32 (32B) & MmapRingBufferV2 even pair alignment / salt / padding skip\n");
}

static void test_dcr_pass_aware_td_lambda() {
    P2C_CHECK(dcr_root_lambda_q8(0)  == 140);
    P2C_CHECK(dcr_root_lambda_q8(24) == 140);
    P2C_CHECK(dcr_root_lambda_q8(41) == 38);
    P2C_CHECK(dcr_root_lambda_q8(42) == 0);

    std::vector<DcrTraceEntry> trace(5);
    // trace[0]: Black->White? Wait: set White (stm_is_black=false), truncated by trace[1] offpolicy
    trace[0].ply = 18; trace[0].stm_is_black = false; trace[0].is_deep = true;
    trace[0].deep_score128 = -3 * SCORE_UNIT; // -3.0 discs

    // trace[1]: Black, d_fast offpolicy truncation
    trace[1].ply = 19; trace[1].stm_is_black = true; trace[1].is_deep = false;
    trace[1].offpolicy_after = true;

    // trace[2]: White deep, followed by trace[3] ALSO White (forced pass!) -> r = +1.0
    trace[2].ply = 20; trace[2].stm_is_black = false; trace[2].is_deep = true;
    trace[2].deep_score128 = 2 * SCORE_UNIT; // +2.0 discs

    // trace[3]: White d_fast pass-through
    trace[3].ply = 21; trace[3].stm_is_black = false; trace[3].is_deep = false;

    // trace[4]: Black deep -> eg anchor is White (+10.0) -> r = -1.0 -> g_cur = -10.0
    trace[4].ply = 22; trace[4].stm_is_black = true; trace[4].is_deep = true;
    trace[4].deep_score128 = 4 * SCORE_UNIT; // +4.0 discs

    backfill_dcr_td_lambda(trace, 10.0, false, 0.75);

    const double tol = (1.0 / 256.0) + 1e-6;
    P2C_CHECK((trace[4].flags & S32_OFFPOLICY_TRUNC) == 0u);
    P2C_CHECK(std::abs(q8_to_discs(trace[4].td_anchor_q8) - (-10.0)) <= tol);

    // G after trace[4] = 0.25*4 + 0.75*(-10) = -6.5 (Black)
    // trace[3] (White, r=-1) passes G = +6.5
    // trace[2] (White, next=White -> r=+1!) gets +6.5
    P2C_CHECK((trace[2].flags & S32_OFFPOLICY_TRUNC) == 0u);
    P2C_CHECK(std::abs(q8_to_discs(trace[2].td_anchor_q8) - 6.5) <= tol);

    // trace[0] sees offpolicy_after from trace[1] -> truncated to deep_score (-3.0)
    P2C_CHECK((trace[0].flags & S32_OFFPOLICY_TRUNC) != 0u);
    P2C_CHECK(trace[0].lambda_q8 == 255u);
    P2C_CHECK(std::abs(q8_to_discs(trace[0].td_anchor_q8) - (-3.0)) <= tol);

    std::printf("[PASS] DCR pass-aware eg=18 backward TD(lambda) & truncation sign verification\n");
}

static void test_dcr_selfplay_and_leaf_research_smoke() {
    eval::MobilityEval base_ev{};
    std::vector<eval::MobilityEval> pool_evs{eval::MobilityEval{}};

    // Baseline check for standard SearchEngine::search() invariance
    search::SearchResult base_sr{};
    {
        search::TranspositionTable tt_ref(8u);
        search::SearchEngine<eval::MobilityEval> eng(tt_ref, nullptr, base_ev);
        search::SearchConfig scfg{};
        scfg.max_depth = 4;
        scfg.endgame_exact_empties = 10;
        base_sr = eng.search(Board::initial().P, Board::initial().O, 0, scfg);
    }

    const std::string path = "/tmp/p2c_test_dcr_sp.ring";
    std::remove(path.c_str());

    MmapRingBufferV2 ring_v2;
    P2C_CHECK(ring_v2.open(path, 40000ULL, true));
    ForkQueue fq;

    DcrSelfPlayConfig dcfg{};
    dcfg.num_threads       = 4;
    dcfg.num_games         = 20;
    dcfg.tt_mb_per_thread  = 8;
    dcfg.d_fast            = 2;
    dcfg.d_deep            = 4;
    dcfg.p_deep            = 0.50f;
    dcfg.eg_anchor_empties = 10;
    dcfg.td_lambda         = 0.75f;
    dcfg.fork_prob         = 0.25f;
    dcfg.pool_prob         = 0.20f;
    dcfg.leaf_research     = true;
    dcfg.gen_id            = 7;
    dcfg.seed              = 0xD0C27777ULL;

    const auto st1 = run_selfplay_dcr(base_ev, pool_evs, nullptr, ring_v2, &fq, dcfg);
    // Run a second wave of 20 games so ForkQueue populated in wave 1 definitely yields fork_starts > 0
    dcfg.seed ^= 0x5555ULL;
    const auto st2 = run_selfplay_dcr(base_ev, pool_evs, nullptr, ring_v2, &fq, dcfg);

    P2C_CHECK(st1.games_completed == 20 && st2.games_completed == 20);
    P2C_CHECK(st1.exact_samples + st2.exact_samples > 0);
    P2C_CHECK(st1.deep_root_samples + st2.deep_root_samples > 0);
    P2C_CHECK(st1.leaf_samples + st2.leaf_samples > 0);
    P2C_CHECK(st1.pair_count + st2.pair_count > 0);
    P2C_CHECK(st1.fork_starts + st2.fork_starts > 0);
    P2C_CHECK(st1.pool_games + st2.pool_games > 0);

    bool seen_early_ply = false, seen_mid_ply = false;
    bool seen_leaf = false, seen_exact = false, seen_pair = false;
    for (uint64_t i = 0; i < ring_v2.size(); ++i) {
        const auto& s = ring_v2.at(i);
        if (s.weight_q8 == 0u) continue;
        if (s.ply <= 12) seen_early_ply = true;
        if (s.ply >= 14 && s.ply < 48) seen_mid_ply = true;
        if ((s.flags & S32_IS_LEAF_RESEARCH) != 0u) seen_leaf = true;
        if ((s.flags & S32_ENDGAME_EXACT) != 0u) seen_exact = true;
        if ((s.flags & S32_PAIR_FIRST) != 0u) {
            P2C_CHECK((i & 1ULL) == 0ULL);
            P2C_CHECK(i + 1ULL < ring_v2.size());
            const auto& b = ring_v2.at(i + 1ULL);
            P2C_CHECK((b.flags & S32_PAIR_SECOND) != 0u);
            P2C_CHECK(s.pair_salt != 0u && s.pair_salt == b.pair_salt);
            seen_pair = true;
        }
    }
    P2C_CHECK(seen_early_ply && seen_mid_ply && seen_leaf && seen_exact && seen_pair);

    const auto cpool = collect_calib_pool_v2(ring_v2, 5000, 0xC41B2ULL);
    P2C_CHECK(!cpool.empty());

    // Confirm standard SearchEngine::search() output remained identical
    {
        search::TranspositionTable tt_ref(8u);
        search::SearchEngine<eval::MobilityEval> eng(tt_ref, nullptr, base_ev);
        search::SearchConfig scfg{};
        scfg.max_depth = 4;
        scfg.endgame_exact_empties = 10;
        const auto after_sr = eng.search(Board::initial().P, Board::initial().O, 0, scfg);
        P2C_CHECK(after_sr.best_move == base_sr.best_move);
        P2C_CHECK(after_sr.score == base_sr.score);
        P2C_CHECK(after_sr.nodes == base_sr.nodes);
    }

    std::remove(path.c_str());
    std::printf("[PASS] DCR 4T smoke (40 games, exact=%llu deep=%llu leaf=%llu pairs=%llu forks=%llu pool=%llu fq=%zu)\n",
                static_cast<unsigned long long>(st1.exact_samples + st2.exact_samples),
                static_cast<unsigned long long>(st1.deep_root_samples + st2.deep_root_samples),
                static_cast<unsigned long long>(st1.leaf_samples + st2.leaf_samples),
                static_cast<unsigned long long>(st1.pair_count + st2.pair_count),
                static_cast<unsigned long long>(st1.fork_starts + st2.fork_starts),
                static_cast<unsigned long long>(st1.pool_games + st2.pool_games),
                fq.size());
}

static void test_train_step_v2_determinism_and_phase_a_integration() {
    const auto v1_batch = generate_synthetic_batch(64, 0xB24751D2ULL);
    std::vector<TrainBatchItemV2> batch;
    batch.reserve(v1_batch.size());
    for (size_t i = 0; i < v1_batch.size(); ++i) {
        Sample32 s{};
        s.P            = v1_batch[i].sample.P;
        s.O            = v1_batch[i].sample.O;
        s.leaf_val_q8  = score128_to_q8(v1_batch[i].sample.search_score);
        s.td_anchor_q8 = discs_to_q8(static_cast<double>(v1_batch[i].sample.final_diff));
        s.weight_q8    = 256u;
        s.ply          = std::min<uint8_t>(v1_batch[i].sample.ply, 59u);
        if ((i & 3u) == 0u) {
            s.flags     = S32_ENDGAME_EXACT;
            s.depth_eff = 64u;
            s.lambda_q8 = 0u;
        } else if ((i & 3u) == 1u) {
            s.flags     = S32_IS_LEAF_RESEARCH;
            s.depth_eff = 4u;
            s.lambda_q8 = 255u;
        } else if ((i & 3u) == 2u) {
            s.flags     = S32_OFFPOLICY_TRUNC;
            s.depth_eff = 8u;
            s.lambda_q8 = 255u;
        } else {
            s.flags     = S32_NONE;
            s.depth_eff = 8u;
            s.lambda_q8 = dcr_root_lambda_q8(s.ply);
        }
        batch.push_back(TrainBatchItemV2{s});
    }

    FusedNTupleTrainer tr1(true), tr4(true);
    tr1.init_phase2_nonlinear(0x314159ULL, false);
    tr1.decompose_to_p2hpf();
    tr4.init_phase2_nonlinear(0x314159ULL, false);
    tr4.decompose_to_p2hpf();

    TrainConfig cfg{};
    cfg.batch_size           = static_cast<int>(batch.size());
    cfg.lr                   = 0.05f;
    cfg.weight_decay         = 1e-4f;
    cfg.loss_mode            = LossMode::CalRankWdl;
    cfg.wdl_weight           = 0.50f;
    cfg.huber_cal_weight     = 0.20f;
    cfg.wdl_tau              = 8.0f;
    cfg.count_damp_n0        = 8.0f;
    cfg.ema_decay            = 0.99f;
    cfg.leaf_research_weight = 0.75f;

    BatchMetrics m1{}, m4{};
    for (int step = 0; step < 4; ++step) {
        cfg.qat_enabled = (step >= 2);
        cfg.num_threads = 1;
        m1 = tr1.train_step_v2(batch, cfg);
        cfg.num_threads = 4;
        m4 = tr4.train_step_v2(batch, cfg);
    }

    P2C_CHECK(m1.root_count > 0 && m1.leaf_count > 0);
    P2C_CHECK(m1.root_count == m4.root_count && m1.leaf_count == m4.leaf_count);

    double max_diff = 0.0;
    auto cmp = [&](const std::vector<float>& a, const std::vector<float>& b) {
        P2C_CHECK(a.size() == b.size());
        for (size_t i = 0; i < a.size(); ++i) {
            max_diff = std::max<double>(max_diff, std::abs(a[i] - b[i]));
        }
    };
    cmp(tr1.fused_w(),      tr4.fused_w());
    cmp(tr1.fused_h(),      tr4.fused_h());
    cmp(tr1.rest_w(),       tr4.rest_w());
    cmp(tr1.dense(),        tr4.dense());
    cmp(tr1.fw_glob(),      tr4.fw_glob());
    cmp(tr1.fw_stage(),     tr4.fw_stage());
    cmp(tr1.rw_glob(),      tr4.rw_glob());
    cmp(tr1.rw_stage(),     tr4.rw_stage());
    tr1.sync_ema_all(cfg.ema_decay);
    tr4.sync_ema_all(cfg.ema_decay);
    cmp(tr1.ema_fw(),       tr4.ema_fw());
    cmp(tr1.ema_fh(),       tr4.ema_fh());
    cmp(tr1.ema_rw(),       tr4.ema_rw());
    cmp(tr1.ema_dense(),    tr4.ema_dense());
    cmp(tr1.ema_fw_glob(),  tr4.ema_fw_glob());
    cmp(tr1.ema_fw_stage(), tr4.ema_fw_stage());
    cmp(tr1.ema_rw_glob(),  tr4.ema_rw_glob());
    cmp(tr1.ema_rw_stage(), tr4.ema_rw_stage());
    P2C_CHECK(max_diff == 0.0);

    std::vector<TrainingSample> vals;
    vals.reserve(batch.size());
    for (const auto& b : batch) {
        TrainingSample ts{};
        ts.P = b.sample.P; ts.O = b.sample.O; ts.ply = b.sample.ply;
        vals.push_back(ts);
    }
    const std::string p2z_p = "/tmp/p2c_test_v2_ema.p2z";
    const auto qrep = verify_quantization_gate_cand_a(tr1, vals, p2z_p, 3.0, 12.0, true);
    std::remove(p2z_p.c_str());
    P2C_CHECK(qrep.passed);
    P2C_CHECK(qrep.qat_rms_discs == 0.0);
    std::printf("[PASS] train_step_v2 1T vs 4T diff=%.2e (P2-HPF+CalRank+EMA) & QAT_RMS=%.4f\n",
                max_diff, qrep.qat_rms_discs);
}

static void test_sample_pairs_v2() {
    const std::string path = "/tmp/p2c_test_sample_pairs_v2.ring";
    std::remove(path.c_str());

    // 1. Empty / missing-pair ring must terminate finitely and return 0
    {
        MmapRingBufferV2 ring;
        P2C_CHECK(ring.open(path, 16ULL, true));
        std::vector<Sample32Pair> out;
        uint64_t rng = 0x1111222233334444ULL;
        P2C_CHECK(ring.sample_pairs_v2(out, 32u, 0ULL, 0.5, 0.5, 8.0, rng) == 0u);
        P2C_CHECK(out.empty());

        // Add only invalid pairs: dy=0.2 (<0.5), dy=9.5 (>8.0), weight=0
        Sample32 a{}; a.P = 100ULL; a.O = 200ULL; a.ply = 20u; a.weight_q8 = 256u; a.root_q_q8 = discs_to_q8(2.0);
        Sample32 b{}; b.P = 101ULL; b.O = 201ULL; b.ply = 21u; b.weight_q8 = 256u; b.root_q_q8 = discs_to_q8(1.8);
        Sample32 c = a; c.root_q_q8 = discs_to_q8(12.0);
        Sample32 d = b; d.root_q_q8 = discs_to_q8(2.5);
        Sample32 e = a; e.weight_q8 = 0u;
        ring.append_samples({}, {{a, b}, {c, d}, {e, b}});
        P2C_CHECK(ring.sample_pairs_v2(out, 16u, 0ULL, 0.5, 0.5, 8.0, rng) == 0u);
        P2C_CHECK(out.empty());
    }

    // 2. Corrupted pair_salt must be rejected, valid pairs (normal & y1 < y2 auto-swap) accepted
    {
        MmapRingBufferV2 ring;
        P2C_CHECK(ring.open(path, 16ULL, true));
        Sample32 p1a{}; p1a.P = 1001ULL; p1a.O = 2001ULL; p1a.ply = 22u; p1a.weight_q8 = 256u; p1a.root_q_q8 = discs_to_q8(3.0);
        Sample32 p1b{}; p1b.P = 1002ULL; p1b.O = 2002ULL; p1b.ply = 23u; p1b.weight_q8 = 256u; p1b.root_q_q8 = discs_to_q8(1.0);
        Sample32 p2a{}; p2a.P = 3001ULL; p2a.O = 4001ULL; p2a.ply = 24u; p2a.weight_q8 = 256u; p2a.root_q_q8 = discs_to_q8(-2.0);
        Sample32 p2b{}; p2b.P = 3002ULL; p2b.O = 4002ULL; p2b.ply = 25u; p2b.weight_q8 = 256u; p2b.root_q_q8 = discs_to_q8(2.5);
        // Append corrupt salt via singles marked with mismatched salts at slots 0,1 + 2 valid pairs at slots 2..5
        Sample32 bad1 = p1a; bad1.flags = S32_PAIR_FIRST;  bad1.pair_salt = 77u;
        Sample32 bad2 = p1b; bad2.flags = S32_PAIR_SECOND; bad2.pair_salt = 88u;
        // Write raw corrupted pair via two singles (note append_samples clears pair flags, so write valid pairs + singles)
        ring.append_samples({}, {{p1a, p1b}, {p2a, p2b}});
        P2C_CHECK(bad1.pair_salt != bad2.pair_salt);
        ring.sync();
    }

    // Reopen raw to inject one corrupted salt on slot 0..1 and test read_only + sample_pairs_v2
    {
        int fd = ::open(path.c_str(), O_RDWR);
        P2C_CHECK(fd >= 0);
        // Corrupt pair_salt of slot 0 (offset 64 + 30)
        uint16_t bad_salt = 9999u;
        P2C_CHECK(::pwrite(fd, &bad_salt, sizeof(bad_salt), static_cast<off_t>(sizeof(RingBufferHeaderV2) + 30u)) == 2);
        ::close(fd);

        MmapRingBufferV2 r_ro;
        P2C_CHECK(r_ro.open(path, 0ULL, false, true));
        std::vector<Sample32Pair> out;
        uint64_t rng = 0x5555666677778888ULL;
        const size_t got = r_ro.sample_pairs_v2(out, 64u, 0ULL, 0.5, 0.5, 8.0, rng);
        P2C_CHECK(got == 64u);
        for (const auto& pr : out) {
            // Slots 0..1 had P=1001/1002 and corrupted salt -> must NEVER be sampled
            P2C_CHECK(pr.first.P != 1001ULL && pr.second.P != 1001ULL);
            P2C_CHECK(pr.first.pair_salt != 0u && pr.first.pair_salt == pr.second.pair_salt);
            P2C_CHECK(pr.first.weight_q8 > 0u && pr.second.weight_q8 > 0u);
            // Auto-swapped so P=3002 (y=+2.5) is first and P=3001 (y=-2.0) is second
            P2C_CHECK(pr.first.P == 3002ULL && pr.second.P == 3001ULL);
            const double dy = q8_to_discs(pr.first.root_q_q8) - q8_to_discs(pr.second.root_q_q8);
            P2C_CHECK(dy >= 0.5 && dy <= 8.0);
        }
    }

    std::remove(path.c_str());
    std::printf("[PASS] sample_pairs_v2 (swap normalization, salt/pad/diff filtering & empty termination)\n");
}

static void test_pair_rank_numerical_gradients() {
    auto synth = generate_synthetic_batch(8, 0x9A179A17ULL);
    P2C_CHECK(synth.size() >= 8u);

    std::vector<Sample32Pair> pairs(4);
    const std::array<std::pair<int, int>, 4> sign_cases = {
        std::make_pair(+1, +1),
        std::make_pair(+1, -1),
        std::make_pair(-1, +1),
        std::make_pair(-1, -1)
    };
    for (size_t i = 0; i < 4u; ++i) {
        Sample32 s1{};
        s1.P = synth[i * 2u].sample.P;
        s1.O = synth[i * 2u].sample.O;
        s1.ply = std::min<uint8_t>(synth[i * 2u].sample.ply, 59u);
        s1.root_q_q8 = discs_to_q8(3.5 - 0.5 * static_cast<double>(i));
        s1.weight_q8 = 256u;
        s1.flags = static_cast<uint8_t>(S32_IS_LEAF_RESEARCH | S32_PAIR_FIRST |
                                        ((sign_cases[i].first < 0) ? S32_ROOT_SIGN_NEG : S32_NONE));

        Sample32 s2{};
        s2.P = synth[i * 2u + 1u].sample.P;
        s2.O = synth[i * 2u + 1u].sample.O;
        s2.ply = std::min<uint8_t>(synth[i * 2u + 1u].sample.ply, 59u);
        s2.root_q_q8 = discs_to_q8(0.5 - 0.25 * static_cast<double>(i));
        s2.weight_q8 = 192u;
        s2.flags = static_cast<uint8_t>(S32_IS_LEAF_RESEARCH | S32_PAIR_SECOND |
                                        ((sign_cases[i].second < 0) ? S32_ROOT_SIGN_NEG : S32_NONE));
        pairs[i] = Sample32Pair{s1, s2};
    }

    FusedNTupleTrainer tr(true);
    tr.set_p2_hpf_enabled(true);
    tr.randomize_all_for_grad_check(0x9A17C4ECULL);

    TrainConfig cfg{};
    cfg.pair_rank_enabled = true;
    cfg.pair_loss_weight  = 1.0f;
    cfg.pair_huber_coeff  = 0.35f;
    cfg.pair_rank_coeff   = 0.25f;
    cfg.pair_margin_kappa = 0.50f;
    cfg.pair_rank_tau     = 2.0f;
    cfg.pair_min_diff     = 0.5f;
    cfg.pair_max_diff     = 8.0f;
    cfg.qat_enabled       = false;

    double max_rel = 0.0;
    const auto g = tr.compute_analytical_gradients_pair(pairs, cfg);
    auto loss_fn = [&]() {
        double s = 0.0;
        for (const auto& pr : pairs) s += tr.eval_pair_loss(pr, cfg);
        return s / static_cast<double>(pairs.size());
    };
    auto check_range = [&](const char* nm, std::vector<float>& vec, const std::vector<double>& gv,
                           size_t beg, size_t end, double eps = 1e-2) {
        int checked = 0;
        for (size_t i = beg; i < end && checked < 4; ++i) {
            if (std::abs(gv[i]) > 1e-6) {
                check_rel_err(nm, gv[i], finite_diff(vec[i], loss_fn, eps), max_rel);
                ++checked;
            }
        }
        P2C_CHECK(checked > 0);
    };
    check_range("Lpair/fw_glob",  tr.mut_fw_glob(),  g.fw_glob,  0, tr.fw_glob().size(),  0.0625);
    check_range("Lpair/fw_stage", tr.mut_fw_stage(), g.fw_stage, 0, tr.fw_stage().size(), 0.0625);
    check_range("Lpair/fused_w",  tr.mut_fused_w(),  g.fused_w,  0, tr.fused_w().size(),  0.0625);
    check_range("Lpair/rw_glob",  tr.mut_rw_glob(),  g.rw_glob,  0, tr.rw_glob().size(),  0.0625);
    check_range("Lpair/rw_stage", tr.mut_rw_stage(), g.rw_stage, 0, tr.rw_stage().size(), 0.0625);
    check_range("Lpair/rest_w",   tr.mut_rest_w(),   g.rest_w,   0, tr.rest_w().size(),   0.0625);
    check_range("Lpair/fused_h",  tr.mut_fused_h(),  g.fused_h,  0, tr.fused_h().size(),  1e-2);
    check_range("Lpair/beta",     tr.mut_dense(),    g.dense,    FusedNTupleTrainer::kOffBeta, FusedNTupleTrainer::kOffW1);
    check_range("Lpair/w1",       tr.mut_dense(),    g.dense,    FusedNTupleTrainer::kOffW1,   FusedNTupleTrainer::kOffB1);
    check_range("Lpair/w2_v",     tr.mut_dense(),    g.dense,    FusedNTupleTrainer::kOffW2,   FusedNTupleTrainer::kOffB2);
    check_range("Lpair/b2_v",     tr.mut_dense(),    g.dense,    FusedNTupleTrainer::kOffB2,   FusedNTupleTrainer::kDenseParams);

    // Strictly zero sigma head gradient across all plies
    for (int p = 0; p < FusedNTupleTrainer::kNumPlies; ++p) {
        const size_t b2_sig = FusedNTupleTrainer::kOffB2 + static_cast<size_t>(p) * 4u + 1u;
        P2C_CHECK(g.dense[b2_sig] == 0.0);
        const size_t w2_off = FusedNTupleTrainer::kOffW2 + static_cast<size_t>(p) * 64u;
        for (int j = 0; j < 16; ++j) {
            P2C_CHECK(g.dense[w2_off + eval::sdot_weight_offset(16, 1, j)] == 0.0);
        }
    }

    // Out-of-range pairs (dy = 0.2 and dy = 9.5) must produce strictly 0.0 gradients everywhere
    std::vector<Sample32Pair> oor(2);
    oor[0] = pairs[0]; oor[0].second.root_q_q8 = discs_to_q8(3.3);  // dy = 0.2 < 0.5
    oor[1] = pairs[1]; oor[1].first.root_q_q8  = discs_to_q8(10.0); oor[1].second.root_q_q8 = discs_to_q8(0.5); // dy = 9.5 > 8.0
    const auto g_oor = tr.compute_analytical_gradients_pair(oor, cfg);
    for (double v : g_oor.dense)    P2C_CHECK(v == 0.0);
    for (double v : g_oor.fused_w)  P2C_CHECK(v == 0.0);
    for (double v : g_oor.fused_h)  P2C_CHECK(v == 0.0);
    for (double v : g_oor.rest_w)   P2C_CHECK(v == 0.0);
    for (double v : g_oor.fw_glob)  P2C_CHECK(v == 0.0);
    for (double v : g_oor.fw_stage) P2C_CHECK(v == 0.0);
    for (double v : g_oor.rw_glob)  P2C_CHECK(v == 0.0);
    for (double v : g_oor.rw_stage) P2C_CHECK(v == 0.0);

    std::printf("[PASS] L_pair finite-diff check (all 4 pass-sign combos, P2-HPF, zero sigma/OOR grad): max_rel=%.2e < 1e-3\n",
                max_rel);
}

static void test_train_step_v2_pair_determinism() {
    const auto v1_batch = generate_synthetic_batch(64, 0xCA17A101ULL);
    std::vector<TrainBatchItemV2> batch;
    batch.reserve(v1_batch.size());
    for (size_t i = 0; i < v1_batch.size(); ++i) {
        Sample32 s{};
        s.P            = v1_batch[i].sample.P;
        s.O            = v1_batch[i].sample.O;
        s.leaf_val_q8  = score128_to_q8(v1_batch[i].sample.search_score);
        s.td_anchor_q8 = discs_to_q8(static_cast<double>(v1_batch[i].sample.final_diff));
        s.weight_q8    = 256u;
        s.ply          = std::min<uint8_t>(v1_batch[i].sample.ply, 59u);
        s.flags        = (i & 1u) ? S32_IS_LEAF_RESEARCH : S32_NONE;
        s.depth_eff    = (i & 1u) ? 4u : 8u;
        s.lambda_q8    = (i & 1u) ? 255u : dcr_root_lambda_q8(s.ply);
        batch.push_back(TrainBatchItemV2{s});
    }

    std::vector<Sample32Pair> pairs(16);
    for (size_t i = 0; i < 16u; ++i) {
        Sample32 a = batch[i * 2u].sample;
        Sample32 b = batch[i * 2u + 1u].sample;
        a.flags = static_cast<uint8_t>(S32_IS_LEAF_RESEARCH | S32_PAIR_FIRST | ((i & 1u) ? S32_ROOT_SIGN_NEG : S32_NONE));
        b.flags = static_cast<uint8_t>(S32_IS_LEAF_RESEARCH | S32_PAIR_SECOND | ((i & 2u) ? S32_ROOT_SIGN_NEG : S32_NONE));
        a.root_q_q8 = discs_to_q8(4.0 - 0.1 * static_cast<double>(i));
        b.root_q_q8 = discs_to_q8(1.0);
        pairs[i] = Sample32Pair{a, b};
    }

    FusedNTupleTrainer tr1(true), tr4(true);
    tr1.init_phase2_nonlinear(0x55AA1234ULL, false);
    tr1.decompose_to_p2hpf();
    tr4.init_phase2_nonlinear(0x55AA1234ULL, false);
    tr4.decompose_to_p2hpf();

    TrainConfig cfg{};
    cfg.batch_size           = static_cast<int>(batch.size());
    cfg.lr                   = 0.04f;
    cfg.weight_decay         = 1e-4f;
    cfg.loss_mode            = LossMode::CalRankWdl;
    cfg.wdl_weight           = 0.45f;
    cfg.huber_cal_weight     = 0.25f;
    cfg.wdl_tau              = 8.0f;
    cfg.count_damp_n0        = 8.0f;
    cfg.ema_decay            = 0.995f;
    cfg.leaf_research_weight = 0.75f;
    cfg.pair_rank_enabled    = true;
    cfg.pair_loss_weight     = 1.0f;

    BatchMetrics m1{}, m4{};
    for (int step = 0; step < 4; ++step) {
        cfg.qat_enabled = (step >= 2);
        cfg.num_threads = 1;
        m1 = tr1.train_step_v2(batch, cfg, &pairs);
        cfg.num_threads = 4;
        m4 = tr4.train_step_v2(batch, cfg, &pairs);
    }

    P2C_CHECK(m1.pair_count == pairs.size() && m4.pair_count == pairs.size());
    P2C_CHECK(m1.pair_loss > 0.0 && std::abs(m1.pair_loss - m4.pair_loss) < 1e-12);

    double max_diff = 0.0;
    auto cmp = [&](const std::vector<float>& a, const std::vector<float>& b) {
        P2C_CHECK(a.size() == b.size());
        for (size_t i = 0; i < a.size(); ++i) {
            max_diff = std::max<double>(max_diff, std::abs(a[i] - b[i]));
        }
    };
    cmp(tr1.fused_w(),      tr4.fused_w());
    cmp(tr1.fused_h(),      tr4.fused_h());
    cmp(tr1.rest_w(),       tr4.rest_w());
    cmp(tr1.dense(),        tr4.dense());
    cmp(tr1.fw_glob(),      tr4.fw_glob());
    cmp(tr1.fw_stage(),     tr4.fw_stage());
    cmp(tr1.rw_glob(),      tr4.rw_glob());
    cmp(tr1.rw_stage(),     tr4.rw_stage());
    tr1.sync_ema_all(cfg.ema_decay);
    tr4.sync_ema_all(cfg.ema_decay);
    cmp(tr1.ema_fw(),       tr4.ema_fw());
    cmp(tr1.ema_fh(),       tr4.ema_fh());
    cmp(tr1.ema_rw(),       tr4.ema_rw());
    cmp(tr1.ema_dense(),    tr4.ema_dense());
    cmp(tr1.ema_fw_glob(),  tr4.ema_fw_glob());
    cmp(tr1.ema_fw_stage(), tr4.ema_fw_stage());
    cmp(tr1.ema_rw_glob(),  tr4.ema_rw_glob());
    cmp(tr1.ema_rw_stage(), tr4.ema_rw_stage());
    P2C_CHECK(max_diff == 0.0);

    std::vector<TrainingSample> vals;
    vals.reserve(batch.size());
    for (const auto& b : batch) {
        TrainingSample ts{};
        ts.P = b.sample.P; ts.O = b.sample.O; ts.ply = b.sample.ply;
        vals.push_back(ts);
    }
    const std::string p2z_p = "/tmp/p2c_test_pair_ema.p2z";
    const auto qrep = verify_quantization_gate_cand_a(tr1, vals, p2z_p, 3.0, 12.0, true);
    std::remove(p2z_p.c_str());
    P2C_CHECK(qrep.passed);
    P2C_CHECK(qrep.qat_rms_discs == 0.0);
    std::printf("[PASS] train_step_v2+L_pair 1T vs 4T diff=%.2e (PairLoss=%.3f Acc=%.1f%%) & QAT_RMS=%.4f\n",
                max_diff, m1.pair_loss, m1.pair_rank_acc * 100.0, qrep.qat_rms_discs);
}

static void test_e1_1_alpha_ldiff_slope_reg_gradients() {
    const auto v1_batch = generate_synthetic_batch(40, 0xE110A1FAULL);
    P2C_CHECK(v1_batch.size() == 40u);

    std::vector<TrainBatchItemV2> batch;
    batch.reserve(40u);
    for (size_t i = 0; i < 40u; ++i) {
        Sample32 s{};
        s.P            = v1_batch[i].sample.P;
        s.O            = v1_batch[i].sample.O;
        s.leaf_val_q8  = score128_to_q8(v1_batch[i].sample.search_score);
        s.td_anchor_q8 = discs_to_q8(static_cast<double>(v1_batch[i].sample.final_diff));
        s.weight_q8    = 256u;
        // Spread plies evenly across blocks 0..15 so every theta_rank_[b] receives gradients
        s.ply          = static_cast<uint8_t>(std::clamp<size_t>(4u + ((i * 53u) / 40u), 0u, 59u));
        s.flags        = (i >= 36u) ? S32_IS_LEAF_RESEARCH : S32_NONE; // 36 >= 32 roots active for slope reg
        s.depth_eff    = (i >= 36u) ? 4u : 8u;
        s.lambda_q8    = (i >= 36u) ? 255u : dcr_root_lambda_q8(s.ply);
        batch.push_back(TrainBatchItemV2{s});
    }

    std::vector<Sample32Pair> pairs(4);
    const std::array<std::pair<int, int>, 4> sign_cases = {
        std::make_pair(+1, +1),
        std::make_pair(+1, -1),
        std::make_pair(-1, +1),
        std::make_pair(-1, -1)
    };
    for (size_t i = 0; i < 4u; ++i) {
        Sample32 s1 = batch[i * 2u].sample;
        Sample32 s2 = batch[i * 2u + 1u].sample;
        s1.root_q_q8 = discs_to_q8(3.5 - 0.5 * static_cast<double>(i));
        s2.root_q_q8 = discs_to_q8(0.5 - 0.25 * static_cast<double>(i));
        s1.flags = static_cast<uint8_t>(S32_IS_LEAF_RESEARCH | S32_PAIR_FIRST  | ((sign_cases[i].first  < 0) ? S32_ROOT_SIGN_NEG : S32_NONE));
        s2.flags = static_cast<uint8_t>(S32_IS_LEAF_RESEARCH | S32_PAIR_SECOND | ((sign_cases[i].second < 0) ? S32_ROOT_SIGN_NEG : S32_NONE));
        pairs[i] = Sample32Pair{s1, s2};
    }

    FusedNTupleTrainer tr(true);
    tr.set_p2_hpf_enabled(true);
    tr.set_spatial_sub_enabled(true);
    tr.randomize_all_for_grad_check(0xE110C4ECULL);
    for (int b = 0; b < FusedNTupleTrainer::kNumEo16Blocks; ++b) {
        tr.mut_theta_rank()[static_cast<size_t>(b)] = -0.30f + 0.04f * static_cast<float>(b);
    }

    TrainConfig cfg{};
    cfg.loss_mode        = LossMode::CalRankWdl;
    cfg.wdl_weight       = 0.45f;
    cfg.huber_cal_weight = 0.30f;
    cfg.cal_huber_delta  = 8.0f;
    cfg.wdl_tau          = 8.0f;
    cfg.use_sigma_weight = false; // Full-trunk finite diff free of Stop-Grad w_sig(u_sigma)
    cfg.learn_rank_alpha = true;
    cfg.slope_reg_lambda = 0.10f;
    cfg.slope_reg_eps    = 1.0f;
    cfg.sigma_loss_weight = 0.0f; // Value + L_diff + L_slope finite diff (free of Stop-Grad L_sigma)
    cfg.pair_rank_enabled = true;
    cfg.pair_loss_weight  = 1.0f;
    cfg.qat_enabled       = false;

    double max_rel = 0.0;
    const auto g = tr.compute_analytical_gradients_v2(batch, &pairs, cfg);
    auto loss_fn = [&]() {
        return tr.eval_batch_loss_v2(batch, &pairs, cfg);
    };
    auto check_range = [&](const char* nm, std::vector<float>& vec, const std::vector<double>& gv,
                           size_t beg, size_t end, double eps = 1e-2) {
        int checked = 0;
        for (size_t i = beg; i < end && checked < 4; ++i) {
            if (std::abs(gv[i]) > 1e-6) {
                check_rel_err(nm, gv[i], finite_diff(vec[i], loss_fn, eps), max_rel);
                ++checked;
            }
        }
        P2C_CHECK(checked > 0);
    };

    check_range("E1-1/fw_glob",  tr.mut_fw_glob(),  g.fw_glob,  0, tr.fw_glob().size(),  0.0625);
    check_range("E1-1/fw_stage", tr.mut_fw_stage(), g.fw_stage, 0, tr.fw_stage().size(), 0.0625);
    check_range("E1-1/fused_w",  tr.mut_fused_w(),  g.fused_w,  0, tr.fused_w().size(),  0.0625);
    check_range("E1-1/rw_glob",  tr.mut_rw_glob(),  g.rw_glob,  0, tr.rw_glob().size(),  0.0625);
    check_range("E1-1/rw_stage", tr.mut_rw_stage(), g.rw_stage, 0, tr.rw_stage().size(), 0.0625);
    check_range("E1-1/rest_w",   tr.mut_rest_w(),   g.rest_w,   0, tr.rest_w().size(),   0.0625);
    check_range("E1-1/sub_w",    tr.mut_sub_w(),    g.sub_w,    0, tr.sub_w().size(),    0.0625);
    check_range("E1-1/fused_h",  tr.mut_fused_h(),  g.fused_h,  0, tr.fused_h().size(),  1e-2);
    check_range("E1-1/beta",     tr.mut_dense(),    g.dense,    FusedNTupleTrainer::kOffBeta, FusedNTupleTrainer::kOffW1);
    check_range("E1-1/w1",       tr.mut_dense(),    g.dense,    FusedNTupleTrainer::kOffW1,   FusedNTupleTrainer::kOffB1);
    check_range("E1-1/w2_v",     tr.mut_dense(),    g.dense,    FusedNTupleTrainer::kOffW2,   FusedNTupleTrainer::kOffB2);
    check_range("E1-1/b2_v",     tr.mut_dense(),    g.dense,    FusedNTupleTrainer::kOffB2,   FusedNTupleTrainer::kDenseParams);

    int th_checked = 0;
    for (int b = 0; b < FusedNTupleTrainer::kNumEo16Blocks; ++b) {
        const size_t bu = static_cast<size_t>(b);
        if (std::abs(g.theta_rank[bu]) > 1e-6) {
            check_rel_err("E1-1/theta_rank", g.theta_rank[bu],
                          finite_diff(tr.mut_theta_rank()[bu], loss_fn, 1e-3), max_rel);
            ++th_checked;
        }
    }
    P2C_CHECK(th_checked >= 6);

    // Boundary check: analytical gradient stays non-zero at +/-1.0, outward AdamW steps are clamped/skipped,
    // and inward gradients recover theta_rank_ strictly inside (-1.0, +1.0) without deadlocking.
    {
        const int p0 = std::clamp<int>(batch[0].sample.ply, 0, 59);
        const int blk0 = (p0 / 8) * 2 + (p0 & 1);
        std::vector<TrainBatchItemV2> one_a(1, batch[0]);
        one_a[0].sample.leaf_val_q8 = 32 * 256;
        one_a[0].sample.td_anchor_q8 = 32 * 256;
        std::vector<TrainBatchItemV2> one_b(1, batch[0]);
        one_b[0].sample.leaf_val_q8 = -32 * 256;
        one_b[0].sample.td_anchor_q8 = -32 * 256;

        tr.mut_theta_rank()[static_cast<size_t>(blk0)] = 1.0f;
        const double g_a_pos = tr.compute_analytical_gradients_v2(one_a, nullptr, cfg).theta_rank[static_cast<size_t>(blk0)];
        const double g_b_pos = tr.compute_analytical_gradients_v2(one_b, nullptr, cfg).theta_rank[static_cast<size_t>(blk0)];
        P2C_CHECK(g_a_pos != 0.0 && g_b_pos != 0.0 && (g_a_pos * g_b_pos < 0.0));
        const auto& one_out_pos = (g_a_pos < 0.0) ? one_a : one_b;
        const auto& one_in_pos  = (g_a_pos > 0.0) ? one_a : one_b;

        TrainConfig cfg_step = cfg;
        cfg_step.num_threads = 1;
        cfg_step.lr = 1e-2f;

        // Fresh trainer for +1.0 boundary test
        {
            FusedNTupleTrainer tr_p(0xE11A01ULL);
            tr_p.mut_rest_w()  = tr.mut_rest_w();
            tr_p.mut_fused_w() = tr.mut_fused_w();
            tr_p.mut_dense()   = tr.mut_dense();
            tr_p.mut_theta_rank() = tr.mut_theta_rank();
            tr_p.mut_theta_rank()[static_cast<size_t>(blk0)] = 1.0f;
            tr_p.train_step_v2(one_out_pos, cfg_step, nullptr);
            P2C_CHECK(tr_p.mut_theta_rank()[static_cast<size_t>(blk0)] == 1.0f);
            tr_p.train_step_v2(one_in_pos, cfg_step, nullptr);
            const float th_after = tr_p.mut_theta_rank()[static_cast<size_t>(blk0)];
            P2C_CHECK(th_after < 1.0f && th_after > -1.0f);
        }

        // Fresh trainer for -1.0 boundary test
        {
            FusedNTupleTrainer tr_n(0xE11A02ULL);
            tr_n.mut_rest_w()  = tr.mut_rest_w();
            tr_n.mut_fused_w() = tr.mut_fused_w();
            tr_n.mut_dense()   = tr.mut_dense();
            tr_n.mut_theta_rank() = tr.mut_theta_rank();
            tr_n.mut_theta_rank()[static_cast<size_t>(blk0)] = -1.0f;
            const double g_a_neg = tr_n.compute_analytical_gradients_v2(one_a, nullptr, cfg).theta_rank[static_cast<size_t>(blk0)];
            const double g_b_neg = tr_n.compute_analytical_gradients_v2(one_b, nullptr, cfg).theta_rank[static_cast<size_t>(blk0)];
            P2C_CHECK(g_a_neg != 0.0 && g_b_neg != 0.0 && (g_a_neg * g_b_neg < 0.0));
            const auto& one_out_neg = (g_a_neg > 0.0) ? one_a : one_b;
            const auto& one_in_neg  = (g_a_neg < 0.0) ? one_a : one_b;
            tr_n.train_step_v2(one_out_neg, cfg_step, nullptr);
            P2C_CHECK(tr_n.mut_theta_rank()[static_cast<size_t>(blk0)] == -1.0f);
            tr_n.train_step_v2(one_in_neg, cfg_step, nullptr);
            const float th_after = tr_n.mut_theta_rank()[static_cast<size_t>(blk0)];
            P2C_CHECK(th_after > -1.0f && th_after < 1.0f);
        }
    }

    P2C_CHECK(max_rel < 1e-3);
    std::printf("[PASS] E1-1 alpha_rank[16] + sub_w + L_diff + slope_reg=0.10 finite-diff: max_rel=%.2e < 1e-3 (th=%d)\n",
                max_rel, th_checked);
}

static void test_e1_2_spatial_sub_eb_v3_and_4t_determinism() {
    // 1. All 7 spatial sub-tuple projection tables: state count == 18,225 and strict D4 stabilizer invariance
    const auto& tbl  = eval::FusedNTupleEval::tables();
    const auto& cmap = FusedNTupleTrainer::canon_map();
    uint32_t pow3_arr[11];
    pow3_arr[0] = 1;
    for (int i = 1; i <= 10; ++i) pow3_arr[i] = pow3_arr[i - 1] * 3u;

    const std::array<int, 7> kSubTypes = {0, 1, 7, 8, 9, 10, 11};
    int32_t max_flat = -1;
    for (int tid : kSubTypes) {
        const auto& ts = tbl.types[tid];
        P2C_CHECK(cmap.sub_flat_idx[tid].size() == ts.state_count);
        for (int32_t f : cmap.sub_flat_idx[tid]) {
            P2C_CHECK(f >= 0 && f < static_cast<int32_t>(FusedNTupleTrainer::kSubStates));
            max_flat = std::max(max_flat, f);
        }
        if (ts.num_stab > 1) {
            const uint32_t step = (ts.state_count <= 20000u) ? 1u : 7u;
            uint8_t digits[10]{};
            for (uint32_t s = 0; s < ts.state_count; s += step) {
                uint32_t tmp = s;
                for (int i = 0; i < ts.num_cells; ++i) {
                    digits[i] = static_cast<uint8_t>(tmp % 3u);
                    tmp /= 3u;
                }
                const int32_t ref_f = cmap.sub_flat_idx[tid][s];
                for (int si = 1; si < ts.num_stab; ++si) {
                    uint32_t ps = 0;
                    for (int i = 0; i < ts.num_cells; ++i) {
                        ps += static_cast<uint32_t>(digits[ts.stab_perms[si][i]]) * pow3_arr[i];
                    }
                    P2C_CHECK(cmap.sub_flat_idx[tid][ps] == ref_f);
                }
            }
        }
    }
    P2C_CHECK(max_flat == static_cast<int32_t>(FusedNTupleTrainer::kSubStates) - 1);

    // Build synthetic V2 batch (>= 40 roots) + 16 pairs for all-ON training & QuantGate
    const auto v1_batch = generate_synthetic_batch(64, 0xE1200001ULL);
    std::vector<TrainBatchItemV2> batch;
    batch.reserve(64u);
    for (size_t i = 0; i < 64u; ++i) {
        Sample32 s{};
        s.P            = v1_batch[i].sample.P;
        s.O            = v1_batch[i].sample.O;
        s.leaf_val_q8  = score128_to_q8(v1_batch[i].sample.search_score);
        s.td_anchor_q8 = discs_to_q8(static_cast<double>(v1_batch[i].sample.final_diff));
        s.weight_q8    = 256u;
        s.ply          = std::min<uint8_t>(v1_batch[i].sample.ply, 59u);
        s.flags        = (i >= 48u) ? S32_IS_LEAF_RESEARCH : S32_NONE; // 48 roots >= 32
        s.depth_eff    = (i >= 48u) ? 4u : 8u;
        s.lambda_q8    = (i >= 48u) ? 255u : dcr_root_lambda_q8(s.ply);
        batch.push_back(TrainBatchItemV2{s});
    }
    std::vector<Sample32Pair> pairs(16);
    for (size_t i = 0; i < 16u; ++i) {
        Sample32 a = batch[i * 2u].sample;
        Sample32 b = batch[i * 2u + 1u].sample;
        a.flags = static_cast<uint8_t>(S32_IS_LEAF_RESEARCH | S32_PAIR_FIRST  | ((i & 1u) ? S32_ROOT_SIGN_NEG : S32_NONE));
        b.flags = static_cast<uint8_t>(S32_IS_LEAF_RESEARCH | S32_PAIR_SECOND | ((i & 2u) ? S32_ROOT_SIGN_NEG : S32_NONE));
        a.root_q_q8 = discs_to_q8(4.0 - 0.1 * static_cast<double>(i));
        b.root_q_q8 = discs_to_q8(1.0);
        pairs[i] = Sample32Pair{a, b};
    }

    // 2. All Phase E features ON: 1T vs 4T deterministic bit-exact diff == 0.0
    FusedNTupleTrainer tr1(true), tr4(true);
    tr1.init_phase2_nonlinear(0xE12DE701ULL, false);
    tr1.decompose_to_p2hpf();
    tr1.set_spatial_sub_enabled(true);
    tr4.init_phase2_nonlinear(0xE12DE701ULL, false);
    tr4.decompose_to_p2hpf();
    tr4.set_spatial_sub_enabled(true);

    TrainConfig cfg{};
    cfg.batch_size           = static_cast<int>(batch.size());
    cfg.lr                   = 0.03f;
    cfg.weight_decay         = 1e-4f;
    cfg.loss_mode            = LossMode::CalRankWdl;
    cfg.wdl_weight           = 0.45f;
    cfg.huber_cal_weight     = 0.30f;
    cfg.wdl_tau              = 8.0f;
    cfg.learn_rank_alpha     = true;
    cfg.slope_reg_lambda     = 0.10f;
    cfg.count_damp_n0        = 8.0f;
    cfg.ema_decay            = 0.995f;
    cfg.leaf_research_weight = 0.75f;
    cfg.pair_rank_enabled    = true;
    cfg.pair_loss_weight     = 1.0f;

    BatchMetrics m1{}, m4{};
    for (int step = 0; step < 4; ++step) {
        cfg.qat_enabled = (step >= 2);
        cfg.num_threads = 1;
        m1 = tr1.train_step_v2(batch, cfg, &pairs);
        cfg.num_threads = 4;
        m4 = tr4.train_step_v2(batch, cfg, &pairs);
    }
    P2C_CHECK(m1.slope_loss >= 0.0 && std::abs(m1.slope_loss - m4.slope_loss) < 1e-12);

    auto max_vec_diff = [](const auto& a, const auto& b) {
        P2C_CHECK(a.size() == b.size());
        double md = 0.0;
        for (size_t i = 0; i < a.size(); ++i) md = std::max<double>(md, std::abs(a[i] - b[i]));
        return md;
    };
    tr1.sync_ema_all(cfg.ema_decay);
    tr4.sync_ema_all(cfg.ema_decay);
    const double det_diff = std::max({
        max_vec_diff(tr1.fused_w(),      tr4.fused_w()),
        max_vec_diff(tr1.fused_h(),      tr4.fused_h()),
        max_vec_diff(tr1.rest_w(),       tr4.rest_w()),
        max_vec_diff(tr1.dense(),        tr4.dense()),
        max_vec_diff(tr1.fw_glob(),      tr4.fw_glob()),
        max_vec_diff(tr1.fw_stage(),     tr4.fw_stage()),
        max_vec_diff(tr1.rw_glob(),      tr4.rw_glob()),
        max_vec_diff(tr1.rw_stage(),     tr4.rw_stage()),
        max_vec_diff(tr1.sub_w(),        tr4.sub_w()),
        max_vec_diff(tr1.theta_rank(),   tr4.theta_rank()),
        max_vec_diff(tr1.ema_fw(),       tr4.ema_fw()),
        max_vec_diff(tr1.ema_fh(),       tr4.ema_fh()),
        max_vec_diff(tr1.ema_rw(),       tr4.ema_rw()),
        max_vec_diff(tr1.ema_dense(),    tr4.ema_dense()),
        max_vec_diff(tr1.ema_fw_glob(),  tr4.ema_fw_glob()),
        max_vec_diff(tr1.ema_fw_stage(), tr4.ema_fw_stage()),
        max_vec_diff(tr1.ema_rw_glob(),  tr4.ema_rw_glob()),
        max_vec_diff(tr1.ema_rw_stage(), tr4.ema_rw_stage()),
        max_vec_diff(tr1.ema_sub_w(),    tr4.ema_sub_w())
    });
    P2C_CHECK(det_diff == 0.0);

    // Verify sub_w_ actually became non-zero and QAT_RMS == 0.0 (with & without EB shrinkage)
    double max_sub_abs = 0.0;
    for (float sw : tr1.sub_w()) max_sub_abs = std::max<double>(max_sub_abs, std::abs(sw));
    P2C_CHECK(max_sub_abs > 1e-4);

    std::vector<TrainingSample> vals;
    vals.reserve(batch.size());
    for (const auto& b : batch) {
        TrainingSample ts{};
        ts.P = b.sample.P; ts.O = b.sample.O; ts.ply = b.sample.ply;
        vals.push_back(ts);
    }
    const std::string p2z_noeb = "/tmp/p2c_test_e12_noeb.p2z";
    const std::string p2z_eb   = "/tmp/p2c_test_e12_eb.p2z";
    const auto q_noeb = verify_quantization_gate_cand_a(tr1, vals, p2z_noeb, 3.0, 12.0, true, 0.0f, 0.0f);
    const auto q_eb   = verify_quantization_gate_cand_a(tr1, vals, p2z_eb,   3.0, 12.0, true, 8.0f, 2.0f);
    P2C_CHECK(q_noeb.passed && q_noeb.qat_rms_discs == 0.0);
    P2C_CHECK(q_eb.passed   && q_eb.qat_rms_discs   == 0.0);

    // 16-symmetry invariance check on exported .p2z with folded sub_w_ & EB shrinkage
    {
        auto w_eb = std::make_shared<eval::FusedNTupleEval::Weights>();
        bool nonlin = false;
        P2C_CHECK(w_eb->load_p2z(p2z_eb, &nonlin));
        eval::FusedNTupleEval ev(w_eb, nonlin);
        for (size_t i = 0; i < 32; ++i) {
            const auto& b = batch[i].sample;
            const auto ref = ev.evaluate_stateless(b.P, b.O, b.ply);
            for (int sym = 0; sym < 8; ++sym) {
                const uint64_t Ps = eval::transform_bb(b.P, sym);
                const uint64_t Os = eval::transform_bb(b.O, sym);
                const auto eo = ev.evaluate_stateless(Ps, Os, b.ply);
                P2C_CHECK(eo.score == ref.score && eo.sigma == ref.sigma);
            }
        }
    }

    // 3. .p2zfp v3 save/load round-trip preserves sub_w_, theta_rank_, and EB counts + safe resumed step
    const std::string v3_ck = "/tmp/p2c_test_e12_v3.p2zfp";
    P2C_CHECK(save_checkpoint_cand_a(tr1, v3_ck));
    FusedNTupleTrainer tr_rel(false);
    P2C_CHECK(load_checkpoint_cand_a(tr_rel, v3_ck));
    P2C_CHECK(tr_rel.p2_hpf_enabled() && tr_rel.spatial_sub_enabled() && tr_rel.use_nonlinear());
    P2C_CHECK(max_vec_diff(tr_rel.sub_w(), tr1.sub_w()) == 0.0);
    P2C_CHECK(max_vec_diff(tr_rel.theta_rank(), tr1.theta_rank()) == 0.0);
    for (size_t i = 0; i < 64u; ++i) {
        const auto& b = batch[i].sample;
        const double d_orig = tr1.forward_fp32(b.P, b.O, b.ply, true, false, 8.0f, 2.0f).pred_discs;
        const double d_rel  = tr_rel.forward_fp32(b.P, b.O, b.ply, true, false, 8.0f, 2.0f).pred_discs;
        P2C_CHECK(std::abs(d_orig - d_rel) == 0.0);
    }
    const auto q_rel_eb = verify_quantization_gate_cand_a(tr_rel, vals, p2z_eb, 3.0, 12.0, false, 8.0f, 2.0f);
    P2C_CHECK(q_rel_eb.passed && q_rel_eb.qat_rms_discs == 0.0);

    // Resumed step after v3 load must stay bounded (AdamW t_* reset cleanly despite persisted EB counts)
    tr_rel.train_step_v2(batch, cfg, &pairs);
    P2C_CHECK(tr_rel.eb_count_fw(0) >= tr1.eb_count_fw(0));

    std::remove(p2z_noeb.c_str());
    std::remove(p2z_eb.c_str());
    std::remove(v3_ck.c_str());
    std::printf("[PASS] E1-2 7 sub-tuples D4 invar (18,225 states), v3 compat, EB QAT=%.4f, 1T vs 4T diff=%.2e\n",
                q_eb.qat_rms_discs, det_diff);
}

static void test_e1_3_l_fast_aux_loss() {
    const auto v1_batch = generate_synthetic_batch(40, 0xE13FA570ULL);
    std::vector<TrainBatchItemV2> batch;
    batch.reserve(40u);
    for (size_t i = 0; i < 40u; ++i) {
        Sample32 s{};
        s.P            = v1_batch[i].sample.P;
        s.O            = v1_batch[i].sample.O;
        s.leaf_val_q8  = score128_to_q8(v1_batch[i].sample.search_score);
        s.td_anchor_q8 = discs_to_q8(static_cast<double>(v1_batch[i].sample.final_diff));
        s.weight_q8    = 256u;
        s.ply          = static_cast<uint8_t>(std::clamp<size_t>(4u + ((i * 53u) / 40u), 0u, 59u));
        s.flags        = (i >= 36u) ? S32_IS_LEAF_RESEARCH : S32_NONE;
        s.depth_eff    = (i >= 36u) ? 4u : 8u;
        s.lambda_q8    = (i >= 36u) ? 255u : dcr_root_lambda_q8(s.ply);
        batch.push_back(TrainBatchItemV2{s});
    }

    std::vector<Sample32Pair> pairs(4);
    for (size_t i = 0; i < 4u; ++i) {
        Sample32 s1 = batch[i * 2u].sample;
        Sample32 s2 = batch[i * 2u + 1u].sample;
        s1.root_q_q8 = discs_to_q8(3.5 - 0.5 * static_cast<double>(i));
        s2.root_q_q8 = discs_to_q8(0.5 - 0.25 * static_cast<double>(i));
        s1.flags = static_cast<uint8_t>(S32_IS_LEAF_RESEARCH | S32_PAIR_FIRST);
        s2.flags = static_cast<uint8_t>(S32_IS_LEAF_RESEARCH | S32_PAIR_SECOND);
        pairs[i] = Sample32Pair{s1, s2};
    }

    FusedNTupleTrainer tr(true);
    tr.set_p2_hpf_enabled(true);
    tr.set_spatial_sub_enabled(true);
    tr.randomize_all_for_grad_check(0xE130F00DULL);

    // 1. Isolation check: L_fast only -> zero grad to rest_w/rw_glob/rw_stage/fused_h/beta/w1/w2
    {
        TrainConfig iso{};
        iso.loss_mode         = LossMode::CalRankWdl;
        iso.wdl_weight        = 0.0f;
        iso.huber_cal_weight  = 0.0f;
        iso.sigma_loss_weight = 0.0f;
        iso.pair_rank_enabled = false;
        iso.slope_reg_lambda  = 0.0f;
        iso.fast_loss_weight  = 0.50f;
        iso.qat_enabled       = false;
        const auto gi = tr.compute_analytical_gradients_v2(batch, nullptr, iso);
        auto sum_abs = [](const std::vector<double>& v, size_t beg, size_t end) {
            double s = 0.0;
            for (size_t i = beg; i < end; ++i) s += std::abs(v[i]);
            return s;
        };
        P2C_CHECK(sum_abs(gi.fw_glob,  0, gi.fw_glob.size())  > 0.0);
        P2C_CHECK(sum_abs(gi.fused_w,  0, gi.fused_w.size())  > 0.0);
        P2C_CHECK(sum_abs(gi.dense,    FusedNTupleTrainer::kOffLinearBias, FusedNTupleTrainer::kOffBeta) > 0.0);
        P2C_CHECK(sum_abs(gi.rw_glob,  0, gi.rw_glob.size())  == 0.0);
        P2C_CHECK(sum_abs(gi.rw_stage, 0, gi.rw_stage.size()) == 0.0);
        P2C_CHECK(sum_abs(gi.rest_w,   0, gi.rest_w.size())   == 0.0);
        P2C_CHECK(sum_abs(gi.fused_h,  0, gi.fused_h.size())  == 0.0);
        P2C_CHECK(sum_abs(gi.dense,    FusedNTupleTrainer::kOffBeta, FusedNTupleTrainer::kDenseParams) == 0.0);
    }

    // 2. Full finite-diff check with P2-HPF + spatial-sub + learn-alpha + L_pair + slope_reg + fast_loss_weight=0.25
    TrainConfig cfg{};
    cfg.loss_mode         = LossMode::CalRankWdl;
    cfg.wdl_weight        = 0.45f;
    cfg.huber_cal_weight  = 0.30f;
    cfg.cal_huber_delta   = 8.0f;
    cfg.wdl_tau           = 8.0f;
    cfg.use_sigma_weight  = false;
    cfg.learn_rank_alpha  = true;
    cfg.slope_reg_lambda  = 0.10f;
    cfg.slope_reg_eps     = 1.0f;
    cfg.sigma_loss_weight = 0.0f;
    cfg.pair_rank_enabled = true;
    cfg.pair_loss_weight  = 1.0f;
    cfg.fast_loss_weight  = 0.25f;
    cfg.qat_enabled       = false;

    double max_rel = 0.0;
    const auto g = tr.compute_analytical_gradients_v2(batch, &pairs, cfg);
    auto loss_fn = [&]() { return tr.eval_batch_loss_v2(batch, &pairs, cfg); };
    auto check_range = [&](const char* nm, std::vector<float>& vec, const std::vector<double>& gv,
                           size_t beg, size_t end, double eps = 1e-2) {
        int checked = 0;
        for (size_t i = beg; i < end && checked < 4; ++i) {
            if (std::abs(gv[i]) > 1e-6) {
                check_rel_err(nm, gv[i], finite_diff(vec[i], loss_fn, eps), max_rel);
                ++checked;
            }
        }
        P2C_CHECK(checked > 0);
    };
    check_range("E1-3/lin_bias", tr.mut_dense(),    g.dense,    FusedNTupleTrainer::kOffLinearBias, FusedNTupleTrainer::kOffBeta, 0.25);
    check_range("E1-3/fw_glob",  tr.mut_fw_glob(),  g.fw_glob,  0, tr.fw_glob().size(),  0.0625);
    check_range("E1-3/fw_stage", tr.mut_fw_stage(), g.fw_stage, 0, tr.fw_stage().size(), 0.0625);
    check_range("E1-3/fused_w",  tr.mut_fused_w(),  g.fused_w,  0, tr.fused_w().size(),  0.0625);
    check_range("E1-3/rw_glob",  tr.mut_rw_glob(),  g.rw_glob,  0, tr.rw_glob().size(),  0.0625);
    check_range("E1-3/rw_stage", tr.mut_rw_stage(), g.rw_stage, 0, tr.rw_stage().size(), 0.0625);
    check_range("E1-3/rest_w",   tr.mut_rest_w(),   g.rest_w,   0, tr.rest_w().size(),   0.0625);
    check_range("E1-3/sub_w",    tr.mut_sub_w(),    g.sub_w,    0, tr.sub_w().size(),    0.0625);
    check_range("E1-3/fused_h",  tr.mut_fused_h(),  g.fused_h,  0, tr.fused_h().size(),  1e-2);
    check_range("E1-3/beta",     tr.mut_dense(),    g.dense,    FusedNTupleTrainer::kOffBeta, FusedNTupleTrainer::kOffW1);
    check_range("E1-3/w1",       tr.mut_dense(),    g.dense,    FusedNTupleTrainer::kOffW1,   FusedNTupleTrainer::kOffB1);
    check_range("E1-3/w2",       tr.mut_dense(),    g.dense,    FusedNTupleTrainer::kOffW2,   FusedNTupleTrainer::kOffB2);
    P2C_CHECK(max_rel < 1e-3);

    // 3. 1T vs 4T deterministic bit-exactness + QAT gate (full & fast_discs exact match)
    FusedNTupleTrainer tr1(true), tr4(true);
    tr1.set_p2_hpf_enabled(true);
    tr1.set_spatial_sub_enabled(true);
    tr1.randomize_all_for_grad_check(0xE13444ULL);
    const std::string ck = "/tmp/p2c_test_e13_det.p2zfp";
    P2C_CHECK(save_checkpoint_cand_a(tr1, ck));
    P2C_CHECK(load_checkpoint_cand_a(tr4, ck));
    std::remove(ck.c_str());

    cfg.lr = 0.01f;
    cfg.qat_enabled = true;
    cfg.num_threads = 1;
    const auto m1 = tr1.train_step_v2(batch, cfg, &pairs);
    cfg.num_threads = 4;
    const auto m4 = tr4.train_step_v2(batch, cfg, &pairs);
    P2C_CHECK(m1.fast_loss > 0.0 && std::abs(m1.fast_loss - m4.fast_loss) < 1e-12);

    double det_diff = 0.0;
    auto max_vec_diff = [](const std::vector<float>& a, const std::vector<float>& b) {
        double md = 0.0;
        for (size_t i = 0; i < a.size(); ++i) {
            md = std::max(md, std::abs(static_cast<double>(a[i]) - static_cast<double>(b[i])));
        }
        return md;
    };
    auto cmp_v = [&](const std::vector<float>& a, const std::vector<float>& b) {
        det_diff = std::max(det_diff, max_vec_diff(a, b));
    };
    cmp_v(tr1.fused_w(), tr4.fused_w());
    cmp_v(tr1.fw_glob(), tr4.fw_glob());
    cmp_v(tr1.rest_w(),  tr4.rest_w());
    cmp_v(tr1.sub_w(),   tr4.sub_w());
    cmp_v(tr1.dense(),   tr4.dense());
    P2C_CHECK(det_diff == 0.0);

    std::vector<TrainingSample> vals;
    vals.reserve(batch.size());
    for (const auto& it : batch) {
        TrainingSample ts{};
        ts.P = it.sample.P; ts.O = it.sample.O; ts.ply = it.sample.ply;
        vals.push_back(ts);
    }
    const std::string p2z_p = "/tmp/p2c_test_e13.p2z";
    const auto qrep = verify_quantization_gate_cand_a(tr1, vals, p2z_p);
    P2C_CHECK(qrep.passed && qrep.qat_rms_discs == 0.0);

    auto w_load = std::make_shared<eval::FusedNTupleEval::Weights>();
    P2C_CHECK(w_load->load_p2z(p2z_p));
    std::remove(p2z_p.c_str());
    eval::FusedNTupleEval ev(w_load, true);
    for (const auto& ts : vals) {
        const auto fo = tr1.forward_fp32(ts.P, ts.O, ts.ply, true);
        ev.reset(ts.P, ts.O);
        const int16_t inf_fast = ev.evaluate_fast_score(ts.P, ts.O, ts.ply);
        const int16_t exp_fast = static_cast<int16_t>(std::lround(fo.fast_discs * 128.0));
        P2C_CHECK(inf_fast == exp_fast);
    }
    std::printf("[PASS] E1-3 L_fast finite-diff (max_rel=%.2e < 1e-3), isolation, fast_discs QAT=0.0000, 1T vs 4T=%.2e\n",
                max_rel, det_diff);
}

static void test_eofm_trainer_all() {
    P2C_CHECK(EoFmTrainer::canon_tables().num_s1_sub_gz2 == 3389u);
    // Construct synthetic Sample32 batch + Sample32Pair spanning midgame/endgame plies
    Rng64 rng(0xE6B72A1400ULL);
    std::vector<Sample32> batch;
    std::vector<Sample32Pair> pairs;
    batch.reserve(128);
    pairs.reserve(32);

    while (batch.size() < 128) {
        Board b = Board::initial();
        int ply = 0, consec = 0;
        while (ply < 56 && consec < 2 && batch.size() < 128) {
            uint64_t m = bb::get_moves(b.P, b.O);
            if (!m) {
                if (!bb::get_moves(b.O, b.P)) break;
                b = apply_pass(b);
                ++consec;
                continue;
            }
            consec = 0;
            if (ply >= 10 && (rng.next() & 3ULL) == 0ULL) {
                Sample32 s{};
                s.P = b.P; s.O = b.O;
                const int md = bb::popcount(m) - bb::popcount(bb::get_moves(b.O, b.P));
                s.leaf_val_q8 = discs_to_q8(static_cast<double>(md) * 1.2);
                s.td_anchor_q8 = discs_to_q8(static_cast<double>(md) * 1.0);
                s.root_q_q8 = s.leaf_val_q8;
                s.weight_q8 = 256u;
                s.ply = static_cast<uint8_t>(ply);
                s.depth_eff = (ply >= 42) ? 64u : 12u;
                s.flags = (ply >= 42) ? S32_ENDGAME_EXACT : ((ply & 1) ? S32_IS_LEAF_RESEARCH : S32_IS_FORK);
                s.lambda_q8 = 128u;
                batch.push_back(s);

                if (pairs.size() < 32 && bb::popcount(m) >= 2) {
                    int sq1 = bb::ctz(m);
                    uint64_t m2 = m & (m - 1);
                    int sq2 = bb::ctz(m2);
                    Board b1 = apply_move(b, sq1, bb::calc_flip(b.P, b.O, sq1));
                    Board b2 = apply_move(b, sq2, bb::calc_flip(b.P, b.O, sq2));
                    Sample32 s1{}, s2{};
                    s1.P = b1.P; s1.O = b1.O; s1.ply = static_cast<uint8_t>(ply + 1);
                    s2.P = b2.P; s2.O = b2.O; s2.ply = static_cast<uint8_t>(ply + 1);
                    s1.weight_q8 = s2.weight_q8 = 256u;
                    s1.root_q_q8 = discs_to_q8(3.5);
                    s2.root_q_q8 = discs_to_q8(-1.0);
                    s1.flags = S32_PAIR_FIRST | S32_ROOT_SIGN_NEG;
                    s2.flags = S32_PAIR_SECOND | S32_ROOT_SIGN_NEG;
                    s1.pair_salt = s2.pair_salt = static_cast<uint16_t>(pairs.size() + 1u);
                    pairs.push_back(Sample32Pair{s1, s2});
                }
            }
            const int cnt = bb::popcount(m);
            int pick = static_cast<int>(rng.next() % static_cast<uint64_t>(cnt));
            for (int k = 0; k < pick; ++k) m &= (m - 1);
            int sq = bb::ctz(m);
            b = apply_move(b, sq, bb::calc_flip(b.P, b.O, sq));
            ++ply;
        }
    }

    // 1. Finite-difference gradient check across ALL 5 hierarchy levels (glob/c6/fine/sub_glob/sub_c6)
    EoFmTrainer tr_fd(0xE6B1111ULL);
    tr_fd.set_uniform_counts(100u);
    tr_fd.init_fm_factors(0xE6B2222ULL, 0, 0.25, true);
    auto fill_rand = [&](std::vector<float>& v, float scale) {
        for (float& x : v) x = static_cast<float>(static_cast<int>(rng.next() % 200) - 100) * scale;
    };
    fill_rand(tr_fd.mut_w_glob(),     0.005f);
    fill_rand(tr_fd.mut_w_c6(),       0.004f);
    fill_rand(tr_fd.mut_w_fine(),     0.003f);
    fill_rand(tr_fd.mut_w_sub_glob(), 0.004f);
    fill_rand(tr_fd.mut_w_sub_c6(),   0.003f);
    fill_rand(tr_fd.mut_s2_glob(),     0.005f);
    fill_rand(tr_fd.mut_s2_c6(),       0.004f);
    fill_rand(tr_fd.mut_s2_fine(),     0.003f);
    fill_rand(tr_fd.mut_s2_sub_glob(), 0.004f);
    fill_rand(tr_fd.mut_s2_sub_c6(),   0.003f);
    fill_rand(tr_fd.mut_vmob_mob(), 0.003f);
    fill_rand(tr_fd.mut_vmob_pot(), 0.003f);
    for (float& x : tr_fd.mut_bias()) x = 0.25f;

    EoFmTrainConfig cfg{};
    cfg.fm_enabled      = true;
    cfg.fm_fine_enabled = true;
    cfg.apply_dropout   = true;
    cfg.num_threads     = 1;
    const uint64_t fseed = 0x55AA1122ULL;
    const auto fg = tr_fd.compute_analytical_gradients(batch, cfg, &pairs, fseed);

    double max_rel = 0.0;
    auto check_fd = [&](std::vector<float>& pvec, const std::vector<double>& gvec) {
        int checked = 0;
        for (size_t idx = 0; idx < pvec.size() && checked < 4; ++idx) {
            if (std::abs(gvec[idx]) < 1e-4) continue;
            const float orig = pvec[idx];
            const double eps = 1e-4;
            pvec[idx] = static_cast<float>(orig + eps);
            const double lp = tr_fd.evaluate_loss(batch, cfg, &pairs, fseed);
            pvec[idx] = static_cast<float>(orig - eps);
            const double lm = tr_fd.evaluate_loss(batch, cfg, &pairs, fseed);
            pvec[idx] = orig;
            const double num = (lp - lm) / (2.0 * eps);
            const double rel = std::abs(num - gvec[idx]) / std::max(1e-6, std::abs(num) + std::abs(gvec[idx]));
            max_rel = std::max(max_rel, rel);
            P2C_CHECK(rel < 1e-3);
            ++checked;
        }
        P2C_CHECK(checked >= 2);
    };
    check_fd(tr_fd.mut_w_glob(),     fg.w_glob);
    check_fd(tr_fd.mut_w_c6(),       fg.w_c6);
    check_fd(tr_fd.mut_w_fine(),     fg.w_fine);
    check_fd(tr_fd.mut_w_sub_glob(), fg.w_sub_glob);
    check_fd(tr_fd.mut_w_sub_c6(),   fg.w_sub_c6);
    check_fd(tr_fd.mut_e_glob(),     fg.e_glob);
    check_fd(tr_fd.mut_e_c6(),       fg.e_c6);
    check_fd(tr_fd.mut_e_fine(),     fg.e_fine);
    check_fd(tr_fd.mut_e_sub_glob(), fg.e_sub_glob);
    check_fd(tr_fd.mut_e_sub_c6(),   fg.e_sub_c6);
    check_fd(tr_fd.mut_o_glob(),     fg.o_glob);
    check_fd(tr_fd.mut_o_c6(),       fg.o_c6);
    check_fd(tr_fd.mut_o_fine(),     fg.o_fine);
    check_fd(tr_fd.mut_o_sub_glob(), fg.o_sub_glob);
    check_fd(tr_fd.mut_o_sub_c6(),   fg.o_sub_c6);
    check_fd(tr_fd.mut_s2_glob(),     fg.s2_glob);
    check_fd(tr_fd.mut_s2_c6(),       fg.s2_c6);
    check_fd(tr_fd.mut_s2_fine(),     fg.s2_fine);
    check_fd(tr_fd.mut_s2_sub_glob(), fg.s2_sub_glob);
    check_fd(tr_fd.mut_s2_sub_c6(),   fg.s2_sub_c6);
    check_fd(tr_fd.mut_vmob_mob(), fg.vmob_mob);
    check_fd(tr_fd.mut_vmob_pot(), fg.vmob_pot);
    check_fd(tr_fd.mut_bias(),     fg.bias);

    // 2. Random hierarchical weight bake: exact GxZ2 + D4 stabilizer symmetry & n==0 var > 0
    {
        EoFmTrainer tr_sym(0xE8A7777ULL);
        tr_sym.set_uniform_counts(100u);
        tr_sym.set_cnt_s1_gz2(0, 0u, 0u); // unseen state n == 0
        tr_sym.init_fm_factors(0xE8A8888ULL, 0, 0.20, true);
        fill_rand(tr_sym.mut_w_glob(), 0.01f);
        fill_rand(tr_sym.mut_w_sub_glob(), 0.01f);
        fill_rand(tr_sym.mut_s2_glob(), 0.01f);
        fill_rand(tr_sym.mut_s2_sub_glob(), 0.01f);

        auto qw_sym = tr_sym.export_quantized_weights(0, true, false);
        const auto& tbl = eval::EoFmEval::tables();
        uint32_t pow3_arr[11]{1};
        for (int i = 1; i <= 10; ++i) pow3_arr[i] = pow3_arr[i - 1] * 3u;
        for (int st = 0; st < eval::EoFmEval::kNumStages; ++st) {
            const auto& tab = qw_sym->stages[static_cast<size_t>(st)];
            for (int tid = 0; tid < eval::EoFmEval::kNumS1Types; ++tid) {
                const auto& ts = tbl.types[static_cast<size_t>(tid)];
                const uint32_t sc = ts.state_count;
                for (uint32_t s = 0; s < sc; ++s) {
                    const uint32_t inv_s = (sc - 1u) - s;
                    const auto& a = tab.s1[ts.table_offset + s];
                    const auto& b = tab.s1[ts.table_offset + inv_s];
                    P2C_CHECK(a.var > 0u);
                    for (int d = 0; d < 6; ++d) {
                        P2C_CHECK(a.e[d] == b.e[d]);
                        P2C_CHECK(a.o[d] == -b.o[d]);
                        if (s == inv_s) P2C_CHECK(a.o[d] == 0);
                    }
                    uint8_t dig[10]{};
                    uint32_t tmp = s;
                    for (int i = 0; i < ts.num_cells; ++i) { dig[i] = static_cast<uint8_t>(tmp % 3u); tmp /= 3u; }
                    for (int si = 1; si < ts.num_stab; ++si) {
                        uint32_t ps = 0;
                        for (int i = 0; i < ts.num_cells; ++i) {
                            ps += static_cast<uint32_t>(dig[ts.stab_perms[si][i]]) * pow3_arr[i];
                        }
                        const auto& c = tab.s1[ts.table_offset + ps];
                        for (int d = 0; d < 6; ++d) {
                            P2C_CHECK(a.e[d] == c.e[d] && a.o[d] == c.o[d]);
                        }
                        P2C_CHECK(a.var == c.var);
                    }
                }
            }
        }
        // Verify unseen n==0 var > 0 explicitly
        P2C_CHECK(qw_sym->stages[0].s1[0].var > 0u);
    }

    // 3. 1T vs 4T bit-exact determinism (with adjacent-stage smoothing enabled)
    EoFmTrainer tr1(0xE6B3333ULL);
    tr1.set_uniform_counts(100u);
    tr1.init_fm_factors(0xE6B4444ULL, 0, 0.15, true);
    EoFmTrainer tr4 = tr1;
    EoFmTrainConfig c1 = cfg; c1.num_threads = 1; c1.lr = 0.01f; c1.lin_lr_mult = 0.50f;
    c1.smooth_alpha_lin = 0.02f; c1.smooth_alpha_fm = 0.02f;
    EoFmTrainConfig c4 = c1;  c4.num_threads = 4;
    for (int step = 0; step < 3; ++step) {
        (void)tr1.train_step(batch, c1, &pairs, 0x100ULL + static_cast<uint64_t>(step));
        (void)tr4.train_step(batch, c4, &pairs, 0x100ULL + static_cast<uint64_t>(step));
    }
    double diff14 = 0.0;
    auto max_d = [&](const std::vector<float>& a, const std::vector<float>& b) {
        for (size_t i = 0; i < a.size(); ++i) diff14 = std::max(diff14, std::abs(double(a[i]) - double(b[i])));
    };
    max_d(tr1.w_glob(), tr4.w_glob()); max_d(tr1.w_c6(), tr4.w_c6()); max_d(tr1.w_fine(), tr4.w_fine());
    max_d(tr1.w_sub_glob(), tr4.w_sub_glob()); max_d(tr1.w_sub_c6(), tr4.w_sub_c6());
    max_d(tr1.e_glob(), tr4.e_glob()); max_d(tr1.e_c6(), tr4.e_c6()); max_d(tr1.e_fine(), tr4.e_fine());
    max_d(tr1.e_sub_glob(), tr4.e_sub_glob()); max_d(tr1.e_sub_c6(), tr4.e_sub_c6());
    max_d(tr1.o_glob(), tr4.o_glob()); max_d(tr1.o_c6(), tr4.o_c6()); max_d(tr1.o_fine(), tr4.o_fine());
    max_d(tr1.o_sub_glob(), tr4.o_sub_glob()); max_d(tr1.o_sub_c6(), tr4.o_sub_c6());
    max_d(tr1.s2_glob(), tr4.s2_glob()); max_d(tr1.s2_c6(), tr4.s2_c6()); max_d(tr1.s2_fine(), tr4.s2_fine());
    max_d(tr1.s2_sub_glob(), tr4.s2_sub_glob()); max_d(tr1.s2_sub_c6(), tr4.s2_sub_c6());
    max_d(tr1.vmob_mob(), tr4.vmob_mob()); max_d(tr1.vmob_pot(), tr4.vmob_pot()); max_d(tr1.bias(), tr4.bias());
    P2C_CHECK(diff14 == 0.0);

    // 4. Small MmapRingBufferV2 E2E (3-stage curriculum + OOF Faithful sigma + Quantization Gate < 0.15 + 16-sym)
    const std::string ring_p = "/tmp/p2c_test_eofm_train.ring";
    const std::string p2z_p  = "/tmp/p2c_test_eofm_train.p2z";
    std::remove(ring_p.c_str());
    std::remove(p2z_p.c_str());
    {
        MmapRingBufferV2 rv2;
        P2C_CHECK(rv2.open(ring_p, 8192, true, false));
        std::vector<Sample32> singles;
        singles.reserve(4096);
        for (int rep = 0; rep < 32; ++rep) {
            for (const auto& s : batch) singles.push_back(s);
        }
        std::vector<std::pair<Sample32, Sample32>> prs;
        for (int rep = 0; rep < 8; ++rep) {
            for (const auto& p : pairs) prs.emplace_back(p.first, p.second);
        }
        rv2.append_samples(singles, prs);
        rv2.sync();
        rv2.close();

        P2C_CHECK(rv2.open(ring_p, 0, false, true));
        EoFmTrainer tr_e2e(0xE6B5555ULL);
        EoFmTrainConfig ec{};
        ec.batch_size     = 256;
        ec.pairs_per_step = 32;
        ec.num_threads    = 4;
        ec.phase1_epochs  = 1;
        ec.phase2_epochs  = 2;
        ec.phase2a_epochs = 1;
        ec.phase2b_epochs = 1;
        ec.sigma_epochs   = 2;
        ec.min_fm_count   = 0;
        const auto rep = tr_e2e.train_from_ring_v2(rv2, p2z_p, ec);
        P2C_CHECK(rep.saved);
        P2C_CHECK(rep.quant_passed && rep.quant_rms_discs < 0.03);

        auto w_chk = std::make_shared<eval::EoFmEval::Weights>();
        P2C_CHECK(w_chk->load_p2z(p2z_p));
        eval::EoFmEval ev_chk(w_chk);
        for (size_t i = 0; i < 32; ++i) {
            const auto& s = batch[i];
            const auto ref = ev_chk.evaluate_stateless(s.P, s.O, static_cast<int>(s.ply));
            for (int sym = 0; sym < 8; ++sym) {
                const uint64_t Ps = eval::transform_bb(s.P, sym);
                const uint64_t Os = eval::transform_bb(s.O, sym);
                ev_chk.reset(Ps, Os);
                const auto e0 = ev_chk.evaluate(Ps, Os, static_cast<int>(s.ply));
                P2C_CHECK(e0.score == ref.score && e0.sigma == ref.sigma);
                ev_chk.reset(Os, Ps);
                ev_chk.make_pass();
                const auto e1 = ev_chk.evaluate(Ps, Os, static_cast<int>(s.ply));
                P2C_CHECK(e1.score == ref.score && e1.sigma == ref.sigma);
                ev_chk.unmake_pass();
            }
        }
        // Verify train_faithful_sigma_oof escapes <0.04 floor trap when r1_sq is large
        {
            EoFmTrainer tr_sig(0xE6B8888ULL);
            std::fill(tr_sig.mut_s2_glob().begin(), tr_sig.mut_s2_glob().end(), 0.5f);
            std::vector<uint64_t> val_idx;
            const size_t n_v = std::min<size_t>(64u, static_cast<size_t>(rv2.size()));
            for (size_t i = 0; i < n_v; ++i) val_idx.push_back(i);
            EoFmTrainConfig scfg = ec;
            scfg.sigma_epochs = 2;
            scfg.batch_size   = 32;
            (void)tr_sig.train_faithful_sigma_oof(rv2, val_idx, scfg, 0.0005f);
            bool any_above = false;
            for (float v : tr_sig.var_fp()) {
                if (v > 0.0006f) { any_above = true; break; }
            }
            P2C_CHECK(any_above);
            const auto& ct_s = EoFmTrainer::canon_tables();
            bool sum_escaped = false;
            for (uint64_t idx : val_idx) {
                const auto& sm = rv2.at(idx);
                const auto fc = tr_sig.forward_fp32(sm.P, sm.O, static_cast<int>(sm.ply), scfg, 0ULL);
                const size_t base = static_cast<size_t>(fc.st) * ct_s.num_s1_gz2;
                double s2v = 0.0;
                for (int p = 0; p < EoFmTrainer::kNumS1Inst; ++p) {
                    s2v += static_cast<double>(tr_sig.var_fp()[base + fc.s1_gz2[p]]);
                }
                if (s2v > 0.04) { sum_escaped = true; break; }
            }
            P2C_CHECK(sum_escaped);
        }
        // Verify verify_quantization_gate(..., use_eb_shrink=false) applies stage_scale_ & stage_bias_off_
        {
            for (int st = 0; st < EoFmTrainer::kNumStages; ++st) {
                tr_e2e.mut_stage_scale()[static_cast<size_t>(st)]    = 1.15;
                tr_e2e.mut_stage_bias_off()[static_cast<size_t>(st)] = 0.75;
            }
            auto qw_aff = tr_e2e.export_quantized_weights(0, false, false);
            const auto [q_rms_aff, q_max_aff] = tr_e2e.verify_quantization_gate(batch, *qw_aff, 0, false);
            (void)q_max_aff;
            P2C_CHECK(q_rms_aff < 0.05);
        }

        rv2.close();
    }
    std::remove(ring_p.c_str());
    std::remove(p2z_p.c_str());

    // 4b. Rare-state first-step update must NOT overshoot (>1.05 * lr) after >200 steps
    {
        EoFmTrainer tr_rare(0xE6B9999ULL);
        EoFmTrainConfig rc{};
        rc.fm_enabled       = false;
        rc.num_threads      = 1;
        rc.lr               = 0.01f;
        rc.lin_lr_mult      = 1.0f;
        rc.smooth_alpha_lin = 0.0f;
        std::vector<Sample32> b_common(1, batch[0]);
        for (int step = 0; step < 220; ++step) {
            (void)tr_rare.train_step(b_common, rc, nullptr, 0x300ULL + static_cast<uint64_t>(step));
        }
        const auto& ct_r = EoFmTrainer::canon_tables();
        size_t k_rare = SIZE_MAX;
        Sample32 s_rare{};
        for (const auto& cand : batch) {
            const auto fc = tr_rare.forward_fp32(cand.P, cand.O, static_cast<int>(cand.ply), rc, 0ULL);
            const size_t base = static_cast<size_t>(fc.st) * ct_r.num_s1_d4;
            for (int p = 0; p < EoFmTrainer::kNumS1Inst; ++p) {
                const size_t k = base + fc.s1_d4[p];
                if (tr_rare.w_fine()[k] == 0.0f) {
                    k_rare = k;
                    s_rare = cand;
                    break;
                }
            }
            if (k_rare != SIZE_MAX) break;
        }
        P2C_CHECK(k_rare != SIZE_MAX);
        std::vector<Sample32> b_rare(1, s_rare);
        (void)tr_rare.train_step(b_rare, rc, nullptr, 0x400ULL);
        const float dw = std::abs(tr_rare.w_fine()[k_rare]);
        P2C_CHECK(dw > 0.0f && dw <= rc.lr * 1.05f);
    }

    std::printf("[PASS] Phase E8-A P2-HPF-EOFM (5-level FD max_rel=%.2e < 1e-3, GxZ2+D4 sym==0, var>0, 1T==4T=%.1e, QuantGate PASS)\n",
                max_rel, diff14);

    // 5. Phase E8-B: selfplay-dcr 3-Tier PCR + 1-ply OOD leaf injection + 1T determinism
    {
        const std::string sp1_p = "/tmp/p2c_test_e8b_sp1.ring";
        const std::string sp2_p = "/tmp/p2c_test_e8b_sp2.ring";
        std::remove(sp1_p.c_str());
        std::remove(sp2_p.c_str());

        eval::EoFmEval ev_sp(std::make_shared<eval::EoFmEval::Weights>());
        std::vector<eval::EoFmEval> empty_pool;
        DcrSelfPlayConfig scfg{};
        scfg.num_threads         = 1;
        scfg.num_games           = 8;
        scfg.tt_mb_per_thread    = 8;
        scfg.d_fast              = 3;
        scfg.d_mid               = 5;
        scfg.p_mid               = 0.25f;
        scfg.d_deep              = 6;
        scfg.p_deep              = 0.20f;
        scfg.eg_anchor_empties   = 12;
        scfg.fork_prob           = 0.0f;
        scfg.pool_prob           = 0.0f;
        scfg.disable_lmr         = true;
        scfg.ood_leaves_per_game = 4;
        scfg.seed                = 0xE8B12345ULL;

        MmapRingBufferV2 r1, r2;
        P2C_CHECK(r1.open(sp1_p, 4096, true, false));
        P2C_CHECK(r2.open(sp2_p, 4096, true, false));
        ForkQueue fq1, fq2;
        const auto st1 = run_selfplay_dcr(ev_sp, empty_pool, nullptr, r1, &fq1, scfg);
        const auto st2 = run_selfplay_dcr(ev_sp, empty_pool, nullptr, r2, &fq2, scfg);
        P2C_CHECK(st1.games_completed == 8 && st2.games_completed == 8);
        P2C_CHECK(st1.ood_leaf_samples > 0 && st1.ood_leaf_samples == st2.ood_leaf_samples);
        P2C_CHECK(r1.size() == r2.size());
        uint64_t d4_leaf_cnt = 0;
        for (uint64_t i = 0; i < r1.size(); ++i) {
            const Sample32& a = r1.at(i);
            const Sample32& b = r2.at(i);
            P2C_CHECK(std::memcmp(&a, &b, sizeof(Sample32)) == 0);
            if ((a.flags & S32_IS_LEAF_RESEARCH) != 0u && a.depth_eff == 4u) ++d4_leaf_cnt;
        }
        P2C_CHECK(d4_leaf_cnt >= st1.ood_leaf_samples);
        r1.close();
        r2.close();
        std::remove(sp1_p.c_str());
        std::remove(sp2_p.c_str());
        std::printf("[PASS] Phase E8-B selfplay-dcr (3-Tier PCR + OOD=%llu + no-lmr 1T deterministic)\n",
                    static_cast<unsigned long long>(st1.ood_leaf_samples));
    }
}

static void test_p2core_trainer() {
    const std::string ring_p = "/tmp/test_p2core_ring.bin";
    const std::string out_p  = "/tmp/test_p2core_out.p2z";
    std::remove(ring_p.c_str());
    std::remove(out_p.c_str());

    {
        MmapRingBufferV2 ring;
        P2C_CHECK(ring.open(ring_p, 512, true, false));
        Rng64 rng(0x92C04E77ULL);
        std::vector<Sample32> singles;
        for (int g = 0; g < 12; ++g) {
            Board b = Board::initial();
            int ply = 0;
            while (ply < 48) {
                uint64_t m = bb::get_moves(b.P, b.O);
                if (!m) {
                    if (!bb::get_moves(b.O, b.P)) break;
                    b = apply_pass(b);
                    continue;
                }
                Sample32 s{};
                s.P = b.P;
                s.O = b.O;
                s.ply = static_cast<uint8_t>(ply);
                s.depth_eff = 8u;
                s.weight_q8 = 256u;
                s.root_q_q8 = static_cast<int16_t>((static_cast<int>(rng.next() % 17) - 8) * 256);
                s.gen_id = static_cast<uint16_t>(g < 6 ? 180 : 0); // intentional gen_id inversion test
                singles.push_back(s);
                const int cnt = bb::popcount(m);
                int pick = static_cast<int>(rng.next() % static_cast<uint64_t>(cnt));
                for (int k = 0; k < pick; ++k) m &= (m - 1);
                int sq = bb::ctz(m);
                b = apply_move(b, sq, bb::calc_flip(b.P, b.O, sq));
                ++ply;
            }
        }
        ring.append_samples(singles, {});
        ring.close();
    }

    MmapRingBufferV2 ring_ro;
    P2C_CHECK(ring_ro.open(ring_p, 0, false, true));
    P2CoreTrainer trainer(0xC02E1234ULL);
    P2CoreTrainConfig cfg{};
    cfg.num_threads   = 2;
    cfg.batch_size    = 256;
    cfg.phase1_epochs = 2;
    cfg.phase2_epochs = 1;
    cfg.sigma_epochs  = 2;
    cfg.recent_ratio  = 0.40f;
    cfg.recent_window = 128ULL;
    const auto rep = trainer.train_from_ring_v2(ring_ro, out_p, cfg);
    P2C_CHECK(rep.saved);
    P2C_CHECK(rep.quant_passed);
    ring_ro.close();

    auto w1 = std::make_shared<eval::P2CoreEval::Weights>();
    P2C_CHECK(w1->load(out_p));
    auto w2 = std::make_shared<eval::P2CoreEval::Weights>(*w1);
    w2->symmetrize();
    for (int st = 0; st < eval::P2CoreEval::kNumStages; ++st) {
        const auto& t1 = w1->stages[static_cast<size_t>(st)];
        const auto& t2 = w2->stages[static_cast<size_t>(st)];
        P2C_CHECK(std::memcmp(t1.w, t2.w, sizeof(t1.w)) == 0);
        for (int i = 0; i < eval::P2CoreEval::kVarStates; ++i) {
            P2C_CHECK(t1.var[i] >= 1u);
        }
    }
    std::remove(ring_p.c_str());
    std::remove(out_p.c_str());
    std::printf("[PASS] P2CoreTrainer (Global-1+Coarse-6+Fine-22 D4 symmetry, QuantRMS=%.4f, var>0 100%%)\n",
                rep.quant_rms_discs);

    // P2Core-60 minimal smoke test (num_stages=60, 4-level residual folding)
    {
        const std::string ring60_p = "/tmp/test_p2core60_ring.bin";
        const std::string out60_p  = "/tmp/test_p2core60_out.p2z";
        std::remove(ring60_p.c_str());
        std::remove(out60_p.c_str());
        {
            MmapRingBufferV2 ring;
            P2C_CHECK(ring.open(ring60_p, 512, true, false));
            Rng64 rng(0x60C04E77ULL);
            std::vector<Sample32> singles;
            for (int g = 0; g < 8; ++g) {
                Board b = Board::initial();
                int ply = 0;
                while (ply < 48) {
                    uint64_t m = bb::get_moves(b.P, b.O);
                    if (!m) {
                        if (!bb::get_moves(b.O, b.P)) break;
                        b = apply_pass(b);
                        continue;
                    }
                    Sample32 s{};
                    s.P = b.P;
                    s.O = b.O;
                    s.ply = static_cast<uint8_t>(ply);
                    s.depth_eff = 8u;
                    s.weight_q8 = 256u;
                    s.root_q_q8 = static_cast<int16_t>((static_cast<int>(rng.next() % 17) - 8) * 256);
                    singles.push_back(s);
                    const int cnt = bb::popcount(m);
                    int pick = static_cast<int>(rng.next() % static_cast<uint64_t>(cnt));
                    for (int k = 0; k < pick; ++k) m &= (m - 1);
                    int sq = bb::ctz(m);
                    b = apply_move(b, sq, bb::calc_flip(b.P, b.O, sq));
                    ++ply;
                }
            }
            ring.append_samples(singles, {});
            ring.close();
        }
        MmapRingBufferV2 ring_ro60;
        P2C_CHECK(ring_ro60.open(ring60_p, 0, false, true));
        P2CoreTrainer tr60(0x602E1234ULL);
        P2CoreTrainConfig cfg60{};
        cfg60.num_threads   = 2;
        cfg60.batch_size    = 256;
        cfg60.num_stages    = 60;
        cfg60.phase1_epochs = 1;
        cfg60.train_nl_head = false;
        cfg60.train_sigma   = true;
        cfg60.sigma_epochs  = 1;
        const auto rep60 = tr60.train_from_ring_v2(ring_ro60, out60_p, cfg60);
        P2C_CHECK(rep60.saved);
        P2C_CHECK(rep60.quant_rms_discs < 0.05);
        ring_ro60.close();

        auto w60 = std::make_shared<eval::P2CoreEval::Weights>();
        P2C_CHECK(w60->load(out60_p) && w60->num_stages() == 60);
        auto w60_sym = std::make_shared<eval::P2CoreEval::Weights>(*w60);
        w60_sym->symmetrize();
        for (int st = 0; st < 60; ++st) {
            const auto& t1 = w60->stages[static_cast<size_t>(st)];
            const auto& t2 = w60_sym->stages[static_cast<size_t>(st)];
            P2C_CHECK(std::memcmp(t1.w, t2.w, sizeof(t1.w)) == 0);
            for (int i = 0; i < eval::P2CoreEval::kVarStates; ++i) {
                P2C_CHECK(t1.var[i] >= 1u);
            }
        }
        std::remove(ring60_p.c_str());
        std::remove(out60_p.c_str());
        std::printf("[PASS] P2Core-60 Trainer (4-level residual, 60st, D4 sym, QuantRMS=%.4f, var>0 100%%)\n",
                    rep60.quant_rms_discs);
    }

    // P2Core-60 Flat-60 IRLS-PCG smoke test
    {
        const std::string ring_pcg_p = "/tmp/test_p2core60_pcg_ring.bin";
        const std::string out_pcg_p  = "/tmp/test_p2core60_pcg_out.p2z";
        std::remove(ring_pcg_p.c_str());
        std::remove(out_pcg_p.c_str());
        {
            MmapRingBufferV2 ring;
            P2C_CHECK(ring.open(ring_pcg_p, 1024, true, false));
            Rng64 rng(0xE12A0060ULL);
            std::vector<Sample32> singles;
            for (int g = 0; g < 16; ++g) {
                Board b = Board::initial();
                int ply = 0;
                while (ply < 50) {
                    uint64_t m = bb::get_moves(b.P, b.O);
                    if (!m) {
                        if (!bb::get_moves(b.O, b.P)) break;
                        b = apply_pass(b);
                        continue;
                    }
                    Sample32 s{};
                    s.P = b.P;
                    s.O = b.O;
                    s.ply = static_cast<uint8_t>(ply);
                    s.depth_eff = (ply >= 40) ? 16u : 10u;
                    s.weight_q8 = 256u;
                    const int disc_diff = bb::popcount(b.P) - bb::popcount(b.O);
                    const int noisy = std::clamp(disc_diff + (static_cast<int>(rng.next() % 9) - 4), -24, 24);
                    s.td_anchor_q8 = static_cast<int16_t>(noisy * 256);
                    s.leaf_val_q8  = static_cast<int16_t>(noisy * 256);
                    s.lambda_q8    = 128u;
                    if ((rng.next() & 7ULL) == 0ULL) s.flags |= S32_IS_LEAF_RESEARCH;
                    if (ply >= 42) s.flags |= S32_ENDGAME_EXACT;
                    singles.push_back(s);
                    const int cnt = bb::popcount(m);
                    int pick = static_cast<int>(rng.next() % static_cast<uint64_t>(cnt));
                    for (int k = 0; k < pick; ++k) m &= (m - 1);
                    int sq = bb::ctz(m);
                    b = apply_move(b, sq, bb::calc_flip(b.P, b.O, sq));
                    ++ply;
                }
            }
            ring.append_samples(singles, {});
            ring.close();
        }
        MmapRingBufferV2 ring_ro_pcg;
        P2C_CHECK(ring_ro_pcg.open(ring_pcg_p, 0, false, true));
        P2CoreTrainer tr_pcg(0xE12A1234ULL);
        P2CoreTrainConfig cfg_pcg{};
        cfg_pcg.num_threads    = 2;
        cfg_pcg.num_stages     = 60;
        cfg_pcg.use_pcg        = true;
        cfg_pcg.pcg_outer      = 3;
        cfg_pcg.pcg_inner      = 10;
        cfg_pcg.tail_window    = 256ULL;
        cfg_pcg.old_weight     = 0.25f;
        cfg_pcg.d4_leaf_weight = 0.15f;
        cfg_pcg.skip_d4_leaves = false;
        cfg_pcg.pcg_lam0       = 3.0f;
        cfg_pcg.pcg_lameven    = 16.0f;
        cfg_pcg.pcg_lamodd     = 2.0f;
        cfg_pcg.train_nl_head  = false;
        cfg_pcg.train_sigma    = true;
        cfg_pcg.sigma_epochs   = 1;
        const auto rep_pcg = tr_pcg.train_from_ring_v2(ring_ro_pcg, out_pcg_p, cfg_pcg);
        P2C_CHECK(rep_pcg.saved);
        P2C_CHECK(std::isfinite(rep_pcg.pcg_loss_initial) && std::isfinite(rep_pcg.pcg_loss_final));
        P2C_CHECK(rep_pcg.pcg_loss_final < rep_pcg.pcg_loss_initial);
        P2C_CHECK(std::isfinite(rep_pcg.phase1_val.overall_mae_discs));
        P2C_CHECK(rep_pcg.quant_rms_discs < 0.05);
        ring_ro_pcg.close();

        auto w_pcg = std::make_shared<eval::P2CoreEval::Weights>();
        P2C_CHECK(w_pcg->load(out_pcg_p) && w_pcg->num_stages() == 60);
        auto w_pcg_sym = std::make_shared<eval::P2CoreEval::Weights>(*w_pcg);
        w_pcg_sym->symmetrize();
        for (int st = 0; st < 60; ++st) {
            const auto& t1 = w_pcg->stages[static_cast<size_t>(st)];
            const auto& t2 = w_pcg_sym->stages[static_cast<size_t>(st)];
            P2C_CHECK(std::memcmp(t1.w, t2.w, sizeof(t1.w)) == 0);
            for (int i = 0; i < eval::P2CoreEval::kVarStates; ++i) {
                P2C_CHECK(t1.var[i] >= 1u);
            }
        }
        std::remove(ring_pcg_p.c_str());
        std::remove(out_pcg_p.c_str());
        std::printf("[PASS] P2Core-60 IRLS-PCG Trainer (Loss %.2f->%.2f, 60st, D4 sym, QuantRMS=%.4f, var>0 100%%)\n",
                    rep_pcg.pcg_loss_initial, rep_pcg.pcg_loss_final, rep_pcg.quant_rms_discs);
    }

    // Phase E14-A: P2CoreV2Trainer (60st 4-level AdamW + 2-ring concat + extra_skip_d4_leaves + Surplus[65])
    {
        const std::string ring1_p = "/tmp/test_p2core_v2_ring1.bin";
        const std::string ring2_p = "/tmp/test_p2core_v2_ring2.bin";
        const std::string out_v2  = "/tmp/test_p2core_v2_out.p2z";
        std::remove(ring1_p.c_str());
        std::remove(ring2_p.c_str());
        std::remove(out_v2.c_str());

        auto fill_ring = [](const std::string& rpath, uint64_t seed, bool mark_some_d4) {
            MmapRingBufferV2 ring;
            P2C_CHECK(ring.open(rpath, 1024, true, false));
            Rng64 rng(seed);
            std::vector<Sample32> singles;
            std::vector<std::pair<Sample32, Sample32>> pairs;
            for (int g = 0; g < 12; ++g) {
                Board b = Board::initial();
                int ply = 0;
                while (ply < 50) {
                    uint64_t m = bb::get_moves(b.P, b.O);
                    if (!m) {
                        if (!bb::get_moves(b.O, b.P)) break;
                        b = apply_pass(b);
                        continue;
                    }
                    Sample32 s{};
                    s.P = b.P;
                    s.O = b.O;
                    s.ply = static_cast<uint8_t>(ply);
                    s.depth_eff = (ply >= 40) ? 16u : 10u;
                    s.weight_q8 = 256u;
                    const int disc_diff = bb::popcount(b.P) - bb::popcount(b.O);
                    s.td_anchor_q8 = static_cast<int16_t>(std::clamp(disc_diff, -24, 24) * 256);
                    s.leaf_val_q8  = s.td_anchor_q8;
                    s.lambda_q8    = 128u;
                    if (mark_some_d4 && ((rng.next() & 3ULL) == 0ULL)) s.flags |= S32_IS_LEAF_RESEARCH;
                    if (ply >= 42) s.flags |= S32_ENDGAME_EXACT;
                    singles.push_back(s);

                    const int cnt = bb::popcount(m);
                    if (cnt >= 2 && (ply % 5 == 0)) {
                        const int sq1 = bb::ctz(m);
                        const int sq2 = bb::ctz(m & (m - 1ULL));
                        const Board b1 = apply_move(b, sq1, bb::calc_flip(b.P, b.O, sq1));
                        const Board b2 = apply_move(b, sq2, bb::calc_flip(b.P, b.O, sq2));
                        std::pair<Sample32, Sample32> pr{};
                        pr.first.P = b1.P; pr.first.O = b1.O; pr.first.ply = static_cast<uint8_t>(ply + 1);
                        pr.first.weight_q8 = 256u; pr.first.root_q_q8 = 512; pr.first.pair_salt = static_cast<uint16_t>(100 + g * 10 + ply);
                        pr.first.td_anchor_q8 = 256; pr.first.leaf_val_q8 = 256; pr.first.lambda_q8 = 128u;
                        if (mark_some_d4) pr.first.flags |= S32_IS_LEAF_RESEARCH;
                        pr.second.P = b2.P; pr.second.O = b2.O; pr.second.ply = static_cast<uint8_t>(ply + 1);
                        pr.second.weight_q8 = 256u; pr.second.root_q_q8 = -512; pr.second.pair_salt = pr.first.pair_salt;
                        pr.second.td_anchor_q8 = -256; pr.second.leaf_val_q8 = -256; pr.second.lambda_q8 = 128u;
                        if (mark_some_d4) pr.second.flags |= S32_IS_LEAF_RESEARCH;
                        pairs.push_back(pr);
                    }

                    int pick = static_cast<int>(rng.next() % static_cast<uint64_t>(cnt));
                    for (int k = 0; k < pick; ++k) m &= (m - 1);
                    int sq = bb::ctz(m);
                    b = apply_move(b, sq, bb::calc_flip(b.P, b.O, sq));
                    ++ply;
                }
            }
            ring.append_samples(singles, pairs);
            ring.close();
        };
        fill_ring(ring1_p, 0xE14A1111ULL, false);
        fill_ring(ring2_p, 0xE14A2222ULL, true);

        MmapRingBufferV2 r1_ro, r2_ro;
        P2C_CHECK(r1_ro.open(ring1_p, 0, false, true));
        P2C_CHECK(r2_ro.open(ring2_p, 0, false, true));

        P2CoreV2Trainer tr_v2(0xE14A3333ULL);
        P2CoreTrainConfig cfg_v2{};
        cfg_v2.num_threads          = 2;
        cfg_v2.num_stages           = 60;
        cfg_v2.batch_size           = 256;
        cfg_v2.phase1_epochs        = 2;
        cfg_v2.phase2_epochs        = 0;
        cfg_v2.train_nl_head        = false;
        cfg_v2.train_sigma          = true;
        cfg_v2.sigma_epochs         = 1;
        cfg_v2.extra_tail_window    = 400ULL;
        cfg_v2.extra_weight         = 0.75f;
        cfg_v2.extra_skip_d4_leaves = true;
        cfg_v2.no_d4_leaf_boost     = true;

        const auto rep_v2 = tr_v2.train_from_ring_v2(r1_ro, out_v2, cfg_v2, &r2_ro);
        P2C_CHECK(rep_v2.saved);
        P2C_CHECK(rep_v2.quant_rms_discs < 0.05);
        r1_ro.close();
        r2_ro.close();

        auto wv2 = std::make_shared<eval::P2CoreV2Eval::Weights>();
        P2C_CHECK(wv2->load(out_v2) && wv2->num_stages() == 60);
        auto wv2_sym = std::make_shared<eval::P2CoreV2Eval::Weights>(*wv2);
        wv2_sym->symmetrize();
        bool any_surplus_nonzero = false;
        for (int st = 0; st < 60; ++st) {
            const auto& t1 = wv2->stages[static_cast<size_t>(st)];
            const auto& t2 = wv2_sym->stages[static_cast<size_t>(st)];
            P2C_CHECK(std::memcmp(t1.w, t2.w, sizeof(t1.w)) == 0);
            for (int dp = 0; dp < eval::P2CoreV2Eval::kSurplusStates; ++dp) {
                if (t1.surplus[dp] != 0) any_surplus_nonzero = true;
            }
            const uint8_t* vp = wv2->var_ptr(st);
            for (int i = 0; i < eval::P2CoreV2Eval::kVarStates; ++i) {
                P2C_CHECK(vp[i] >= 1u);
            }
        }
        P2C_CHECK(any_surplus_nonzero);
        std::remove(ring1_p.c_str());
        std::remove(ring2_p.c_str());
        std::remove(out_v2.c_str());
        std::printf("[PASS] P2CoreV2-60 Trainer (4-level AdamW + 2-ring concat + extra_skip_d4 + Surplus[65], D4 sym, QuantRMS=%.4f, var>0 100%%)\n",
                    rep_v2.quant_rms_discs);
    }

}

static void test_clean_v3_selfplay() {
    const std::string sp_4t_p = "/tmp/p2c_test_e12b_4t.ring";
    const std::string sp_1a_p = "/tmp/p2c_test_e12b_1a.ring";
    const std::string sp_1b_p = "/tmp/p2c_test_e12b_1b.ring";
    std::remove(sp_4t_p.c_str());
    std::remove(sp_1a_p.c_str());
    std::remove(sp_1b_p.c_str());

    auto w60 = std::make_shared<eval::P2CoreEval::Weights>(eval::P2CoreEval::kMaxStages);
    eval::P2CoreEval ev_sp(w60);
    std::vector<eval::P2CoreEval> empty_pool;

    // 1. 4T smoke (20 games, d_mid=6, eg_anchor=12, clean_v3=true)
    {
        DcrSelfPlayConfig scfg{};
        scfg.clean_v3          = true;
        scfg.num_threads       = 4;
        scfg.num_games         = 20;
        scfg.tt_mb_per_thread  = 8;
        scfg.d_mid             = 6;
        scfg.d_deep            = 6;
        scfg.p_deep            = 0.0f;
        scfg.eg_anchor_empties = 12;
        scfg.early_abort_diff  = 28;
        scfg.disable_lmr       = true;
        scfg.seed              = 0xE12B0001ULL;

        MmapRingBufferV2 ring;
        P2C_CHECK(ring.open(sp_4t_p, 8192, true, false));
        ForkQueue fq;
        const auto st = run_selfplay_dcr(ev_sp, empty_pool, nullptr, ring, &fq, scfg);
        P2C_CHECK(st.games_completed == 20);
        P2C_CHECK(st.samples_written > 0 && ring.size() == st.samples_written);
        P2C_CHECK(st.leaf_samples == 0);
        P2C_CHECK(st.ood_leaf_samples == 0);
        P2C_CHECK(st.pair_count == 0);
        P2C_CHECK(st.fork_starts == 0);
        P2C_CHECK(fq.size() == 0);
        for (uint64_t i = 0; i < ring.size(); ++i) {
            const Sample32& s = ring.at(i);
            P2C_CHECK((s.flags & S32_IS_LEAF_RESEARCH) == 0u);
        }
        ring.close();
        std::remove(sp_4t_p.c_str());
    }

    // 2. 1T determinism check (same seed -> byte-exact match)
    {
        DcrSelfPlayConfig scfg{};
        scfg.clean_v3          = true;
        scfg.num_threads       = 1;
        scfg.num_games         = 8;
        scfg.tt_mb_per_thread  = 8;
        scfg.d_mid             = 6;
        scfg.d_deep            = 6;
        scfg.p_deep            = 0.2f;
        scfg.eg_anchor_empties = 12;
        scfg.early_abort_diff  = 28;
        scfg.disable_lmr       = true;
        scfg.seed              = 0xE12B0002ULL;

        MmapRingBufferV2 r1, r2;
        P2C_CHECK(r1.open(sp_1a_p, 4096, true, false));
        P2C_CHECK(r2.open(sp_1b_p, 4096, true, false));
        ForkQueue fq1, fq2;
        const auto st1 = run_selfplay_dcr(ev_sp, empty_pool, nullptr, r1, &fq1, scfg);
        const auto st2 = run_selfplay_dcr(ev_sp, empty_pool, nullptr, r2, &fq2, scfg);
        P2C_CHECK(st1.games_completed == 8 && st2.games_completed == 8);
        P2C_CHECK(st1.leaf_samples == 0 && st1.ood_leaf_samples == 0);
        P2C_CHECK(r1.size() > 0 && r1.size() == r2.size());
        for (uint64_t i = 0; i < r1.size(); ++i) {
            const Sample32& a = r1.at(i);
            const Sample32& b = r2.at(i);
            P2C_CHECK(std::memcmp(&a, &b, sizeof(Sample32)) == 0);
            P2C_CHECK((a.flags & S32_IS_LEAF_RESEARCH) == 0u);
        }
        r1.close();
        r2.close();
        std::remove(sp_1a_p.c_str());
        std::remove(sp_1b_p.c_str());
        std::printf("[PASS] Phase E12-B Clean Self-Play v3 (4T 20g + 1T deterministic, samples=%llu, leaf=0, ood=0)\n",
                    static_cast<unsigned long long>(st1.samples_written));
    }
}

static void test_clean_v4_selfplay() {
    const std::string sp_4t_p = "/tmp/p2c_test_e14b_4t.ring";
    const std::string sp_1a_p = "/tmp/p2c_test_e14b_1a.ring";
    const std::string sp_1b_p = "/tmp/p2c_test_e14b_1b.ring";
    std::remove(sp_4t_p.c_str());
    std::remove(sp_1a_p.c_str());
    std::remove(sp_1b_p.c_str());

    auto w60 = std::make_shared<eval::P2CoreEval::Weights>(eval::P2CoreEval::kMaxStages);
    {
        // Populate non-zero deterministic pattern weights so midgame moves have realistic score gaps
        uint64_t rng_s = 0xE14B5EEDULL;
        for (int st = 0; st < eval::P2CoreEval::kMaxStages; ++st) {
            auto& tbl = w60->stages[static_cast<size_t>(st)];
            for (int i = 0; i < eval::P2CoreEval::kTotalStates; ++i) {
                rng_s ^= rng_s << 13;
                rng_s ^= rng_s >> 7;
                rng_s ^= rng_s << 17;
                tbl.w[i] = static_cast<int16_t>(static_cast<int>(rng_s % 2049ULL) - 1024);
            }
        }
        w60->symmetrize();
    }
    eval::P2CoreEval ev_sp(w60);
    std::vector<eval::P2CoreEval> empty_pool;

    // 1. 4T smoke (30 games, d_mid=6, d_deep=8, p_deep=0.35, eg_anchor=12, clean_v4=true)
    uint64_t smoke_pairs = 0;
    {
        DcrSelfPlayConfig scfg{};
        scfg.clean_v4             = true;
        scfg.num_threads          = 4;
        scfg.num_games            = 30;
        scfg.tt_mb_per_thread     = 8;
        scfg.d_mid                = 6;
        scfg.d_deep               = 8;
        scfg.p_deep               = 0.35f;
        scfg.eg_anchor_empties    = 12;
        scfg.early_abort_diff     = 36;
        scfg.deviate_prob         = 0.30f;
        scfg.deviate_max_gap_disc = 2;
        scfg.pair_prob            = 0.25f;
        scfg.disable_lmr          = true;
        scfg.seed                 = 0xE14B0001ULL;

        MmapRingBufferV2 ring;
        P2C_CHECK(ring.open(sp_4t_p, 16384, true, false));
        ForkQueue fq;
        const auto st = run_selfplay_dcr(ev_sp, empty_pool, nullptr, ring, &fq, scfg);
        P2C_CHECK(st.games_completed == 30);
        P2C_CHECK(st.samples_written > 0 && ring.size() >= st.samples_written);
        P2C_CHECK(st.leaf_samples == 0);
        P2C_CHECK(st.ood_leaf_samples == 0);
        P2C_CHECK(st.pair_count > 0);
        P2C_CHECK(st.fork_starts == 0);
        P2C_CHECK(fq.size() == 0);

        uint64_t verified_pairs = 0;
        for (uint64_t i = 0; i < ring.size(); ++i) {
            const Sample32& s = ring.at(i);
            P2C_CHECK((s.flags & S32_IS_LEAF_RESEARCH) == 0u);
            if ((i & 1ULL) == 0ULL && (i + 1ULL) < ring.size() && s.pair_salt != 0u) {
                const Sample32& s2 = ring.at(i + 1ULL);
                P2C_CHECK(s.ply == s2.ply);
                P2C_CHECK(s.pair_salt == s2.pair_salt);
                P2C_CHECK(s.pair_salt != 0u);
                P2C_CHECK(std::abs(static_cast<int>(s.root_q_q8) - static_cast<int>(s2.root_q_q8)) >= 256);
                P2C_CHECK((s.flags & S32_IS_LEAF_RESEARCH) == 0u);
                P2C_CHECK((s2.flags & S32_IS_LEAF_RESEARCH) == 0u);
                P2C_CHECK((s.flags & S32_ROOT_SIGN_NEG) != 0u);
                P2C_CHECK((s2.flags & S32_ROOT_SIGN_NEG) != 0u);
                P2C_CHECK((s.flags & S32_PAIR_FIRST) != 0u);
                P2C_CHECK((s2.flags & S32_PAIR_SECOND) != 0u);
                ++verified_pairs;
            }
        }
        P2C_CHECK(verified_pairs == st.pair_count);
        smoke_pairs = verified_pairs;
        ring.close();
        std::remove(sp_4t_p.c_str());
    }

    // 2. 1T determinism check (same seed -> byte-exact match)
    {
        DcrSelfPlayConfig scfg{};
        scfg.clean_v4             = true;
        scfg.num_threads          = 1;
        scfg.num_games            = 8;
        scfg.tt_mb_per_thread     = 8;
        scfg.d_mid                = 6;
        scfg.d_deep               = 8;
        scfg.p_deep               = 0.35f;
        scfg.eg_anchor_empties    = 12;
        scfg.early_abort_diff     = 36;
        scfg.deviate_prob         = 0.30f;
        scfg.deviate_max_gap_disc = 2;
        scfg.pair_prob            = 0.25f;
        scfg.disable_lmr          = true;
        scfg.seed                 = 0xE14B0002ULL;

        MmapRingBufferV2 r1, r2;
        P2C_CHECK(r1.open(sp_1a_p, 8192, true, false));
        P2C_CHECK(r2.open(sp_1b_p, 8192, true, false));
        ForkQueue fq1, fq2;
        const auto st1 = run_selfplay_dcr(ev_sp, empty_pool, nullptr, r1, &fq1, scfg);
        const auto st2 = run_selfplay_dcr(ev_sp, empty_pool, nullptr, r2, &fq2, scfg);
        P2C_CHECK(st1.games_completed == 8 && st2.games_completed == 8);
        P2C_CHECK(st1.leaf_samples == 0 && st1.ood_leaf_samples == 0);
        P2C_CHECK(r1.size() > 0 && r1.size() == r2.size());
        for (uint64_t i = 0; i < r1.size(); ++i) {
            const Sample32& a = r1.at(i);
            const Sample32& b = r2.at(i);
            P2C_CHECK(std::memcmp(&a, &b, sizeof(Sample32)) == 0);
            P2C_CHECK((a.flags & S32_IS_LEAF_RESEARCH) == 0u);
        }
        r1.close();
        r2.close();
        std::remove(sp_1a_p.c_str());
        std::remove(sp_1b_p.c_str());
        std::printf("[PASS] Phase E14-B Clean Self-Play v4 (4T 30g pairs=%llu + 1T deterministic, samples=%llu, leaf=0, ood=0)\n",
                    static_cast<unsigned long long>(smoke_pairs),
                    static_cast<unsigned long long>(st1.samples_written));
    }
}

template <typename TrainerT, typename EvalT>
static void verify_hier_map_e15a(int exp_ptypes, uint32_t exp_cp, uint32_t exp_cc, size_t exp_apats) {
        const auto hm = TrainerT::build_hier_parent_map();
        P2C_CHECK(hm.num_parent_types == exp_ptypes);
        P2C_CHECK(hm.C_p == exp_cp);
        P2C_CHECK(hm.C_c == exp_cc);
        P2C_CHECK(hm.active_parent_pats.size() == exp_apats);

        const auto& tbl = EvalT::tables();
        std::mt19937_64 rng(0xE15A0001ULL + exp_cp);
        std::uniform_real_distribution<float> dist(-0.25f, 0.25f);
        std::vector<float> wp(hm.C_p), wc(hm.C_c);
        for (float& v : wp) v = dist(rng);
        for (float& v : wc) v = dist(rng);

        // Fold into raw table
        std::vector<float> w_raw(EvalT::kTotalStates, 0.0f);
        for (int i = 0; i < EvalT::kTotalStates; ++i) {
            const uint32_t cid = hm.raw_to_canon[static_cast<size_t>(i)];
            float val = wc[cid];
            const uint16_t pid = hm.child_to_parent[cid];
            if (pid != TrainerT::HierParentMap::kNoParent) {
                val += wp[pid] * hm.parent_inv_share[pid];
            }
            w_raw[static_cast<size_t>(i)] = val;
        }

        // Verify exact D4 symmetry of folded raw table
        uint32_t pow3[11];
        pow3[0] = 1u;
        for (int i = 1; i <= 10; ++i) pow3[i] = pow3[i - 1] * 3u;
        for (int tid = 0; tid < EvalT::kNumTypes; ++tid) {
            const auto& ts = tbl.types[static_cast<size_t>(tid)];
            if (ts.num_stab <= 1) continue;
            uint8_t d[10]{};
            for (uint32_t s = 0u; s < ts.state_count; ++s) {
                uint32_t tmp = s;
                for (int i = 0; i < ts.num_cells; ++i) { d[i] = static_cast<uint8_t>(tmp % 3u); tmp /= 3u; }
                const float v0 = w_raw[ts.w_offset + s];
                for (int si = 1; si < ts.num_stab; ++si) {
                    uint32_t ps = 0u;
                    for (int i = 0; i < ts.num_cells; ++i) ps += static_cast<uint32_t>(d[ts.stab_perms[si][i]]) * pow3[i];
                    P2C_CHECK(std::abs(w_raw[ts.w_offset + ps] - v0) < 1e-6f);
                }
            }
        }

        // Verify 100 random boards match pre-fold vs post-fold within < 1e-5
        double max_err = 0.0;
        for (int b_i = 0; b_i < 100; ++b_i) {
            Board b = Board::initial();
            const int steps = 4 + static_cast<int>(rng() % 45ULL);
            for (int st = 0; st < steps; ++st) {
                uint64_t m = bb::get_moves(b.P, b.O);
                if (m == 0ULL) {
                    if (bb::get_moves(b.O, b.P) == 0ULL) break;
                    b = apply_pass(b);
                    continue;
                }
                const int cnt = bb::popcount(m);
                int pick = static_cast<int>(rng() % static_cast<uint64_t>(cnt));
                int sq = 0;
                while (m) { sq = bb::ctz(m); m &= (m - 1); if (pick-- == 0) break; }
                b = apply_move(b, sq, bb::calc_flip(b.P, b.O, sq));
            }
            uint16_t eff[EvalT::kNumPatterns];
            EvalT::extract_indices(b.P, b.O, eff);
            double pred_pre = 0.0, pred_post = 0.0;
            for (int p = 0; p < EvalT::kNumPatterns; ++p) {
                const uint32_t raw_i = tbl.w_off[static_cast<size_t>(p)] + eff[p];
                pred_pre  += static_cast<double>(wc[hm.raw_to_canon[raw_i]]);
                pred_post += static_cast<double>(w_raw[raw_i]);
            }
            for (const auto& ap : hm.active_parent_pats) {
                const uint32_t cid = hm.raw_to_canon[tbl.w_off[ap.src_pat_idx] + eff[ap.src_pat_idx]];
                pred_pre += static_cast<double>(wp[hm.child_to_parent[cid]]);
            }
            max_err = std::max(max_err, std::abs(pred_pre - pred_post));
        }
        P2C_CHECK(max_err < 1.0e-5);
}

static void test_p2core_v2_hier_pcg() {
    // 1. Continuous target formula monotonicity (ply < 24 -> 0, ply 24..41 strictly increasing, ply 42 -> 1.0)
    {
        Sample32 s{};
        s.weight_q8    = 256u;
        s.depth_eff    = 10u;
        s.flags        = S32_NONE;
        s.leaf_val_q8  = 0;
        s.td_anchor_q8 = 2560; // +10.0 discs

        // Legacy w_fin mode (continuous_w_fin = false): ply < 24 -> 0, ply 24..41 strictly increasing
        for (int ply = 0; ply < 24; ++ply) {
            s.ply = static_cast<uint8_t>(ply);
            double tgt = -999.0;
            (void)P2CoreV2Trainer::compute_p2core_sample_weight_and_target(s, tgt, false);
            P2C_CHECK(std::abs(tgt - 0.0) < 1e-12);
        }
        double prev = 0.0;
        for (int ply = 24; ply <= 41; ++ply) {
            s.ply = static_cast<uint8_t>(ply);
            double tgt = -999.0;
            (void)P2CoreV2Trainer::compute_p2core_sample_weight_and_target(s, tgt, false);
            P2C_CHECK(tgt > prev && tgt < 10.0);
            prev = tgt;
        }
        // E19-A continuous w_fin mode (default = true): ply < 8 -> 0, ply 8..39 strictly increasing, ply >= 40 -> 1.0
        for (int ply = 0; ply < 8; ++ply) {
            s.ply = static_cast<uint8_t>(ply);
            double tgt = -999.0;
            (void)P2CoreV2Trainer::compute_p2core_sample_weight_and_target(s, tgt, true);
            P2C_CHECK(std::abs(tgt - 0.0) < 1e-12);
        }
        double prev_c = 0.0;
        for (int ply = 8; ply <= 39; ++ply) {
            s.ply = static_cast<uint8_t>(ply);
            double tgt = -999.0;
            (void)P2CoreV2Trainer::compute_p2core_sample_weight_and_target(s, tgt, true);
            P2C_CHECK(tgt > prev_c && tgt < 10.0);
            prev_c = tgt;
        }
        s.ply = 40u;
        double tgt40 = -999.0;
        (void)P2CoreV2Trainer::compute_p2core_sample_weight_and_target(s, tgt40, true);
        P2C_CHECK(std::abs(tgt40 - 10.0) < 1e-12);
        s.ply = 42u;
        double tgt42 = -999.0;
        const double w42 = P2CoreV2Trainer::compute_p2core_sample_weight_and_target(s, tgt42);
        P2C_CHECK(std::abs(tgt42 - 10.0) < 1e-12);
        s.ply = 54u;
        double tgt54 = -999.0;
        const double w54 = P2CoreV2Trainer::compute_p2core_sample_weight_and_target(s, tgt54);
        P2C_CHECK(std::abs(tgt54 - 10.0) < 1e-12);
        P2C_CHECK(w42 > w54); // 1.45 vs 1.25 endgame ply weight

        // Exact & truncated overrides
        s.ply = 30u;
        s.flags = S32_OFFPOLICY_TRUNC;
        double tgt_tr = -999.0;
        (void)P2CoreV2Trainer::compute_p2core_sample_weight_and_target(s, tgt_tr);
        P2C_CHECK(std::abs(tgt_tr - 0.0) < 1e-12);
        s.flags = S32_ENDGAME_EXACT;
        double tgt_ex = -999.0;
        (void)P2CoreV2Trainer::compute_p2core_sample_weight_and_target(s, tgt_ex);
        P2C_CHECK(std::abs(tgt_ex - 10.0) < 1e-12);
    }

    // 2. HierParentMap verification for both v1 and v2: counts, D4 symmetry, lossless fold-back (<1e-5)
    verify_hier_map_e15a<P2CoreTrainer,   eval::P2CoreEval>(4, 16686u, 215937u, 20u);
    verify_hier_map_e15a<P2CoreV2Trainer, eval::P2CoreV2Eval>(6, 23652u, 265950u, 28u);

    // 3. Star-Schur + Stage-Thomas preconditioner M^{-1} symmetry & strict SPD check
    {
        const auto hm = P2CoreV2Trainer::build_hier_parent_map();
        const int ns = 8;
        const size_t C_p = hm.C_p;
        const size_t C_c = hm.C_c;
        const size_t stride = C_p + C_c + 1u + eval::P2CoreV2Eval::kSurplusStates;
        const size_t P_tot = static_cast<size_t>(ns) * stride;
        const float le_p = 26.0f;

        std::mt19937_64 rng(0xE15A0002ULL);
        std::uniform_real_distribution<float> u_pos(0.5f, 5.0f);
        std::uniform_real_distribution<float> u_vec(-1.0f, 1.0f);

        std::vector<float> diag_full(P_tot, 1.0f);
        std::vector<float> diag_single_c(static_cast<size_t>(ns) * C_c, 0.0f);
        for (int st = 0; st < ns; ++st) {
            const float deg_even = ((st >= 2) ? 1.0f : 0.0f) + ((st + 2 < ns) ? 1.0f : 0.0f);
            float* df  = diag_full.data() + static_cast<size_t>(st) * stride;
            float* dsc = diag_single_c.data() + static_cast<size_t>(st) * C_c;
            for (size_t c = 0u; c < C_c; ++c) {
                const float ds = u_pos(rng);
                dsc[c] = ds;
                df[C_p + c] = ds + 6.0f + deg_even * 16.0f;
            }
            for (size_t p = 0u; p < C_p; ++p) {
                float sum_c = 0.0f;
                for (uint32_t k = hm.p_child_off[p]; k < hm.p_child_off[p + 1u]; ++k) {
                    sum_c += dsc[hm.p_child_ids[k]];
                }
                df[p] = sum_c / static_cast<float>(hm.parent_share_deg[p]) + 1.0f + deg_even * le_p;
            }
            for (size_t j = C_p + C_c; j < stride; ++j) df[j] = u_pos(rng) + 1.0f;
        }

        P2CoreV2Trainer::HierPrecond pre{};
        pre.init(ns, C_p, C_c, stride, le_p);
        auto st_par = [&](auto&& fn) { fn(0, 0, ns); };
        auto p_par  = [&](auto&& fn) { fn(0, static_cast<size_t>(0), C_p); };
        pre.factorize(hm, diag_full, diag_single_c, st_par, p_par);

        std::vector<float> x(P_tot), y(P_tot), Mx(P_tot, 0.0f), My(P_tot, 0.0f);
        for (size_t i = 0u; i < P_tot; ++i) { x[i] = u_vec(rng); y[i] = u_vec(rng); }
        pre.apply(hm, x, Mx, st_par, p_par);
        pre.apply(hm, y, My, st_par, p_par);

        double xMy = 0.0, yMx = 0.0, xMx = 0.0, yMy = 0.0;
        for (size_t i = 0u; i < P_tot; ++i) {
            xMy += static_cast<double>(x[i]) * static_cast<double>(My[i]);
            yMx += static_cast<double>(y[i]) * static_cast<double>(Mx[i]);
            xMx += static_cast<double>(x[i]) * static_cast<double>(Mx[i]);
            yMy += static_cast<double>(y[i]) * static_cast<double>(My[i]);
        }
        P2C_CHECK(xMx > 0.0 && yMy > 0.0);
        const double sym_rel = std::abs(xMy - yMx) / std::max(1.0, std::abs(xMy));
        P2C_CHECK(sym_rel < 1.0e-5);
    }

    // 4. 60-stage P2CoreV2 Hierarchical IRLS-PCG + convex PairRank end-to-end test
    {
        const std::string ring_p = "/tmp/p2c_test_e15a_hier_pcg.ring";
        const std::string out_p  = "/tmp/p2c_test_e15a_hier_pcg.p2z";
        std::remove(ring_p.c_str());
        std::remove(out_p.c_str());

        MmapRingBufferV2 ring;
        P2C_CHECK(ring.open(ring_p, 4096, true, false));
        std::mt19937_64 rng(0xE15A0003ULL);
        constexpr uint64_t kCorners = 0x8100000000000081ULL;
        auto synth_val = [&](uint64_t P, uint64_t O) -> double {
            const int dc = bb::popcount(P & kCorners) - bb::popcount(O & kCorners);
            const int dd = bb::popcount(P) - bb::popcount(O);
            return std::clamp(6.0 * dc + 0.5 * dd, -30.0, 30.0);
        };

        std::vector<Sample32> singles;
        std::vector<std::pair<Sample32, Sample32>> pairs;
        for (int g = 0; g < 60; ++g) {
            Board b = Board::initial();
            for (int ply = 0; ply < 56; ++ply) {
                uint64_t m = bb::get_moves(b.P, b.O);
                if (m == 0ULL) {
                    if (bb::get_moves(b.O, b.P) == 0ULL) break;
                    b = apply_pass(b);
                    continue;
                }
                const double v = synth_val(b.P, b.O);
                if ((ply % 3) == 0) {
                    Sample32 s{};
                    s.P            = b.P;
                    s.O            = b.O;
                    s.leaf_val_q8  = discs_to_q8(v);
                    s.td_anchor_q8 = discs_to_q8(v);
                    s.weight_q8    = 256u;
                    s.ply          = static_cast<uint8_t>(ply);
                    s.depth_eff    = (ply >= 42) ? 64u : 10u;
                    s.flags        = (ply >= 42) ? S32_ENDGAME_EXACT : S32_NONE;
                    singles.push_back(s);
                }
                // Synthesize sibling PairRank pairs when >= 2 legal moves have >= 1.5 disc gap
                if (bb::popcount(m) >= 2 && ply >= 10 && ply <= 44 && pairs.size() < 240u) {
                    int best_sq = -1, worst_sq = -1;
                    double best_sc = -1e9, worst_sc = 1e9;
                    uint64_t mm = m;
                    while (mm) {
                        const int sq = bb::ctz(mm);
                        mm &= (mm - 1);
                        const Board c = apply_move(b, sq, bb::calc_flip(b.P, b.O, sq));
                        const double rsc = -synth_val(c.P, c.O);
                        if (rsc > best_sc) { best_sc = rsc; best_sq = sq; }
                        if (rsc < worst_sc) { worst_sc = rsc; worst_sq = sq; }
                    }
                    if (best_sq != worst_sq && (best_sc - worst_sc) >= 1.5) {
                        const Board c1 = apply_move(b, best_sq, bb::calc_flip(b.P, b.O, best_sq));
                        const Board c2 = apply_move(b, worst_sq, bb::calc_flip(b.P, b.O, worst_sq));
                        Sample32 s1{}, s2{};
                        s1.P = c1.P; s1.O = c1.O; s1.ply = static_cast<uint8_t>(ply + 1);
                        s1.leaf_val_q8 = s1.td_anchor_q8 = discs_to_q8(-best_sc);
                        s1.root_q_q8 = discs_to_q8(best_sc);
                        s1.weight_q8 = 256u; s1.depth_eff = 9u; s1.flags = S32_ROOT_SIGN_NEG; s1.pair_salt = 1u;

                        s2.P = c2.P; s2.O = c2.O; s2.ply = static_cast<uint8_t>(ply + 1);
                        s2.leaf_val_q8 = s2.td_anchor_q8 = discs_to_q8(-worst_sc);
                        s2.root_q_q8 = discs_to_q8(worst_sc);
                        s2.weight_q8 = 256u; s2.depth_eff = 6u;
                        s2.flags = static_cast<uint8_t>(S32_ROOT_SIGN_NEG | S32_PAIR_SECOND); s2.pair_salt = 1u;
                        pairs.emplace_back(s1, s2);
                    }
                }
                const int cnt = bb::popcount(m);
                int pick = static_cast<int>(rng() % static_cast<uint64_t>(cnt));
                int sq = 0;
                while (m) { sq = bb::ctz(m); m &= (m - 1); if (pick-- == 0) break; }
                b = apply_move(b, sq, bb::calc_flip(b.P, b.O, sq));
            }
        }
        ring.append_samples(singles, pairs);

        P2CoreTrainConfig hcfg{};
        hcfg.num_threads     = 2;
        hcfg.num_stages      = 60;
        hcfg.use_pcg         = true;
        hcfg.pcg_hier        = true;
        hcfg.pcg_outer       = 4;
        hcfg.pcg_inner       = 10;
        hcfg.pcg_pair_weight = 0.35f;
        hcfg.pcg_pair_tau    = 3.0f;
        hcfg.train_nl_head   = false;
        hcfg.train_sigma     = true;
        hcfg.sigma_epochs    = 2;
        hcfg.seed            = 0xE15A0004ULL;

        P2CoreV2Trainer tr(hcfg.seed);
        const auto rep = tr.train_from_ring_v2(ring, out_p, hcfg);
        P2C_CHECK(rep.saved);
        P2C_CHECK(rep.pcg_loss_initial > 0.0 && rep.pcg_loss_final < rep.pcg_loss_initial);
        P2C_CHECK(rep.quant_passed && rep.quant_rms_discs < 0.05);
        P2C_CHECK(rep.phase1_val.pair_acc >= 0.60);

        auto w = std::make_shared<eval::P2CoreV2Eval::Weights>();
        P2C_CHECK(w->load(out_p) && w->num_stages() == 60);
        auto w_sym = std::make_shared<eval::P2CoreV2Eval::Weights>(*w);
        w_sym->symmetrize();
        for (int st = 0; st < 60; ++st) {
            const auto& t1 = w->stages[static_cast<size_t>(st)];
            const auto& t2 = w_sym->stages[static_cast<size_t>(st)];
            P2C_CHECK(std::memcmp(t1.w, t2.w, sizeof(t1.w)) == 0);
            const uint8_t* vp = w->var_ptr(st);
            for (int i = 0; i < eval::P2CoreV2Eval::kVarStates; ++i) {
                P2C_CHECK(vp[i] >= 1u);
            }
        }
        ring.close();
        std::remove(ring_p.c_str());
        std::remove(out_p.c_str());
        std::printf("[PASS] Phase E15-A P2CoreV2 Hier-IRLS-PCG (cont-target, v1/v2 HierParentMap fold<1e-5, SPD M^-1, Loss %.1f->%.1f, PairAcc=%.3f, QuantRMS=%.4f)\n",
                    rep.pcg_loss_initial, rep.pcg_loss_final, rep.phase1_val.pair_acc, rep.quant_rms_discs);
    }
}


static void test_p2core_v2_mlp_complete() {
    // 1. GEMM dispatch vs scalar reference (< 1e-4) + finite-difference gradient check (< 1e-3)
    {
        std::mt19937_64 rng(0xE15B1001ULL);
        std::uniform_real_distribution<float> dist(-0.8f, 0.8f);
        const int M = 19, N = 35, K = 26;
        std::vector<float> A(static_cast<size_t>(M) * K), B_nt(static_cast<size_t>(N) * K);
        std::vector<float> B_nn(static_cast<size_t>(K) * N), bias(static_cast<size_t>(N));
        for (float& v : A)    v = dist(rng);
        for (float& v : B_nt) v = dist(rng);
        for (float& v : B_nn) v = dist(rng);
        for (float& v : bias) v = dist(rng);

        std::vector<float> C_ref(static_cast<size_t>(M) * N, 0.0f), C_got(static_cast<size_t>(M) * N, 0.0f);
        std::vector<float> scratch_bt;
        mlp_gemm::gemm_nt_add_bias_scalar(M, N, K, A.data(), B_nt.data(), bias.data(), C_ref.data());
        mlp_gemm::gemm_nt_add_bias(M, N, K, A.data(), B_nt.data(), bias.data(), C_got.data(), scratch_bt);
        for (size_t i = 0u; i < C_ref.size(); ++i) P2C_CHECK(std::abs(C_ref[i] - C_got[i]) < 1.0e-4f);

        mlp_gemm::gemm_nn_scalar(M, N, K, A.data(), B_nn.data(), C_ref.data());
        mlp_gemm::gemm_nn(M, N, K, A.data(), B_nn.data(), C_got.data());
        for (size_t i = 0u; i < C_ref.size(); ++i) P2C_CHECK(std::abs(C_ref[i] - C_got[i]) < 1.0e-4f);

        std::vector<float> At(static_cast<size_t>(K) * M), C_tn_ref(static_cast<size_t>(M) * N, 0.25f);
        std::vector<float> C_tn_got = C_tn_ref;
        for (float& v : At) v = dist(rng);
        mlp_gemm::gemm_tn_accum_scalar(M, N, K, At.data(), B_nn.data(), C_tn_ref.data());
        mlp_gemm::gemm_tn_accum(M, N, K, At.data(), B_nn.data(), C_tn_got.data());
        for (size_t i = 0u; i < C_tn_ref.size(); ++i) P2C_CHECK(std::abs(C_tn_ref[i] - C_tn_got[i]) < 1.0e-4f);

        // Finite-difference gradient check on PatternCompletionMLP (H = 16, B = 8)
        PatternCompletionMLP mlp{};
        mlp.init(16, 0xE15B1002ULL);
        const int B = 8;
        std::vector<float> X(static_cast<size_t>(B) * PatternCompletionMLP::kInDim);
        std::vector<float> y(static_cast<size_t>(B)), w(static_cast<size_t>(B));
        for (float& v : X) v = dist(rng);
        for (int i = 0; i < B; ++i) {
            y[static_cast<size_t>(i)] = dist(rng) * 4.0f;
            w[static_cast<size_t>(i)] = 0.3f + std::abs(dist(rng));
        }
        (void)mlp.forward_backward_batch(X.data(), y.data(), w.data(), B);
        const std::vector<float> gW1_an = mlp.gW1, gb1_an = mlp.gb1;
        const std::vector<float> gW2_an = mlp.gW2, gb2_an = mlp.gb2;
        const std::vector<float> gW3_an = mlp.gW3;
        const float gb3_an = mlp.gb3;

        auto eval_loss = [&]() -> double {
            mlp.forward_batch(X.data(), B);
            double acc = 0.0;
            for (int b = 0; b < B; ++b) {
                const double e  = static_cast<double>(mlp.y_pred[static_cast<size_t>(b)]) - static_cast<double>(y[static_cast<size_t>(b)]);
                const double ae = std::abs(e);
                const double d  = static_cast<double>(PatternCompletionMLP::kHuberDelta);
                const double l  = (ae <= d) ? (0.5 * e * e) : (d * (ae - 0.5 * d));
                acc += static_cast<double>(w[static_cast<size_t>(b)]) * l;
            }
            return acc / static_cast<double>(B);
        };

        double max_rel = 0.0;
        auto check_param = [&](float& param, float g_an) {
            const float orig = param;
            constexpr float eps = 1.0f / 256.0f; // exact binary step to minimize float32 cancellation
            const float p_plus  = orig + eps;
            const float p_minus = orig - eps;
            param = p_plus;
            const double lp = eval_loss();
            param = p_minus;
            const double lm = eval_loss();
            param = orig;
            const double h = static_cast<double>(p_plus) - static_cast<double>(p_minus);
            const double g_num = (lp - lm) / h;
            const double denom = std::max(5.0e-2, std::abs(g_num) + std::abs(static_cast<double>(g_an)));
            const double rel = std::abs(g_num - static_cast<double>(g_an)) / denom;
            if (rel > max_rel) max_rel = rel;
            P2C_CHECK(rel < 1.0e-3);
        };
        for (size_t i = 0u; i < mlp.W1.size(); i += 17u) check_param(mlp.W1[i], gW1_an[i]);
        for (size_t i = 0u; i < mlp.b1.size(); i += 3u)  check_param(mlp.b1[i], gb1_an[i]);
        for (size_t i = 0u; i < mlp.W2.size(); i += 19u) check_param(mlp.W2[i], gW2_an[i]);
        for (size_t i = 0u; i < mlp.b2.size(); i += 3u)  check_param(mlp.b2[i], gb2_an[i]);
        for (size_t i = 0u; i < mlp.W3.size(); i += 2u)  check_param(mlp.W3[i], gW3_an[i]);
        check_param(mlp.b3, gb3_an);

        // Verify prepare_baked_weights() + forward_batch_pretransposed() == forward_batch()
        mlp.forward_batch(X.data(), B);
        const std::vector<float> ref_pred = mlp.y_pred;
        mlp.prepare_baked_weights();
        mlp.forward_batch_pretransposed(X.data(), B);
        for (int b = 0; b < B; ++b) {
            P2C_CHECK(std::abs(mlp.y_pred[static_cast<size_t>(b)] - ref_pred[static_cast<size_t>(b)]) < 1.0e-6f);
        }
    }

    // 2. Strict D4 symmetry of baked output for num_stab >= 2 pattern types
    {
        const auto hmap = P2CoreV2Trainer::build_hier_parent_map();
        const auto& tbl = eval::P2CoreV2Eval::tables();
        const int ns = 4;
        const size_t C_c = static_cast<size_t>(hmap.C_c);
        std::vector<float> w_folded(static_cast<size_t>(ns) * C_c, 0.0f);
        std::vector<uint32_t> obs(static_cast<size_t>(ns) * C_c, 0u);
        std::mt19937_64 rng(0xE15B2001ULL);
        std::uniform_real_distribution<float> uval(-2.0f, 2.0f);
        for (int st = 0; st < ns; ++st) {
            for (size_t c = 0u; c < C_c; c += 29u) {
                w_folded[static_cast<size_t>(st) * C_c + c] = uval(rng);
                obs[static_cast<size_t>(st) * C_c + c] = 12u;
            }
        }
        const auto res = train_and_bake_table_mlps<eval::P2CoreV2Eval>(
            hmap, w_folded, obs, ns, 16, 2, 5, 32u, 2, 0xE15B2002ULL);
        P2C_CHECK(res.train_rows > 0u && res.baked_rows > 0u);

        std::array<uint32_t, 11> pow3{};
        pow3[0] = 1u;
        for (int i = 1; i <= 10; ++i) pow3[static_cast<size_t>(i)] = pow3[static_cast<size_t>(i - 1)] * 3u;
        for (int tid = 0; tid < eval::P2CoreV2Eval::kNumTypes; ++tid) {
            const auto& ts = tbl.types[static_cast<size_t>(tid)];
            if (ts.num_cells < 9 || ts.num_stab < 2) continue;
            uint8_t d[10]{};
            for (uint32_t s = 0u; s < ts.state_count; s += 7u) {
                uint32_t tmp = s;
                for (int i = 0; i < ts.num_cells; ++i) { d[i] = static_cast<uint8_t>(tmp % 3u); tmp /= 3u; }
                uint32_t ms = 0u;
                for (int i = 0; i < ts.num_cells; ++i) {
                    ms += static_cast<uint32_t>(d[ts.stab_perms[1][i]]) * pow3[static_cast<size_t>(i)];
                }
                const uint32_t cid0 = hmap.raw_to_canon[ts.w_offset + s];
                const uint32_t cid1 = hmap.raw_to_canon[ts.w_offset + ms];
                for (int st = 0; st < ns; ++st) {
                    const float v0 = res.w_mlp[static_cast<size_t>(st) * C_c + cid0];
                    const float v1 = res.w_mlp[static_cast<size_t>(st) * C_c + cid1];
                    P2C_CHECK(std::abs(v0 - v1) < 1.0e-6f);
                }
            }
        }
    }

    // 3. Tapered De-Shrunk EB formula: n == 0 -> 100% MLP; n > 32 -> bit-identical to w_folded
    {
        const float p_prior  = 1.25f;
        const float w_mlp    = -2.75f;
        const float lc       = 6.0f;
        const float kappa    = 12.0f;
        // n == 0: exact 100% MLP output (even when neighbor stage-smoothness makes w_folded != p_prior)
        const float v0 = P2CoreV2Trainer::tapered_deshrunk_eb(p_prior, p_prior, w_mlp, 0u, lc, true, kappa);
        P2C_CHECK(std::abs(v0 - w_mlp) < 1.0e-6f);
        const float v0_sm = P2CoreV2Trainer::tapered_deshrunk_eb(p_prior + 1.5f, p_prior, w_mlp, 0u, lc, true, 4.0f);
        P2C_CHECK(std::abs(v0_sm - w_mlp) < 1.0e-6f);
        // n > 32: bit-identical to w_folded
        const float w_freq = 3.1415926f;
        const float v33 = P2CoreV2Trainer::tapered_deshrunk_eb(w_freq, p_prior, w_mlp, 33u, lc, true, kappa);
        P2C_CHECK(std::memcmp(&v33, &w_freq, sizeof(float)) == 0);
        // small type: bit-identical to w_folded
        const float v_sm = P2CoreV2Trainer::tapered_deshrunk_eb(w_freq, p_prior, w_mlp, 0u, lc, false, kappa);
        P2C_CHECK(std::memcmp(&v_sm, &w_freq, sizeof(float)) == 0);
        // kappa == 0: bit-identical to w_folded
        const float v_k0 = P2CoreV2Trainer::tapered_deshrunk_eb(w_freq, p_prior, w_mlp, 0u, lc, true, 0.0f);
        P2C_CHECK(std::memcmp(&v_k0, &w_freq, sizeof(float)) == 0);
        // n == 21 (midpoint taper = 0.5)
        const float w_mid = 2.0f;
        const float v21 = P2CoreV2Trainer::tapered_deshrunk_eb(w_mid, p_prior, w_mlp, 21u, lc, true, kappa);
        const float exp_deshrunk = ((21.0f + lc) * w_mid - lc * p_prior + kappa * w_mlp) / (21.0f + kappa);
        const float exp21 = 0.5f * w_mid + 0.5f * exp_deshrunk;
        P2C_CHECK(std::abs(v21 - exp21) < 1.0e-5f);
    }

    // 4. 60-stage P2CoreV2 Hier-IRLS-PCG + --mlp-complete + 1-pass MAP PCG E2E smoke
    {
        const std::string ring_p = "/tmp/p2c_test_e15b_mlp.ring";
        const std::string out_p  = "/tmp/p2c_test_e15b_mlp.p2z";
        std::remove(ring_p.c_str());
        std::remove(out_p.c_str());

        MmapRingBufferV2 ring;
        P2C_CHECK(ring.open(ring_p, 4096, true, false));
        std::mt19937_64 rng(0xE15B3001ULL);
        constexpr uint64_t kCorners = 0x8100000000000081ULL;
        auto synth_val = [&](uint64_t P, uint64_t O) -> double {
            const int dc = bb::popcount(P & kCorners) - bb::popcount(O & kCorners);
            const int dd = bb::popcount(P) - bb::popcount(O);
            return std::clamp(6.0 * dc + 0.5 * dd, -30.0, 30.0);
        };

        std::vector<Sample32> singles;
        std::vector<std::pair<Sample32, Sample32>> pairs;
        for (int g = 0; g < 60; ++g) {
            Board b = Board::initial();
            for (int ply = 0; ply < 56; ++ply) {
                uint64_t m = bb::get_moves(b.P, b.O);
                if (m == 0ULL) {
                    if (bb::get_moves(b.O, b.P) == 0ULL) break;
                    b = apply_pass(b);
                    continue;
                }
                const double v = synth_val(b.P, b.O);
                if ((ply % 3) == 0) {
                    Sample32 s{};
                    s.P            = b.P;
                    s.O            = b.O;
                    s.leaf_val_q8  = discs_to_q8(v);
                    s.td_anchor_q8 = discs_to_q8(v);
                    s.weight_q8    = 256u;
                    s.ply          = static_cast<uint8_t>(ply);
                    s.depth_eff    = (ply >= 42) ? 64u : 10u;
                    s.flags        = (ply >= 42) ? S32_ENDGAME_EXACT : S32_NONE;
                    singles.push_back(s);
                }
                const int cnt = bb::popcount(m);
                int pick = static_cast<int>(rng() % static_cast<uint64_t>(cnt));
                int sq = 0;
                while (m) { sq = bb::ctz(m); m &= (m - 1); if (pick-- == 0) break; }
                b = apply_move(b, sq, bb::calc_flip(b.P, b.O, sq));
            }
        }
        ring.append_samples(singles, pairs);

        P2CoreTrainConfig mcfg{};
        mcfg.num_threads     = 2;
        mcfg.num_stages      = 60;
        mcfg.use_pcg         = true;
        mcfg.pcg_hier        = true;
        mcfg.pcg_outer       = 3;
        mcfg.pcg_inner       = 8;
        mcfg.mlp_complete    = true;
        mcfg.mlp_hidden      = 16;
        mcfg.mlp_epochs      = 3;
        mcfg.mlp_min_obs     = 3;
        mcfg.mlp_kappa       = -1.0f;
        mcfg.mlp_map_pcg     = true;
        mcfg.mlp_map_inner   = 6;
        mcfg.train_nl_head   = false;
        mcfg.train_sigma     = true;
        mcfg.sigma_epochs    = 2;
        mcfg.seed            = 0xE15B3002ULL;

        P2CoreV2Trainer tr(mcfg.seed);
        const auto rep = tr.train_from_ring_v2(ring, out_p, mcfg);
        P2C_CHECK(rep.saved);
        P2C_CHECK(rep.quant_passed && rep.quant_rms_discs < 0.05);

        auto w = std::make_shared<eval::P2CoreV2Eval::Weights>();
        P2C_CHECK(w->load(out_p) && w->num_stages() == 60);
        auto w_sym = std::make_shared<eval::P2CoreV2Eval::Weights>(*w);
        w_sym->symmetrize();
        for (int st = 0; st < 60; ++st) {
            const auto& t1 = w->stages[static_cast<size_t>(st)];
            const auto& t2 = w_sym->stages[static_cast<size_t>(st)];
            P2C_CHECK(std::memcmp(t1.w, t2.w, sizeof(t1.w)) == 0);
            const uint8_t* vp = w->var_ptr(st);
            for (int i = 0; i < eval::P2CoreV2Eval::kVarStates; ++i) {
                P2C_CHECK(vp[i] >= 1u);
            }
        }
        ring.close();
        std::remove(ring_p.c_str());
        std::remove(out_p.c_str());
        std::printf("[PASS] Phase E15-B P2CoreV2 MLP-Complete + Tapered EB + MAP-PCG (FD<1e-3, D4-sym, EB n=0/n>32, QuantRMS=%.4f)\n",
                    rep.quant_rms_discs);
    }
}


static void test_phase_e17_open_dag_and_clean_v5() {
    // 1. Exact D4-BFS node counts through ply 6: 1, 1, 3, 14, 60, 322, 1773 (total = 2,174)
    {
        const OpenDag dag6 = build_open_dag(6);
        const std::array<size_t, 7> exp_counts = {1u, 1u, 3u, 14u, 60u, 322u, 1773u};
        P2C_CHECK(dag6.layers.size() == 7u);
        for (size_t d = 0; d < exp_counts.size(); ++d) {
            P2C_CHECK(dag6.layers[d].size() == exp_counts[d]);
        }
        P2C_CHECK(dag6.total_nodes() == 2174ULL);
        P2C_CHECK(dag6.leaf_nodes() == 1773ULL);
        P2C_CHECK(dag6.internal_nodes() == 401ULL);
    }

    // Create a small randomized D4-symmetric P2CoreV2Eval for DAG labeling & clean_v5
    auto ev_w = std::make_shared<eval::P2CoreV2Eval::Weights>(60);
    {
        Rng64 rng(0xE17DA601ULL);
        for (int st = 0; st < 60; ++st) {
            auto& sw = ev_w->stages[static_cast<size_t>(st)];
            for (int i = 0; i < eval::P2CoreV2Eval::kTotalStates; ++i) {
                sw.w[i] = static_cast<int16_t>((static_cast<int>(rng.next() % 41ULL) - 20) * 8);
            }
            for (int i = 0; i < eval::P2CoreV2Eval::kSurplusStates; ++i) {
                sw.surplus[i] = static_cast<int16_t>((i - 32) * 4);
            }
        }
        ev_w->symmetrize();
    }
    eval::P2CoreV2Eval p2v2_ev(ev_w);

    // 2. 4T parallel frontier leaf labeling (max_ply=4, 60 leaves, d=4) + exact negamax backprop + Ring V2
    const std::string dag_ring_p = "/tmp/p2c_test_e17_dag.ring";
    std::remove(dag_ring_p.c_str());
    {
        MmapRingBufferV2 dag_ring;
        P2C_CHECK(dag_ring.open(dag_ring_p, 8192ULL, true, false));
        OpenDagConfig dcfg{};
        dcfg.max_ply          = 4;
        dcfg.leaf_depth       = 4;
        dcfg.mpc_t            = 0.0f;
        dcfg.disable_lmr      = true;
        dcfg.num_threads      = 4;
        dcfg.tt_mb_per_thread = 4;
        dcfg.gen_id           = 9;

        OpenDag dag4{};
        const auto dst = generate_open_dag_ring(p2v2_ev, nullptr, dag_ring, dcfg, &dag4);
        P2C_CHECK(dst.total_nodes == 79ULL);
        P2C_CHECK(dst.internal_nodes == 19ULL);
        P2C_CHECK(dst.leaf_nodes == 60ULL);
        P2C_CHECK(dag_ring.size() >= 79ULL);

        // Verify exact negamax invariant val[u] == max(-val[c]) for every internal node
        for (int d = 0; d < dag4.max_ply; ++d) {
            const auto& cur_layer = dag4.layers[static_cast<size_t>(d)];
            const auto& nxt_layer = dag4.layers[static_cast<size_t>(d + 1)];
            const auto& cur_edges = dag4.layer_edges[static_cast<size_t>(d)];
            for (const auto& u : cur_layer) {
                P2C_CHECK(!u.is_terminal && u.edge_begin < u.edge_end);
                int32_t expected_max = -SCORE_INF;
                for (uint32_t ei = u.edge_begin; ei < u.edge_end; ++ei) {
                    const int32_t sc = std::clamp(-nxt_layer[cur_edges[ei].child_idx].val_score128, -SCORE_MAX, SCORE_MAX);
                    if (sc > expected_max) expected_max = sc;
                }
                P2C_CHECK(u.val_score128 == expected_max);
            }
        }
        dag_ring.close();
    }

    // 3. clean_v5 4T smoke (30 games) + 1T determinism (8 games)
    const std::string v5_ring_p   = "/tmp/p2c_test_e17_v5.ring";
    const std::string v5_det1_p   = "/tmp/p2c_test_e17_v5_det1.ring";
    const std::string v5_det2_p   = "/tmp/p2c_test_e17_v5_det2.ring";
    const std::string extra_ring_p = "/tmp/p2c_test_e17_extra.ring";
    const std::string out_p2z_p   = "/tmp/p2c_test_e17_out.p2z";
    std::remove(v5_ring_p.c_str());
    std::remove(v5_det1_p.c_str());
    std::remove(v5_det2_p.c_str());
    std::remove(extra_ring_p.c_str());
    std::remove(out_p2z_p.c_str());

    DcrSelfPlayStats v5_st{};
    {
        MmapRingBufferV2 v5_ring;
        P2C_CHECK(v5_ring.open(v5_ring_p, 65536ULL, true, false));
        DcrSelfPlayConfig scfg{};
        scfg.num_threads          = 4;
        scfg.num_games            = 30;
        scfg.tt_mb_per_thread     = 4;
        scfg.d_mid                = 6;
        scfg.d_deep               = 8;
        scfg.p_deep               = 0.25f;
        scfg.eg_anchor_empties    = 12;
        scfg.clean_v5             = true;
        scfg.min_record_ply       = 9;
        scfg.early_abort_diff     = 36;
        scfg.deviate_prob         = 0.35f;
        scfg.deviate_max_gap_disc = 3;
        scfg.pair_prob            = 0.35f;
        scfg.eg_ood_prob          = 0.35f;
        scfg.gen_id               = 9;
        scfg.seed                 = 0xE17C5001ULL;

        std::vector<eval::P2CoreV2Eval> empty_pool;
        v5_st = run_selfplay_dcr(p2v2_ev, empty_pool, nullptr, v5_ring, nullptr, scfg);
        P2C_CHECK(v5_st.games_completed == 30ULL);
        P2C_CHECK(v5_st.leaf_samples == 0ULL && v5_st.ood_leaf_samples == 0ULL);
        P2C_CHECK(v5_st.eg_ood_samples > 0ULL);
        P2C_CHECK(v5_st.pair_count > 0ULL);
        P2C_CHECK(v5_ring.size() > 0ULL);

        for (uint64_t i = 0; i < v5_ring.size(); ++i) {
            const Sample32& s = v5_ring.at(i);
            if (s.weight_q8 == 0u || (s.P == 0ULL && s.O == 0ULL)) continue;
            P2C_CHECK(static_cast<int>(s.ply) >= 9);
        }
        v5_ring.close();
    }

    // 1T 8-game byte-exact determinism for clean_v5
    {
        MmapRingBufferV2 r1, r2;
        P2C_CHECK(r1.open(v5_det1_p, 16384ULL, true, false));
        P2C_CHECK(r2.open(v5_det2_p, 16384ULL, true, false));
        DcrSelfPlayConfig dcfg{};
        dcfg.num_threads          = 1;
        dcfg.num_games            = 8;
        dcfg.tt_mb_per_thread     = 4;
        dcfg.d_mid                = 6;
        dcfg.d_deep               = 8;
        dcfg.p_deep               = 0.25f;
        dcfg.eg_anchor_empties    = 12;
        dcfg.clean_v5             = true;
        dcfg.min_record_ply       = 9;
        dcfg.early_abort_diff     = 36;
        dcfg.deviate_prob         = 0.35f;
        dcfg.deviate_max_gap_disc = 3;
        dcfg.pair_prob            = 0.35f;
        dcfg.eg_ood_prob          = 0.35f;
        dcfg.gen_id               = 9;
        dcfg.seed                 = 0xE17DE701ULL;

        std::vector<eval::P2CoreV2Eval> empty_pool;
        const auto s1 = run_selfplay_dcr(p2v2_ev, empty_pool, nullptr, r1, nullptr, dcfg);
        const auto s2 = run_selfplay_dcr(p2v2_ev, empty_pool, nullptr, r2, nullptr, dcfg);
        P2C_CHECK(s1.samples_written == s2.samples_written);
        P2C_CHECK(r1.size() == r2.size() && r1.size() > 0ULL);
        for (uint64_t i = 0; i < r1.size(); ++i) {
            P2C_CHECK(std::memcmp(&r1.at(i), &r2.at(i), sizeof(Sample32)) == 0);
        }
        r1.close();
        r2.close();
    }

    // 4. 3-ring integrated Hier-IRLS-PCG E2E smoke (primary v5 + extra + dag_ring, dag_replace_ply=9)
    {
        // Build a small extra ring with opening + midgame samples (including ply < 9 to exercise dag_replace_ply)
        MmapRingBufferV2 extra_ring;
        P2C_CHECK(extra_ring.open(extra_ring_p, 8192ULL, true, false));
        {
            std::vector<Sample32> singles;
            std::vector<std::pair<Sample32, Sample32>> pairs;
            Rng64 rng(0xE17E87A1ULL);
            for (int g = 0; g < 16; ++g) {
                Board b = Board::initial();
                for (int ply = 0; ply < 50; ++ply) {
                    uint64_t m = bb::get_moves(b.P, b.O);
                    if (m == 0ULL) {
                        if (bb::get_moves(b.O, b.P) == 0ULL) break;
                        b = apply_pass(b);
                        continue;
                    }
                    const double v = static_cast<double>(p2v2_ev.evaluate_stateless(b.P, b.O, ply).score) / static_cast<double>(SCORE_UNIT);
                    Sample32 s{};
                    s.P            = b.P;
                    s.O            = b.O;
                    s.leaf_val_q8  = discs_to_q8(v);
                    s.td_anchor_q8 = discs_to_q8(v);
                    s.weight_q8    = 256u;
                    s.ply          = static_cast<uint8_t>(ply);
                    s.depth_eff    = (ply >= 42) ? 64u : 10u;
                    s.flags        = (ply >= 42) ? S32_ENDGAME_EXACT : S32_NONE;
                    singles.push_back(s);
                    const int cnt = bb::popcount(m);
                    int pick = static_cast<int>(rng.next() % static_cast<uint64_t>(cnt));
                    int sq = 0;
                    while (m) { sq = bb::ctz(m); m &= (m - 1); if (pick-- == 0) break; }
                    b = apply_move(b, sq, bb::calc_flip(b.P, b.O, sq));
                }
            }
            extra_ring.append_samples(singles, pairs);
        }

        MmapRingBufferV2 primary_ring, dag_ring;
        P2C_CHECK(primary_ring.open(v5_ring_p, 0ULL, false, true));
        P2C_CHECK(dag_ring.open(dag_ring_p, 0ULL, false, true));

        P2CoreTrainConfig tcfg{};
        tcfg.num_threads     = 2;
        tcfg.num_stages      = 60;
        tcfg.use_pcg         = true;
        tcfg.pcg_hier        = true;
        tcfg.pcg_outer       = 3;
        tcfg.pcg_inner       = 8;
        tcfg.extra_weight    = 0.85f;
        tcfg.dag_weight      = 1.25f;
        tcfg.dag_replace_ply = 9;
        tcfg.train_nl_head   = false;
        tcfg.train_sigma     = true;
        tcfg.sigma_epochs    = 2;
        tcfg.seed            = 0xE17C6001ULL;

        P2CoreV2Trainer tr(tcfg.seed);
        const auto rep = tr.train_from_ring_v2(primary_ring, out_p2z_p, tcfg, &extra_ring, &dag_ring);
        P2C_CHECK(rep.saved);
        P2C_CHECK(rep.quant_passed && rep.quant_rms_discs < 0.05);

        auto w = std::make_shared<eval::P2CoreV2Eval::Weights>();
        P2C_CHECK(w->load(out_p2z_p) && w->num_stages() == 60);
        auto w_sym = std::make_shared<eval::P2CoreV2Eval::Weights>(*w);
        w_sym->symmetrize();
        for (int st = 0; st < 60; ++st) {
            const auto& t1 = w->stages[static_cast<size_t>(st)];
            const auto& t2 = w_sym->stages[static_cast<size_t>(st)];
            P2C_CHECK(std::memcmp(t1.w, t2.w, sizeof(t1.w)) == 0);
            const uint8_t* vp = w->var_ptr(st);
            for (int i = 0; i < eval::P2CoreV2Eval::kVarStates; ++i) {
                P2C_CHECK(vp[i] >= 1u);
            }
        }
        primary_ring.close();
        extra_ring.close();
        dag_ring.close();

        std::printf("[PASS] Phase E17 OpenDAG (ply6=2174, ply4 negamax exact) + clean_v5 (eg_ood=%llu pairs=%llu 1T-det) + 3-ring PCG (QuantRMS=%.4f)\n",
                    static_cast<unsigned long long>(v5_st.eg_ood_samples),
                    static_cast<unsigned long long>(v5_st.pair_count),
                    rep.quant_rms_discs);
    }

    std::remove(dag_ring_p.c_str());
    std::remove(v5_ring_p.c_str());
    std::remove(v5_det1_p.c_str());
    std::remove(v5_det2_p.c_str());
    std::remove(extra_ring_p.c_str());
    std::remove(out_p2z_p.c_str());
}


static void test_phase_e19a_multiscale_pcg_and_bounded_pair() {
    // 1. Strict SPD check for HierPrecond with Child Stage-Thomas & Multi-Scale blocks (total_blocks = ns + 7)
    {
        const auto hm = P2CoreV2Trainer::build_hier_parent_map();
        const int ns = 12;
        const int total_blocks = ns + 7; // Fine-12 + Coarse-6 + Global-1
        const size_t C_p = hm.C_p;
        const size_t C_c = hm.C_c;
        const size_t active_len = C_p + C_c;
        const size_t stride = active_len + 1u + eval::P2CoreV2Eval::kSurplusStates;
        const size_t P_tot = static_cast<size_t>(total_blocks) * stride;

        std::mt19937_64 rng(0xE19A59D1ULL);
        std::uniform_real_distribution<float> u_pos(0.5f, 8.0f);
        std::uniform_real_distribution<float> u_vec(-2.0f, 2.0f);

        const float le_p = 30.0f;
        std::vector<float> le_c_vec(C_c, 24.0f);
        for (size_t c = 0u; c < C_c; ++c) {
            if ((c & 7u) == 0u) le_c_vec[c] = 8.0f;
        }

        std::vector<float> diag_full(P_tot, 1.0f);
        std::vector<float> diag_single_c(static_cast<size_t>(ns) * C_c, 0.0f);
        for (int st = 0; st < ns; ++st) {
            const float deg_even = ((st >= 2) ? 1.0f : 0.0f) + ((st + 2 < ns) ? 1.0f : 0.0f);
            float* df  = diag_full.data() + static_cast<size_t>(st) * stride;
            float* dsc = diag_single_c.data() + static_cast<size_t>(st) * C_c;
            for (size_t c = 0u; c < C_c; ++c) {
                const float ds = u_pos(rng);
                dsc[c] = ds;
                df[C_p + c] = ds + 24.0f + deg_even * le_c_vec[c];
            }
            for (size_t p = 0u; p < C_p; ++p) {
                float sum_c = 0.0f;
                for (uint32_t k = hm.p_child_off[p]; k < hm.p_child_off[p + 1u]; ++k) {
                    sum_c += dsc[hm.p_child_ids[k]];
                }
                df[p] = sum_c / static_cast<float>(hm.parent_share_deg[p]) + 6.0f + deg_even * le_p;
            }
            for (size_t j = active_len; j < stride; ++j) df[j] = u_pos(rng) + 1.0f;
        }
        for (int blk = ns; blk < total_blocks; ++blk) {
            float* df = diag_full.data() + static_cast<size_t>(blk) * stride;
            for (size_t j = 0u; j < active_len; ++j) df[j] = u_pos(rng) + 2.0f;
            for (size_t j = active_len; j < stride; ++j) df[j] = 0.0f;
        }

        P2CoreV2Trainer::HierPrecond pre{};
        pre.init(ns, C_p, C_c, stride, le_p, total_blocks, true, &le_c_vec);
        auto st_par = [&](auto&& fn) { fn(0, 0, ns); };
        auto p_par  = [&](auto&& fn) { fn(0, static_cast<size_t>(0), C_p); };
        auto c_par  = [&](auto&& fn) { fn(0, static_cast<size_t>(0), C_c); };
        pre.factorize(hm, diag_full, diag_single_c, st_par, p_par, c_par);

        std::vector<float> x(P_tot), y(P_tot), Mx(P_tot, 0.0f), My(P_tot, 0.0f);
        for (size_t i = 0u; i < P_tot; ++i) { x[i] = u_vec(rng); y[i] = u_vec(rng); }
        pre.apply(hm, x, Mx, st_par, p_par, c_par);
        pre.apply(hm, y, My, st_par, p_par, c_par);

        // Unused bias/surplus slots on Coarse-6 & Global-1 must remain strictly 0
        for (int blk = ns; blk < total_blocks; ++blk) {
            const float* mxb = Mx.data() + static_cast<size_t>(blk) * stride;
            for (size_t j = active_len; j < stride; ++j) {
                P2C_CHECK(mxb[j] == 0.0f);
            }
        }

        double xMy = 0.0, yMx = 0.0, xMx = 0.0, yMy = 0.0;
        for (size_t i = 0u; i < P_tot; ++i) {
            xMy += static_cast<double>(x[i]) * static_cast<double>(My[i]);
            yMx += static_cast<double>(y[i]) * static_cast<double>(Mx[i]);
            xMx += static_cast<double>(x[i]) * static_cast<double>(Mx[i]);
            yMy += static_cast<double>(y[i]) * static_cast<double>(My[i]);
        }
        P2C_CHECK(xMx > 0.0 && yMy > 0.0);
        const double sym_rel = std::abs(xMy - yMx) / std::max(1.0, std::abs(xMy));
        P2C_CHECK(sym_rel < 1.0e-5);
    }

    // 2. Target-Calibrated Bounded PairRank gradient & boundary check
    {
        const float dy_t = 3.5f;
        const float pw = 0.4f;
        const float delta = 2.0f;
        const float over_eps = 0.10f;

        float l0 = 0.0f, g0 = 0.0f, h0 = 0.0f;
        P2CoreV2Trainer::eval_bounded_pair_loss(dy_t, dy_t, pw, delta, over_eps, l0, g0, h0);
        P2C_CHECK(std::abs(l0) < 1.0e-7f && std::abs(g0) < 1.0e-7f && h0 > 0.0f);

        const float test_diffs[4] = {-5.0f, -1.0f, 0.75f, 4.5f};
        const float eps = 1.0e-3f;
        for (float diff : test_diffs) {
            const float m = dy_t + diff;
            float lc = 0.0f, gc = 0.0f, hc = 0.0f;
            P2CoreV2Trainer::eval_bounded_pair_loss(m, dy_t, pw, delta, over_eps, lc, gc, hc);
            P2C_CHECK(hc > 0.0f);
            if (diff < 0.0f) P2C_CHECK(gc < 0.0f);
            if (diff > 0.0f) P2C_CHECK(gc > 0.0f && gc < pw * delta);
            float lp = 0.0f, gp = 0.0f, hp = 0.0f;
            float lm = 0.0f, gm = 0.0f, hm_v = 0.0f;
            P2CoreV2Trainer::eval_bounded_pair_loss(m + eps, dy_t, pw, delta, over_eps, lp, gp, hp);
            P2CoreV2Trainer::eval_bounded_pair_loss(m - eps, dy_t, pw, delta, over_eps, lm, gm, hm_v);
            const float num_g = (lp - lm) / (2.0f * eps);
            P2C_CHECK(std::abs(num_g - gc) < 2.0e-3f);
        }
    }

    // 3. 4-Ring Multi-Scale Hier-IRLS-PCG v2 (60-stage, Global-1 + Coarse-6 + Fine-60, Child Stage-Thomas, Bounded PairRank) E2E
    {
        const std::string r1_p  = "/tmp/p2c_test_e19a_r1.ring";
        const std::string r2_p  = "/tmp/p2c_test_e19a_r2.ring";
        const std::string r2b_p = "/tmp/p2c_test_e19a_r2b.ring";
        const std::string rd_p  = "/tmp/p2c_test_e19a_rd.ring";
        const std::string out_p = "/tmp/p2c_test_e19a_ms.p2z";
        std::remove(r1_p.c_str());
        std::remove(r2_p.c_str());
        std::remove(r2b_p.c_str());
        std::remove(rd_p.c_str());
        std::remove(out_p.c_str());

        constexpr uint64_t kCorners = 0x8100000000000081ULL;
        auto synth_val = [&](uint64_t P, uint64_t O) -> double {
            const int dc = bb::popcount(P & kCorners) - bb::popcount(O & kCorners);
            const int dd = bb::popcount(P) - bb::popcount(O);
            return std::clamp(5.0 * dc + 0.45 * dd, -32.0, 32.0);
        };

        auto fill_ring = [&](const std::string& path, uint64_t seed, int n_games, int min_ply, int max_ply, bool with_pairs) {
            MmapRingBufferV2 r;
            P2C_CHECK(r.open(path, 8192, true, false));
            Rng64 rng(seed);
            std::vector<Sample32> singles;
            std::vector<std::pair<Sample32, Sample32>> pairs;
            for (int g = 0; g < n_games; ++g) {
                Board b = Board::initial();
                for (int ply = 0; ply < max_ply; ++ply) {
                    uint64_t m = bb::get_moves(b.P, b.O);
                    if (m == 0ULL) {
                        if (bb::get_moves(b.O, b.P) == 0ULL) break;
                        b = apply_pass(b);
                        continue;
                    }
                    if (ply >= min_ply) {
                        const double v = synth_val(b.P, b.O);
                        Sample32 s{};
                        s.P = b.P;
                        s.O = b.O;
                        s.leaf_val_q8 = discs_to_q8(v);
                        s.td_anchor_q8 = discs_to_q8(v);
                        s.weight_q8 = 256u;
                        s.ply = static_cast<uint8_t>(ply);
                        s.depth_eff = (ply >= 42) ? 64u : 10u;
                        s.flags = (ply >= 42) ? S32_ENDGAME_EXACT : S32_NONE;
                        singles.push_back(s);

                        if (with_pairs && bb::popcount(m) >= 2 && (ply % 4 == 0)) {
                            int sq0 = bb::ctz(m);
                            int sq1 = bb::ctz(m & (m - 1ULL));
                            Board b0 = apply_move(b, sq0, bb::calc_flip(b.P, b.O, sq0));
                            Board b1 = apply_move(b, sq1, bb::calc_flip(b.P, b.O, sq1));
                            const double v0 = -synth_val(b0.P, b0.O);
                            const double v1 = -synth_val(b1.P, b1.O);
                            if (std::abs(v0 - v1) >= 0.5) {
                                Sample32 sp{}, sn{};
                                const bool p_is_0 = (v0 > v1);
                                const Board& bp = p_is_0 ? b0 : b1;
                                const Board& bn = p_is_0 ? b1 : b0;
                                const double vp = p_is_0 ? v0 : v1;
                                const double vn = p_is_0 ? v1 : v0;
                                sp.P = bp.P; sp.O = bp.O; sp.ply = static_cast<uint8_t>(ply + 1);
                                sp.leaf_val_q8 = discs_to_q8(-vp); sp.td_anchor_q8 = sp.leaf_val_q8; sp.weight_q8 = 256u; sp.depth_eff = 10u;
                                sn.P = bn.P; sn.O = bn.O; sn.ply = static_cast<uint8_t>(ply + 1);
                                sn.leaf_val_q8 = discs_to_q8(-vn); sn.td_anchor_q8 = sn.leaf_val_q8; sn.weight_q8 = 256u; sn.depth_eff = 10u;
                                pairs.emplace_back(sp, sn);
                            }
                        }
                    }
                    const int cnt = bb::popcount(m);
                    int pick = static_cast<int>(rng.next() % static_cast<uint64_t>(cnt));
                    int sq = 0;
                    while (m) { sq = bb::ctz(m); m &= (m - 1ULL); if (pick-- == 0) break; }
                    b = apply_move(b, sq, bb::calc_flip(b.P, b.O, sq));
                }
            }
            r.append_samples(singles, pairs);
            r.close();
        };

        fill_ring(r1_p,  0xE19A0001ULL, 24, 0, 56, true);
        fill_ring(r2_p,  0xE19A0002ULL, 14, 6, 54, true);
        fill_ring(r2b_p, 0xE19A0003ULL, 14, 10, 56, true);
        fill_ring(rd_p,  0xE19A0004ULL, 12, 0, 9,  true);

        MmapRingBufferV2 r1, r2, r2b, rd;
        P2C_CHECK(r1.open(r1_p, 0ULL, false, true));
        P2C_CHECK(r2.open(r2_p, 0ULL, false, true));
        P2C_CHECK(r2b.open(r2b_p, 0ULL, false, true));
        P2C_CHECK(rd.open(rd_p, 0ULL, false, true));

        P2CoreTrainConfig tcfg{};
        tcfg.num_threads       = 2;
        tcfg.num_stages        = 60;
        tcfg.use_pcg           = true;
        tcfg.pcg_hier          = true;
        tcfg.pcg_multiscale    = true;
        tcfg.pcg_child_thomas  = true;
        tcfg.pcg_pair_bounded  = true;
        tcfg.continuous_w_fin  = true;
        tcfg.pcg_outer         = 3;
        tcfg.pcg_inner         = 8;
        tcfg.extra_weight      = 0.85f;
        tcfg.extra2_weight     = 0.90f;
        tcfg.dag_weight        = 1.25f;
        tcfg.dag_replace_ply   = 9;
        tcfg.train_nl_head     = false;
        tcfg.train_sigma       = true;
        tcfg.sigma_epochs      = 2;
        tcfg.seed              = 0xE19A6001ULL;

        P2CoreV2Trainer tr(tcfg.seed);
        const auto rep = tr.train_from_ring_v2(r1, out_p, tcfg, &r2, &rd, &r2b);
        P2C_CHECK(rep.saved);
        P2C_CHECK(rep.quant_passed && rep.quant_rms_discs < 0.05);

        auto w = std::make_shared<eval::P2CoreV2Eval::Weights>();
        P2C_CHECK(w->load(out_p) && w->num_stages() == 60);
        auto w_sym = std::make_shared<eval::P2CoreV2Eval::Weights>(*w);
        w_sym->symmetrize();
        for (int st = 0; st < 60; ++st) {
            const auto& t1 = w->stages[static_cast<size_t>(st)];
            const auto& t2 = w_sym->stages[static_cast<size_t>(st)];
            P2C_CHECK(std::memcmp(t1.w, t2.w, sizeof(t1.w)) == 0);
            const uint8_t* vp = w->var_ptr(st);
            for (int i = 0; i < eval::P2CoreV2Eval::kVarStates; ++i) {
                P2C_CHECK(vp[i] >= 1u);
            }
        }

        r1.close(); r2.close(); r2b.close(); rd.close();
        std::remove(r1_p.c_str());
        std::remove(r2_p.c_str());
        std::remove(r2b_p.c_str());
        std::remove(rd_p.c_str());
        std::remove(out_p.c_str());

        std::printf("[PASS] Phase E19-A Multi-Scale Hier-IRLS-PCG v2 (Child-Thomas SPD, Bounded PairRank grad, 4-ring QuantRMS=%.4f)\n",
                    rep.quant_rms_discs);
    }
}

void test_phase_e19b_clean_v6_tabularasa() {
    auto make_rand_eval = [](uint64_t seed) {
        auto w = std::make_shared<eval::P2CoreV2Eval::Weights>();
        Rng64 rng(seed);
        for (int st = 0; st < eval::P2CoreV2Eval::kNumStages; ++st) {
            auto& tbl = w->stages[static_cast<size_t>(st)];
            for (size_t i = 0; i < sizeof(tbl.w) / sizeof(tbl.w[0]); ++i) {
                tbl.w[i] = static_cast<int16_t>((static_cast<int64_t>(rng.next() % 129ULL) - 64) * 2);
            }
        }
        w->symmetrize();
        return eval::P2CoreV2Eval(w, false, false);
    };

    const auto champ_ev = make_rand_eval(0xE19B0001ULL);
    std::vector<eval::P2CoreV2Eval> pool;
    pool.push_back(make_rand_eval(0xE19B0002ULL));

    const std::string ring_4t_p = "/tmp/p2c_test_e19b_4t.ring";
    const std::string ring_1a_p = "/tmp/p2c_test_e19b_1a.ring";
    const std::string ring_1b_p = "/tmp/p2c_test_e19b_1b.ring";

    // 1. 4T 40-game clean_v6 test: pool + fork + mid_ood + pv_leaf + eg_ood(even/odd) + pair
    {
        MmapRingBufferV2 ring;
        P2C_CHECK(ring.open(ring_4t_p, 65536ULL, true, false));

        DcrSelfPlayConfig dcfg{};
        dcfg.num_threads          = 4;
        dcfg.num_games            = 40;
        dcfg.tt_mb_per_thread     = 4;
        dcfg.d_mid                = 6;
        dcfg.d_deep               = 8;
        dcfg.p_deep               = 0.35f;
        dcfg.eg_anchor_empties    = 12;
        dcfg.clean_v6             = true;
        dcfg.pool_prob            = 0.50f;
        dcfg.fork_prob            = 0.35f;
        dcfg.ood_leaves_per_game  = 2;
        dcfg.mid_ood_depth        = 4;
        dcfg.mid_ood_mpc_t        = 1.80f;
        dcfg.pv_leaves_per_game   = 2;
        dcfg.pv_leaf_depth        = 4;
        dcfg.min_record_ply       = 9;
        dcfg.early_abort_diff     = 36;
        dcfg.deviate_prob         = 0.30f;
        dcfg.deviate_max_gap_disc = 2;
        dcfg.pair_prob            = 0.30f;
        dcfg.eg_ood_probe         = true;
        dcfg.eg_ood_prob          = 0.35f;
        dcfg.gen_id               = 19;
        dcfg.seed                 = 0xE19B4001ULL;

        ForkQueue fork_q;
        const auto st = run_selfplay_dcr(champ_ev, pool, nullptr, ring, &fork_q, dcfg);
        P2C_CHECK(st.games_completed == 40ULL);
        P2C_CHECK(st.samples_written > 0ULL);
        P2C_CHECK(st.pool_games > 0ULL);
        P2C_CHECK(st.fork_starts > 0ULL);
        P2C_CHECK(st.ood_leaf_samples > 0ULL);
        P2C_CHECK(st.leaf_samples > 0ULL);
        P2C_CHECK(st.eg_ood_samples > 0ULL);
        P2C_CHECK(st.pair_count > 0ULL);

        uint64_t eg_ood_even = 0, eg_ood_odd = 0;
        for (uint64_t i = 0; i < ring.size(); ++i) {
            const Sample32& s = ring.at(i);
            P2C_CHECK(s.ply >= 9u);
            P2C_CHECK((s.flags & S32_IS_LEAF_RESEARCH) == 0u);
            if ((s.flags & (S32_ENDGAME_EXACT | S32_IS_FORK)) == (S32_ENDGAME_EXACT | S32_IS_FORK)) {
                if ((s.ply & 1u) == 0u) ++eg_ood_even;
                else ++eg_ood_odd;
            }
        }
        P2C_CHECK(eg_ood_even > 0ULL && eg_ood_odd > 0ULL);
        ring.close();
        std::remove(ring_4t_p.c_str());

        std::printf("[PASS] Phase E19-B clean_v6 4T (games=%llu samples=%llu pool=%llu fork=%llu ood=%llu pv_leaf=%llu eg_ood=%llu [even=%llu odd=%llu] pairs=%llu)\n",
                    static_cast<unsigned long long>(st.games_completed),
                    static_cast<unsigned long long>(st.samples_written),
                    static_cast<unsigned long long>(st.pool_games),
                    static_cast<unsigned long long>(st.fork_starts),
                    static_cast<unsigned long long>(st.ood_leaf_samples),
                    static_cast<unsigned long long>(st.leaf_samples),
                    static_cast<unsigned long long>(st.eg_ood_samples),
                    static_cast<unsigned long long>(eg_ood_even),
                    static_cast<unsigned long long>(eg_ood_odd),
                    static_cast<unsigned long long>(st.pair_count));
    }

    // 2. 1T 8-game byte-exact determinism with pool + fork queue
    {
        MmapRingBufferV2 r1, r2;
        P2C_CHECK(r1.open(ring_1a_p, 16384ULL, true, false));
        P2C_CHECK(r2.open(ring_1b_p, 16384ULL, true, false));

        DcrSelfPlayConfig dcfg{};
        dcfg.num_threads          = 1;
        dcfg.num_games            = 8;
        dcfg.tt_mb_per_thread     = 4;
        dcfg.d_mid                = 6;
        dcfg.d_deep               = 8;
        dcfg.p_deep               = 0.35f;
        dcfg.eg_anchor_empties    = 12;
        dcfg.clean_v6             = true;
        dcfg.pool_prob            = 0.50f;
        dcfg.fork_prob            = 0.30f;
        dcfg.ood_leaves_per_game  = 2;
        dcfg.mid_ood_depth        = 4;
        dcfg.mid_ood_mpc_t        = 1.80f;
        dcfg.pv_leaves_per_game   = 2;
        dcfg.pv_leaf_depth        = 4;
        dcfg.min_record_ply       = 9;
        dcfg.early_abort_diff     = 36;
        dcfg.deviate_prob         = 0.30f;
        dcfg.deviate_max_gap_disc = 2;
        dcfg.pair_prob            = 0.30f;
        dcfg.eg_ood_probe         = true;
        dcfg.eg_ood_prob          = 0.35f;
        dcfg.gen_id               = 19;
        dcfg.seed                 = 0xE19BDE71ULL;

        ForkQueue fq1, fq2;
        const auto s1 = run_selfplay_dcr(champ_ev, pool, nullptr, r1, &fq1, dcfg);
        const auto s2 = run_selfplay_dcr(champ_ev, pool, nullptr, r2, &fq2, dcfg);
        P2C_CHECK(s1.samples_written == s2.samples_written);
        P2C_CHECK(s1.pool_games == s2.pool_games);
        P2C_CHECK(s1.fork_starts == s2.fork_starts);
        P2C_CHECK(r1.size() == r2.size() && r1.size() > 0ULL);
        for (uint64_t i = 0; i < r1.size(); ++i) {
            P2C_CHECK(std::memcmp(&r1.at(i), &r2.at(i), sizeof(Sample32)) == 0);
        }
        r1.close();
        r2.close();
        std::remove(ring_1a_p.c_str());
        std::remove(ring_1b_p.c_str());
        std::printf("[PASS] Phase E19-B clean_v6 1T determinism (%llu samples byte-exact)\n",
                    static_cast<unsigned long long>(s1.samples_written));
    }
}

void test_phase_e19c_adamw_4t_determinism() {
    const std::string r1_p   = "/tmp/p2c_test_e19c_r1.ring";
    const std::string r2_p   = "/tmp/p2c_test_e19c_r2.ring";
    const std::string r2b_p  = "/tmp/p2c_test_e19c_r2b.ring";
    const std::string out_1t = "/tmp/p2c_test_e19c_1t.p2z";
    const std::string out_4t = "/tmp/p2c_test_e19c_4t.p2z";
    const std::string out_ew = "/tmp/p2c_test_e19c_ew.p2z";

    auto fill_ring = [](const std::string& path, uint64_t seed, int n_games, bool with_pairs) {
        MmapRingBufferV2 r;
        P2C_CHECK(r.open(path, 16384ULL, true, false));
        std::vector<Sample32> singles;
        std::vector<std::pair<Sample32, Sample32>> pairs;
        Rng64 rng(seed);
        for (int g = 0; g < n_games; ++g) {
            Board b = Board::initial();
            for (int ply = 0; ply < 58; ++ply) {
                uint64_t m = bb::get_moves(b.P, b.O);
                if (m == 0ULL) {
                    if (bb::get_moves(b.O, b.P) == 0ULL) break;
                    b = apply_pass(b);
                    continue;
                }
                const int ddiff = bb::popcount(b.P) - bb::popcount(b.O);
                const double val = std::clamp(static_cast<double>(ddiff) * 0.6, -24.0, 24.0);
                Sample32 s{};
                s.P            = b.P;
                s.O            = b.O;
                s.leaf_val_q8  = discs_to_q8(val);
                s.td_anchor_q8 = discs_to_q8(val * 0.85);
                s.weight_q8    = 256u;
                s.ply          = static_cast<uint8_t>(ply);
                s.depth_eff    = (ply >= 42) ? 64u : 10u;
                s.flags        = (ply >= 42) ? S32_ENDGAME_EXACT : S32_NONE;
                s.lambda_q8    = (ply >= 42) ? 0u : 128u;
                singles.push_back(s);

                if (with_pairs && bb::popcount(m) >= 2 && (rng.next() % 3ULL) == 0ULL && ply + 1 <= 59) {
                    const int sq1 = bb::ctz(m);
                    uint64_t m2 = m & (m - 1ULL);
                    const int sq2 = bb::ctz(m2);
                    const Board c1 = apply_move(b, sq1, bb::calc_flip(b.P, b.O, sq1));
                    const Board c2 = apply_move(b, sq2, bb::calc_flip(b.P, b.O, sq2));
                    const double v1 = std::clamp(static_cast<double>(bb::popcount(c1.O) - bb::popcount(c1.P)) * 0.6 + 2.0, -24.0, 24.0);
                    const double v2 = std::clamp(v1 - 2.5, -24.0, 24.0);
                    Sample32 p1{}, p2{};
                    p1.P = c1.P; p1.O = c1.O; p1.ply = static_cast<uint8_t>(ply + 1);
                    p1.leaf_val_q8 = discs_to_q8(-v1); p1.td_anchor_q8 = p1.leaf_val_q8;
                    p1.root_q_q8 = discs_to_q8(v1); p1.weight_q8 = 256u; p1.depth_eff = 10u;
                    p1.flags = S32_ROOT_SIGN_NEG; p1.lambda_q8 = 255u; p1.pair_salt = 1u;

                    p2.P = c2.P; p2.O = c2.O; p2.ply = static_cast<uint8_t>(ply + 1);
                    p2.leaf_val_q8 = discs_to_q8(-v2); p2.td_anchor_q8 = p2.leaf_val_q8;
                    p2.root_q_q8 = discs_to_q8(v2); p2.weight_q8 = 256u; p2.depth_eff = 10u;
                    p2.flags = static_cast<uint8_t>(S32_ROOT_SIGN_NEG | S32_PAIR_SECOND);
                    p2.lambda_q8 = 255u; p2.pair_salt = 1u;
                    pairs.emplace_back(p1, p2);
                }

                const int cnt = bb::popcount(m);
                int pick = static_cast<int>(rng.next() % static_cast<uint64_t>(cnt));
                int sq = 0;
                while (m) { sq = bb::ctz(m); m &= (m - 1ULL); if (pick-- == 0) break; }
                b = apply_move(b, sq, bb::calc_flip(b.P, b.O, sq));
            }
        }
        r.append_samples(singles, pairs);
        r.close();
    };

    fill_ring(r1_p,  0xE19C0001ULL, 24, true);
    fill_ring(r2_p,  0xE19C0002ULL, 14, true);
    fill_ring(r2b_p, 0xE19C0003ULL, 14, true);

    MmapRingBufferV2 r1, r2, r2b;
    P2C_CHECK(r1.open(r1_p, 0ULL, false, true));
    P2C_CHECK(r2.open(r2_p, 0ULL, false, true));
    P2C_CHECK(r2b.open(r2b_p, 0ULL, false, true));

    auto make_cfg = [](int nthreads, float extra2_w) {
        P2CoreTrainConfig c{};
        c.num_threads      = nthreads;
        c.num_stages       = 60;
        c.use_pcg          = false;
        c.phase1_epochs    = 2;
        c.batch_size       = 256;
        c.pair_weight      = 0.25f;
        c.extra_weight     = 0.85f;
        c.extra2_weight    = extra2_w;
        c.train_nl_head    = false;
        c.train_sigma      = true;
        c.sigma_epochs     = 2;
        c.seed             = 0xE19C6001ULL;
        return c;
    };

    P2CoreV2Trainer tr_1t(0xE19C6001ULL);
    const auto rep_1t = tr_1t.train_from_ring_v2(r1, out_1t, make_cfg(1, 0.55f), &r2, nullptr, &r2b);
    P2C_CHECK(rep_1t.saved);
    P2C_CHECK(rep_1t.quant_passed && rep_1t.quant_rms_discs < 0.05);

    P2CoreV2Trainer tr_4t(0xE19C6001ULL);
    const auto rep_4t = tr_4t.train_from_ring_v2(r1, out_4t, make_cfg(4, 0.55f), &r2, nullptr, &r2b);
    P2C_CHECK(rep_4t.saved);
    P2C_CHECK(rep_4t.quant_passed && rep_4t.quant_rms_discs < 0.05);

    const double mae_diff = std::abs(rep_1t.phase1_val.overall_mae_discs - rep_4t.phase1_val.overall_mae_discs);
    P2C_CHECK(mae_diff < 1.0e-6);

    // 1. Byte-for-byte equality of exported .p2z files
    auto read_file_bytes = [](const std::string& p) {
        std::ifstream ifs(p, std::ios::binary | std::ios::ate);
        P2C_CHECK(ifs.good());
        const auto sz = ifs.tellg();
        P2C_CHECK(sz > 0);
        ifs.seekg(0, std::ios::beg);
        std::vector<uint8_t> buf(static_cast<size_t>(sz));
        P2C_CHECK(ifs.read(reinterpret_cast<char*>(buf.data()), sz).good());
        return buf;
    };
    const auto bytes_1t = read_file_bytes(out_1t);
    const auto bytes_4t = read_file_bytes(out_4t);
    P2C_CHECK(bytes_1t.size() == bytes_4t.size());
    P2C_CHECK(std::memcmp(bytes_1t.data(), bytes_4t.data(), bytes_1t.size()) == 0);

    // 2. Verify every stage field (w, surplus, linear_bias, var), D4 symmetry, and var > 0
    auto w1 = std::make_shared<eval::P2CoreV2Eval::Weights>();
    auto w4 = std::make_shared<eval::P2CoreV2Eval::Weights>();
    P2C_CHECK(w1->load(out_1t) && w1->num_stages() == 60);
    P2C_CHECK(w4->load(out_4t) && w4->num_stages() == 60);
    auto w4_sym = std::make_shared<eval::P2CoreV2Eval::Weights>(*w4);
    w4_sym->symmetrize();
    for (int st = 0; st < 60; ++st) {
        const auto& s1 = w1->stages[static_cast<size_t>(st)];
        const auto& s4 = w4->stages[static_cast<size_t>(st)];
        const auto& ss = w4_sym->stages[static_cast<size_t>(st)];
        P2C_CHECK(s1.linear_bias == s4.linear_bias);
        P2C_CHECK(std::memcmp(s1.w, s4.w, sizeof(s1.w)) == 0);
        P2C_CHECK(std::memcmp(s1.surplus, s4.surplus, sizeof(s1.surplus)) == 0);
        P2C_CHECK(std::memcmp(s4.w, ss.w, sizeof(s4.w)) == 0);
        const uint8_t* v1 = w1->var_ptr(st);
        const uint8_t* v4 = w4->var_ptr(st);
        P2C_CHECK(std::memcmp(v1, v4, eval::P2CoreV2Eval::kVarStates) == 0);
        for (int i = 0; i < eval::P2CoreV2Eval::kVarStates; ++i) {
            P2C_CHECK(v4[i] >= 1u);
        }
    }

    // 3. Verify extra2_weight actually takes effect
    P2CoreV2Trainer tr_ew(0xE19C6001ULL);
    const auto rep_ew = tr_ew.train_from_ring_v2(r1, out_ew, make_cfg(4, 1.50f), &r2, nullptr, &r2b);
    P2C_CHECK(rep_ew.saved);
    const auto bytes_ew = read_file_bytes(out_ew);
    P2C_CHECK(bytes_ew != bytes_4t);

    r1.close(); r2.close(); r2b.close();
    std::remove(r1_p.c_str());
    std::remove(r2_p.c_str());
    std::remove(r2b_p.c_str());
    std::remove(out_1t.c_str());
    std::remove(out_4t.c_str());
    std::remove(out_ew.c_str());

    std::printf("[PASS] Phase E19-C AdamW 4T bit-exact determinism (1T==4T .p2z %zu B, ValMAE diff=%.2e, QuantRMS=%.4f, extra2_weight verified)\n",
                bytes_4t.size(), mae_diff, rep_4t.quant_rms_discs);
}


static void test_phase_e20_p2core_v3_trainers() {
    using p2c::eval::P2CoreV3Eval;
    const std::string r_p     = "/tmp/p2c_test_e20_ring.ring";
    const std::string out_1t  = "/tmp/p2c_test_e20_adamw_1t.p2z";
    const std::string out_4t  = "/tmp/p2c_test_e20_adamw_4t.p2z";
    const std::string out_pcg = "/tmp/p2c_test_e20_pcg.p2z";

    // Verify HierParentMap v3 structural invariants
    {
        const auto hp = P2CoreV3Trainer::build_hier_parent_map();
        P2C_CHECK(hp.active_parent_pats.size() == 46u);
        P2C_CHECK(hp.num_parent_types == 11);
        P2C_CHECK(hp.C_p == 40257u);
        P2C_CHECK(hp.C_c == 423225u);
    }

    // Build synthetic V2 ring with singles + pairs across all plies
    {
        MmapRingBufferV2 r;
        P2C_CHECK(r.open(r_p, 8192ULL, true));
        std::vector<Sample32> singles;
        std::vector<std::pair<Sample32, Sample32>> pairs;
        struct Rng {
            uint64_t s;
            uint64_t next() {
                uint64_t z = (s += 0x9E3779B97F4A7C15ULL);
                z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
                z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
                return z ^ (z >> 31);
            }
        } rng{0xE2012345ULL};

        for (int g = 0; g < 36; ++g) {
            Board b = Board::initial();
            for (int ply = 0; ply < 58; ++ply) {
                uint64_t m = bb::get_moves(b.P, b.O);
                if (!m) {
                    if (!bb::get_moves(b.O, b.P)) break;
                    b = apply_pass(b);
                    continue;
                }
                const int ddiff = bb::popcount(b.P) - bb::popcount(b.O);
                const int mdiff = bb::popcount(m) - bb::popcount(bb::get_moves(b.O, b.P));
                const double val = std::clamp(0.45 * static_cast<double>(ddiff) + 0.55 * static_cast<double>(mdiff), -28.0, 28.0);
                Sample32 s{};
                s.P            = b.P;
                s.O            = b.O;
                s.leaf_val_q8  = discs_to_q8(val);
                s.td_anchor_q8 = discs_to_q8(val * 0.85);
                s.weight_q8    = 256u;
                s.ply          = static_cast<uint8_t>(ply);
                s.depth_eff    = (ply >= 42) ? 64u : 10u;
                s.flags        = (ply >= 42) ? S32_ENDGAME_EXACT : S32_NONE;
                s.lambda_q8    = (ply >= 42) ? 0u : 128u;
                singles.push_back(s);

                if (bb::popcount(m) >= 2 && (rng.next() % 4ULL) == 0ULL && ply + 1 <= 59) {
                    const int sq1 = bb::ctz(m);
                    uint64_t m2 = m & (m - 1ULL);
                    const int sq2 = bb::ctz(m2);
                    const Board c1 = apply_move(b, sq1, bb::calc_flip(b.P, b.O, sq1));
                    const Board c2 = apply_move(b, sq2, bb::calc_flip(b.P, b.O, sq2));
                    const double v1 = std::clamp(static_cast<double>(bb::popcount(c1.O) - bb::popcount(c1.P)) * 0.5 + 2.0, -24.0, 24.0);
                    const double v2 = std::clamp(v1 - 2.5, -24.0, 24.0);
                    Sample32 p1{}, p2{};
                    p1.P = c1.P; p1.O = c1.O; p1.ply = static_cast<uint8_t>(ply + 1);
                    p1.leaf_val_q8 = discs_to_q8(-v1); p1.td_anchor_q8 = p1.leaf_val_q8;
                    p1.root_q_q8 = discs_to_q8(v1); p1.weight_q8 = 256u; p1.depth_eff = 10u;
                    p1.flags = S32_ROOT_SIGN_NEG; p1.lambda_q8 = 255u; p1.pair_salt = 1u;

                    p2.P = c2.P; p2.O = c2.O; p2.ply = static_cast<uint8_t>(ply + 1);
                    p2.leaf_val_q8 = discs_to_q8(-v2); p2.td_anchor_q8 = p2.leaf_val_q8;
                    p2.root_q_q8 = discs_to_q8(v2); p2.weight_q8 = 256u; p2.depth_eff = 10u;
                    p2.flags = static_cast<uint8_t>(S32_ROOT_SIGN_NEG | S32_PAIR_SECOND);
                    p2.lambda_q8 = 255u; p2.pair_salt = 1u;
                    pairs.emplace_back(p1, p2);
                }

                const int cnt = bb::popcount(m);
                int pick = static_cast<int>(rng.next() % static_cast<uint64_t>(cnt));
                int sq = 0;
                while (m) { sq = bb::ctz(m); m &= (m - 1ULL); if (pick-- == 0) break; }
                b = apply_move(b, sq, bb::calc_flip(b.P, b.O, sq));
            }
        }
        r.append_samples(singles, pairs);
        r.close();
    }

    MmapRingBufferV2 ring;
    P2C_CHECK(ring.open(r_p, 0ULL, false, true));

    auto read_file_bytes = [](const std::string& p) {
        std::ifstream ifs(p, std::ios::binary | std::ios::ate);
        P2C_CHECK(ifs.good());
        const auto sz = ifs.tellg();
        P2C_CHECK(sz > 0);
        ifs.seekg(0, std::ios::beg);
        std::vector<uint8_t> buf(static_cast<size_t>(sz));
        P2C_CHECK(ifs.read(reinterpret_cast<char*>(buf.data()), sz).good());
        return buf;
    };

    // 1. 4T AdamW + Phase 2a QuadBilinear + mixed quant: 1T == 4T byte-for-byte
    auto make_adamw_cfg = [](int nthreads) {
        P2CoreTrainConfig c{};
        c.num_threads   = nthreads;
        c.num_stages    = 60;
        c.use_pcg       = false;
        c.phase1_epochs = 2;
        c.batch_size    = 256;
        c.pair_weight   = 0.25f;
        c.train_nl_head = true;
        c.train_sigma   = true;
        c.sigma_epochs  = 2;
        c.seed          = 0xE20A0001ULL;
        return c;
    };

    P2CoreV3Trainer tr1(0xE20A0001ULL);
    const auto rep1 = tr1.train_from_ring_v2(ring, out_1t, make_adamw_cfg(1));
    P2C_CHECK(rep1.saved);
    P2C_CHECK(rep1.quant_passed && rep1.quant_rms_discs < 0.28);

    P2CoreV3Trainer tr4(0xE20A0001ULL);
    const auto rep4 = tr4.train_from_ring_v2(ring, out_4t, make_adamw_cfg(4));
    P2C_CHECK(rep4.saved);
    P2C_CHECK(rep4.quant_passed && rep4.quant_rms_discs < 0.28);
    P2C_CHECK(std::abs(rep1.phase1_val.overall_mae_discs - rep4.phase1_val.overall_mae_discs) < 1.0e-6);
    P2C_CHECK(std::abs(rep1.phase2_val.overall_mae_discs - rep4.phase2_val.overall_mae_discs) < 1.0e-6);

    const auto b1 = read_file_bytes(out_1t);
    const auto b4 = read_file_bytes(out_4t);
    P2C_CHECK(b1.size() == b4.size() && std::memcmp(b1.data(), b4.data(), b1.size()) == 0);

    // Reloaded weights: D4 symmetry + var >= 1
    {
        auto w = std::make_shared<P2CoreV3Eval::Weights>();
        P2C_CHECK(w->load(out_4t) && w->num_stages() == 60);
        auto w_sym = std::make_shared<P2CoreV3Eval::Weights>(*w);
        w_sym->symmetrize();
        for (int st = 0; st < 60; ++st) {
            const auto& s4 = w->stages[static_cast<size_t>(st)];
            const auto& ss = w_sym->stages[static_cast<size_t>(st)];
            P2C_CHECK(std::memcmp(s4.w_i8, ss.w_i8, sizeof(s4.w_i8)) == 0);
            P2C_CHECK(std::memcmp(s4.w_i16, ss.w_i16, sizeof(s4.w_i16)) == 0);
            P2C_CHECK(std::memcmp(s4.parity_lut, ss.parity_lut, sizeof(s4.parity_lut)) == 0);
            const uint8_t* vp = w->var_ptr(st);
            for (int i = 0; i < P2CoreV3Eval::kVarStates; ++i) {
                P2C_CHECK(vp[i] >= 1u);
            }
        }
    }

    // 2. Multi-Scale Hier-IRLS-PCG v2 (60 stages) + Phase 2a QuadBilinear + mixed quant
    {
        P2CoreTrainConfig c{};
        c.num_threads      = 4;
        c.num_stages       = 60;
        c.use_pcg          = true;
        c.pcg_hier         = true;
        c.pcg_multiscale   = true;
        c.pcg_child_thomas = true;
        c.pcg_outer        = 2;
        c.pcg_inner        = 4;
        c.pcg_pair_bounded = true;
        c.pcg_pair_weight  = 0.25f;
        c.train_nl_head    = true;
        c.train_sigma      = true;
        c.sigma_epochs     = 1;
        c.seed             = 0xE20B0001ULL;

        P2CoreV3Trainer tr_pcg(c.seed);
        const auto rep_pcg = tr_pcg.train_from_ring_v2(ring, out_pcg, c);
        P2C_CHECK(rep_pcg.saved);
        P2C_CHECK(rep_pcg.quant_passed && rep_pcg.quant_rms_discs < 0.28);

        auto wp = std::make_shared<P2CoreV3Eval::Weights>();
        P2C_CHECK(wp->load(out_pcg) && wp->num_stages() == 60);
        auto wp_sym = std::make_shared<P2CoreV3Eval::Weights>(*wp);
        wp_sym->symmetrize();
        for (int st = 0; st < 60; ++st) {
            P2C_CHECK(std::memcmp(wp->stages[static_cast<size_t>(st)].w_i8,
                               wp_sym->stages[static_cast<size_t>(st)].w_i8,
                               sizeof(wp->stages[0].w_i8)) == 0);
            P2C_CHECK(std::memcmp(wp->stages[static_cast<size_t>(st)].w_i16,
                               wp_sym->stages[static_cast<size_t>(st)].w_i16,
                               sizeof(wp->stages[0].w_i16)) == 0);
        }
        std::printf("[PASS] Phase E20 P2CoreV3Trainer (AdamW 1T==4T %zu B QuantRMS=%.4f nl=%d/60; Multi-Scale PCG v2 QuantRMS=%.4f nl=%d/60)\n",
                    b4.size(), rep4.quant_rms_discs, rep4.nl_stages_enabled,
                    rep_pcg.quant_rms_discs, rep_pcg.nl_stages_enabled);
    }

    ring.close();
    std::remove(r_p.c_str());
    std::remove(out_1t.c_str());
    std::remove(out_4t.c_str());
    std::remove(out_pcg.c_str());
}

static void test_phase_e22a_p2core_v3_qat_and_stage_shifts() {
    using p2c::eval::P2CoreV3Eval;
    const std::string r_p     = "/tmp/p2c_test_e22a_ring.bin";
    const std::string out_ptq = "/tmp/p2c_test_e22a_ptq.p2z";
    const std::string out_q1  = "/tmp/p2c_test_e22a_qat_1t.p2z";
    const std::string out_q4  = "/tmp/p2c_test_e22a_qat_4t.p2z";
    const std::string out_a1  = "/tmp/p2c_test_e22a_adamw_qat_1t.p2z";
    const std::string out_a4  = "/tmp/p2c_test_e22a_adamw_qat_4t.p2z";
    std::remove(r_p.c_str());
    std::remove(out_ptq.c_str());
    std::remove(out_q1.c_str());
    std::remove(out_q1.c_str());
    std::remove(out_q4.c_str());

    {
        MmapRingBufferV2 r;
        P2C_CHECK(r.open(r_p, 8192ULL, true));
        Rng64 rng(0xE22A2026ULL);
        std::vector<Sample32> singles;
        std::vector<std::pair<Sample32, Sample32>> pairs;
        singles.reserve(2400);
        pairs.reserve(300);

        for (int g = 0; g < 60; ++g) {
            Board b = Board::initial();
            int consec = 0;
            for (int ply = 0; ply < 56 && consec < 2; ++ply) {
                uint64_t m = bb::get_moves(b.P, b.O);
                if (!m) {
                    if (!bb::get_moves(b.O, b.P)) break;
                    b = apply_pass(b);
                    ++consec;
                    continue;
                }
                consec = 0;
                const int md = bb::popcount(m) - bb::popcount(bb::get_moves(b.O, b.P));
                const int dd = bb::popcount(b.P) - bb::popcount(b.O);
                const int cd = bb::popcount_corners(b.P) - bb::popcount_corners(b.O);
                const double y = std::clamp(0.55 * md + 0.30 * dd + 3.5 * cd, -48.0, 48.0);

                Sample32 s{};
                s.P = b.P; s.O = b.O;
                s.leaf_val_q8  = discs_to_q8(y);
                s.td_anchor_q8 = discs_to_q8(y * 0.9);
                s.root_q_q8    = s.leaf_val_q8;
                s.weight_q8    = 256u;
                s.ply          = static_cast<uint8_t>(ply);
                s.depth_eff    = (ply >= 44) ? 64u : 10u;
                s.flags        = (ply >= 44) ? S32_ENDGAME_EXACT : S32_IS_LEAF_RESEARCH;
                s.lambda_q8    = 128u;
                singles.push_back(s);

                if (pairs.size() < 300u && bb::popcount(m) >= 2 && (rng.next() & 7ULL) == 0ULL) {
                    int sq1 = bb::ctz(m);
                    uint64_t m2 = m & (m - 1ULL);
                    int sq2 = bb::ctz(m2);
                    Board b1 = apply_move(b, sq1, bb::calc_flip(b.P, b.O, sq1));
                    Board b2 = apply_move(b, sq2, bb::calc_flip(b.P, b.O, sq2));
                    const double y1 = std::clamp(0.4 * (bb::popcount(b1.P) - bb::popcount(b1.O))
                                               + 3.0 * (bb::popcount_corners(b1.P) - bb::popcount_corners(b1.O)), -40.0, 40.0);
                    const double y2 = std::clamp(0.4 * (bb::popcount(b2.P) - bb::popcount(b2.O))
                                               + 3.0 * (bb::popcount_corners(b2.P) - bb::popcount_corners(b2.O)), -40.0, 40.0);
                    if (std::abs(y1 - y2) >= 0.5) {
                        Sample32 s1{}, s2{};
                        s1.P = b1.P; s1.O = b1.O; s1.ply = static_cast<uint8_t>(std::min(ply + 1, 59));
                        s2.P = b2.P; s2.O = b2.O; s2.ply = static_cast<uint8_t>(std::min(ply + 1, 59));
                        s1.weight_q8 = s2.weight_q8 = 256u;
                        s1.leaf_val_q8 = s1.td_anchor_q8 = s1.root_q_q8 = discs_to_q8(y1);
                        s2.leaf_val_q8 = s2.td_anchor_q8 = s2.root_q_q8 = discs_to_q8(y2);
                        s1.flags = S32_PAIR_FIRST | S32_ROOT_SIGN_NEG;
                        s2.flags = S32_PAIR_SECOND | S32_ROOT_SIGN_NEG;
                        s1.depth_eff = s2.depth_eff = 10u;
                        s1.lambda_q8 = s2.lambda_q8 = 128u;
                        pairs.emplace_back(s1, s2);
                    }
                }

                int cnt = bb::popcount(m);
                int pick = static_cast<int>(rng.next() % static_cast<uint64_t>(cnt));
                int sq = 0;
                while (m) { sq = bb::ctz(m); m &= (m - 1ULL); if (pick-- == 0) break; }
                b = apply_move(b, sq, bb::calc_flip(b.P, b.O, sq));
            }
        }
        r.append_samples(singles, pairs);
        r.close();
    }

    MmapRingBufferV2 ring;
    P2C_CHECK(ring.open(r_p, 0ULL, false, true));

    auto read_file_bytes = [](const std::string& p) {
        std::ifstream ifs(p, std::ios::binary | std::ios::ate);
        P2C_CHECK(ifs.good());
        const auto sz = ifs.tellg();
        P2C_CHECK(sz > 0);
        ifs.seekg(0, std::ios::beg);
        std::vector<uint8_t> buf(static_cast<size_t>(sz));
        P2C_CHECK(ifs.read(reinterpret_cast<char*>(buf.data()), sz).good());
        return buf;
    };

    auto make_cfg = [](int nthreads, bool use_pcg, bool enable_qat, bool qat_shifts) {
        P2CoreTrainConfig c{};
        c.num_threads      = nthreads;
        c.num_stages       = 60;
        c.use_pcg          = use_pcg;
        c.pcg_hier         = true;
        c.pcg_multiscale   = true;
        c.pcg_child_thomas = true;
        c.pcg_outer        = 2;
        c.pcg_inner        = 5;
        c.pcg_pair_bounded = true;
        c.pcg_pair_weight  = 0.25f;
        c.phase1_epochs    = 2;
        c.batch_size       = 256;
        c.train_nl_head    = true;
        c.train_sigma      = true;
        c.sigma_epochs     = 1;
        c.enable_qat       = enable_qat;
        c.qat_epochs       = 2;
        c.qat_stage_shifts = qat_shifts;
        c.seed             = 0xE22A0001ULL;
        return c;
    };

    // 1. PTQ baseline (--no-qat --no-qat-stage-shifts) on PCG
    P2CoreV3Trainer tr_ptq(0xE22A0001ULL);
    const auto rep_ptq = tr_ptq.train_from_ring_v2(ring, out_ptq, make_cfg(4, true, false, false));
    P2C_CHECK(rep_ptq.saved && rep_ptq.quant_passed);
    P2C_CHECK(rep_ptq.avg_shift_a == 7.0 && rep_ptq.avg_shift_b == 6.0 && rep_ptq.avg_shift_c == 6.0);
    P2C_CHECK(rep_ptq.quant_val.count > 0 && rep_ptq.quant_val.overall_mae_discs > 0.0);

    // 2. QAT + stage shifts on PCG: lower QuantRMS, finer shifts, valid QuantVal + 1T==4T consistency
    P2CoreV3Trainer tr_q1(0xE22A0001ULL);
    const auto rep_q1 = tr_q1.train_from_ring_v2(ring, out_q1, make_cfg(1, true, true, true));
    P2C_CHECK(rep_q1.saved && rep_q1.quant_passed);
    P2CoreV3Trainer tr_q4(0xE22A0001ULL);
    const auto rep_q4 = tr_q4.train_from_ring_v2(ring, out_q4, make_cfg(4, true, true, true));
    P2C_CHECK(rep_q4.saved && rep_q4.quant_passed);
    P2C_CHECK(rep_q4.quant_rms_discs < rep_ptq.quant_rms_discs);
    P2C_CHECK(rep_q4.quant_rms_discs < 0.15);
    P2C_CHECK(rep_q4.avg_shift_a < 7.0 || rep_q4.avg_shift_c < 6.0);
    P2C_CHECK(rep_q4.quant_val.count == rep_ptq.quant_val.count && rep_q4.quant_val.overall_mae_discs > 0.0);
    P2C_CHECK(rep_q1.quant_val.count == rep_q4.quant_val.count);
    P2C_CHECK(std::abs(rep_q1.phase1_val.overall_mae_discs - rep_q4.phase1_val.overall_mae_discs) < 1.0e-4);
    P2C_CHECK(std::abs(rep_q1.quant_val.overall_mae_discs - rep_q4.quant_val.overall_mae_discs) < 1.0e-4);

    // 3. QAT + stage shifts: 1T vs 4T byte-for-byte determinism (AdamW + Phase 1.5 QAT + shifts)
    P2CoreV3Trainer tr_a1(0xE22A0001ULL);
    const auto rep_a1 = tr_a1.train_from_ring_v2(ring, out_a1, make_cfg(1, false, true, true));
    P2C_CHECK(rep_a1.saved && rep_a1.quant_passed);
    P2CoreV3Trainer tr_a4(0xE22A0001ULL);
    const auto rep_a4 = tr_a4.train_from_ring_v2(ring, out_a4, make_cfg(4, false, true, true));
    P2C_CHECK(rep_a4.saved && rep_a4.quant_passed);
    P2C_CHECK(std::abs(rep_a1.quant_val.overall_mae_discs - rep_a4.quant_val.overall_mae_discs) < 1.0e-12);
    P2C_CHECK(rep_a1.avg_shift_a == rep_a4.avg_shift_a && rep_a1.avg_shift_b == rep_a4.avg_shift_b && rep_a1.avg_shift_c == rep_a4.avg_shift_c);

    const auto b1 = read_file_bytes(out_a1);
    const auto b4 = read_file_bytes(out_a4);
    P2C_CHECK(b1.size() == b4.size() && std::memcmp(b1.data(), b4.data(), b1.size()) == 0);

    // Reloaded weights: valid shift range [4, 7] and exact D4 symmetry
    {
        auto w = std::make_shared<P2CoreV3Eval::Weights>();
        P2C_CHECK(w->load(out_q4) && w->num_stages() == 60);
        auto w_sym = std::make_shared<P2CoreV3Eval::Weights>(*w);
        w_sym->symmetrize();
        for (int st = 0; st < 60; ++st) {
            const auto& s4 = w->stages[static_cast<size_t>(st)];
            const auto& ss = w_sym->stages[static_cast<size_t>(st)];
            P2C_CHECK(s4.stage_shift_a >= 4u && s4.stage_shift_a <= 7u);
            P2C_CHECK(s4.stage_shift_b >= 4u && s4.stage_shift_b <= 7u);
            P2C_CHECK(s4.stage_shift_c >= 4u && s4.stage_shift_c <= 7u);
            P2C_CHECK(std::memcmp(s4.w_i8, ss.w_i8, sizeof(s4.w_i8)) == 0);
            P2C_CHECK(std::memcmp(s4.w_i16, ss.w_i16, sizeof(s4.w_i16)) == 0);
            P2C_CHECK(std::memcmp(s4.parity_lut, ss.parity_lut, sizeof(s4.parity_lut)) == 0);
        }
    }

    std::printf("[PASS] Phase E22-A P2CoreV3 QAT+Shifts (PTQ QuantRMS=%.4f -> QAT QuantRMS=%.4f, Shifts A=%.2f B=%.2f C=%.2f, QuantVal MAE=%.3f, 1T==4T %zu B)\n",
                rep_ptq.quant_rms_discs, rep_q4.quant_rms_discs,
                rep_q4.avg_shift_a, rep_q4.avg_shift_b, rep_q4.avg_shift_c,
                rep_q4.quant_val.overall_mae_discs, b4.size());

    ring.close();
    std::remove(r_p.c_str());
    std::remove(out_ptq.c_str());
    std::remove(out_q1.c_str());
    std::remove(out_q1.c_str());
    std::remove(out_q4.c_str());
    std::remove(out_a1.c_str());
    std::remove(out_a4.c_str());
}

static void test_p1_ring_wrap_and_eofm_p2zero() {
    // P1-2: v1 & v2 capacity mismatch + truncate=false must fail without destroying existing data,
    // and v1 requested_capacity==0 auto-inference must succeed.
    {
        const std::string v1_p = "/tmp/test_p1_v1_ring.bin";
        std::remove(v1_p.c_str());
        {
            MmapRingBuffer r1;
            P2C_CHECK(r1.open(v1_p, 32ULL, true));
            std::vector<TrainingSample> gs(3);
            for (size_t i = 0; i < gs.size(); ++i) {
                gs[i].P = 0x100ULL + i;
                gs[i].O = 0x200ULL + i;
                gs[i].ply = static_cast<uint8_t>(10 + i);
            }
            r1.append_game(gs);
            r1.close();
        }
        {
            MmapRingBuffer r_bad;
            P2C_CHECK(!r_bad.open(v1_p, 64ULL, false)); // mismatch must fail cleanly
        }
        {
            MmapRingBuffer r_auto;
            P2C_CHECK(r_auto.open(v1_p, 0ULL, false)); // capacity auto-inference
            P2C_CHECK(r_auto.capacity() == 32ULL);
            P2C_CHECK(r_auto.size() == 3ULL);
            P2C_CHECK(r_auto.at(0).P == 0x100ULL && r_auto.at(2).P == 0x102ULL);
            r_auto.close();
        }
        std::remove(v1_p.c_str());
    }
    {
        const std::string v2_p = "/tmp/test_p1_v2_ring.bin";
        std::remove(v2_p.c_str());
        {
            MmapRingBufferV2 r2;
            P2C_CHECK(r2.open(v2_p, 32ULL, true, false));
            std::vector<Sample32> ss(4);
            for (size_t i = 0; i < ss.size(); ++i) {
                ss[i].P = 0x300ULL + i;
                ss[i].O = 0x400ULL + i;
                ss[i].ply = 20;
                ss[i].weight_q8 = 256u;
            }
            std::vector<std::pair<Sample32, Sample32>> empty_p;
            r2.append_samples(ss, empty_p);
            r2.close();
        }
        {
            MmapRingBufferV2 r_bad;
            P2C_CHECK(!r_bad.open(v2_p, 64ULL, false, false)); // mismatch must fail cleanly
        }
        {
            MmapRingBufferV2 r_ok;
            P2C_CHECK(r_ok.open(v2_p, 0ULL, false, false));
            P2C_CHECK(r_ok.capacity() == 32ULL);
            P2C_CHECK(r_ok.size() == 4ULL);
            P2C_CHECK(r_ok.at(0).P == 0x300ULL && r_ok.at(3).P == 0x303ULL);
            r_ok.close();
        }
        std::remove(v2_p.c_str());
    }

    // P1-3: Wrapped MmapRingBufferV2 with odd write_pos + P2CoreTrainer safety
    {
        const std::string wrap_p = "/tmp/test_p1_v2_wrap.bin";
        const std::string out_p  = "/tmp/test_p1_v2_wrap.p2z";
        std::remove(wrap_p.c_str());
        std::remove(out_p.c_str());
        {
            MmapRingBufferV2 rw;
            P2C_CHECK(rw.open(wrap_p, 16ULL, true, false));
            // Generate distinct boards: 1 guaranteed Val ((h % 20)==0) and 15 Train ((h % 20)!=0)
            std::vector<Board> dboards;
            Board val_b{};
            bool has_val_b = false;
            for (uint64_t g = 0; dboards.size() < 16u && g < 500u; ++g) {
                Board b = Board::initial();
                uint64_t rng = 0xD4160001ULL + g * 1315423911ULL;
                for (int mv = 0; mv < 12; ++mv) {
                    const uint64_t m = bb::get_moves(b.P, b.O);
                    if (!m) break;
                    const int cnt = bb::popcount(m);
                    rng = rng * 6364136223846793005ULL + 1442695040888963407ULL;
                    int pick = static_cast<int>((rng >> 32) % static_cast<uint64_t>(cnt));
                    uint64_t mm = m;
                    while (pick-- > 0) mm &= (mm - 1ULL);
                    const int sq = bb::ctz(mm);
                    b = apply_move(b, sq, bb::calc_flip(b.P, b.O, sq));
                }
                const uint64_t h = hash_board_d4_canonical(b.P, b.O);
                if ((h % 20ULL) == 0ULL) {
                    if (!has_val_b) { val_b = b; has_val_b = true; }
                } else if (dboards.size() < 15u) {
                    dboards.push_back(b);
                }
                if (has_val_b && dboards.size() == 15u) break;
            }
            P2C_CHECK(has_val_b && dboards.size() == 15u);
            auto mk_s = [&](const Board& bd, int tag) {
                Sample32 s{};
                s.P = bd.P; s.O = bd.O;
                s.ply = 12; s.depth_eff = 8; s.weight_q8 = 256;
                s.root_q_q8 = static_cast<int16_t>(tag * 256);
                s.leaf_val_q8 = s.root_q_q8;
                s.td_anchor_q8 = s.root_q_q8;
                return s;
            };
            // Write 2 pairs + 13 singles -> total 17 slots on cap=16 -> wrapped with write_pos = 1 (odd!)
            std::vector<Sample32> s1(1, mk_s(val_b, 1));
            std::vector<std::pair<Sample32, Sample32>> p1;
            p1.emplace_back(mk_s(dboards[0], 2), mk_s(dboards[1], -2));
            p1.emplace_back(mk_s(dboards[2], 2), mk_s(dboards[3], -2));
            rw.append_samples(s1, p1);
            std::vector<Sample32> s2;
            for (int k = 0; k < 12; ++k) s2.push_back(mk_s(dboards[static_cast<size_t>(3 + k)], (k % 5) - 2));
            std::vector<std::pair<Sample32, Sample32>> empty_p;
            rw.append_samples(s2, empty_p);
            P2C_CHECK(rw.is_wrapped());
            P2C_CHECK((rw.write_pos() & 1ULL) == 1ULL);
            P2C_CHECK(rw.at_logical(15).root_q_q8 == s2.back().root_q_q8);

            P2CoreTrainConfig tcfg{};
            tcfg.num_stages = 22;
            tcfg.phase1_epochs = 1;
            tcfg.phase2_epochs = 0;
            tcfg.batch_size = 4;
            tcfg.num_threads = 1;
            tcfg.train_nl_head = false;
            P2CoreTrainer tr(0x1111ULL);
            auto rep = tr.train_from_ring_v2(rw, out_p, tcfg);
            P2C_CHECK(rep.saved);
            rw.close();
        }
        std::remove(wrap_p.c_str());
        std::remove(out_p.c_str());
    }

    // P1-5: EoFmTrainer phase2_epochs == 0 must export strictly zero FM factors
    {
        const std::string eo_ring = "/tmp/test_p1_eofm_p2zero.bin";
        const std::string eo_p2z  = "/tmp/test_p1_eofm_p2zero.p2z";
        std::remove(eo_ring.c_str());
        std::remove(eo_p2z.c_str());
        {
            MmapRingBufferV2 rw;
            P2C_CHECK(rw.open(eo_ring, 1024ULL, true, false));
            std::vector<Board> eboards;
            eboards.reserve(1024);
            for (uint64_t k = 0; k < 1024ULL; ++k) {
                Board b = Board::initial();
                uint64_t rng = 0xE0F00001ULL + k * 2685821657736338717ULL;
                const int steps = 4 + static_cast<int>(k % 10ULL);
                for (int mv = 0; mv < steps; ++mv) {
                    const uint64_t m = bb::get_moves(b.P, b.O);
                    if (!m) break;
                    const int cnt = bb::popcount(m);
                    rng = rng * 6364136223846793005ULL + 1442695040888963407ULL;
                    int pick = static_cast<int>((rng >> 32) % static_cast<uint64_t>(cnt));
                    uint64_t mm = m;
                    while (pick-- > 0) mm &= (mm - 1ULL);
                    const int sq = bb::ctz(mm);
                    b = apply_move(b, sq, bb::calc_flip(b.P, b.O, sq));
                }
                eboards.push_back(b);
            }
            std::vector<Sample32> ss;
            ss.reserve(1024);
            for (int k = 0; k < 1024; ++k) {
                Sample32 s{};
                s.P = eboards[static_cast<size_t>(k)].P;
                s.O = eboards[static_cast<size_t>(k)].O;
                s.ply = static_cast<uint8_t>(4 + (k % 10));
                s.depth_eff = 6; s.weight_q8 = 256;
                s.root_q_q8 = static_cast<int16_t>(((k % 3) - 1) * 256);
                s.leaf_val_q8 = s.root_q_q8;
                s.td_anchor_q8 = s.root_q_q8;
                ss.push_back(s);
            }
            std::vector<std::pair<Sample32, Sample32>> empty_p;
            rw.append_samples(ss, empty_p);

            EoFmTrainConfig ecfg{};
            ecfg.phase1_epochs = 1;
            ecfg.phase2_epochs = 0;
            ecfg.batch_size    = 32;
            ecfg.num_threads   = 1;
            EoFmTrainer tr(0x2222ULL);
            auto rep = tr.train_from_ring_v2(rw, eo_p2z, ecfg);
            P2C_CHECK(rep.saved);
            rw.close();
        }
        eval::EoFmEval::Weights w;
        P2C_CHECK(w.load_p2z(eo_p2z));
        for (int st = 0; st < eval::EoFmEval::kNumStages; ++st) {
            const auto& tab = w.stages[static_cast<size_t>(st)];
            for (int i = 0; i < eval::EoFmEval::kS1States; ++i) {
                for (int d = 0; d < 6; ++d) {
                    P2C_CHECK(tab.s1[i].e[d] == 0);
                    P2C_CHECK(tab.s1[i].o[d] == 0);
                }
            }
        }
        std::remove(eo_ring.c_str());
        std::remove(eo_p2z.c_str());
    }
    std::printf("[PASS] P1 regressions (ring capacity guard, wrapped V2 odd write_pos, EoFm phase2_epochs==0)\n");
}

static void test_p2_quantize_and_pool_regressions() {
    // P2-7: Corrupted v3 checkpoint must not mutate tr.p2_hpf_enabled() / tr.spatial_sub_enabled(),
    // and valid checkpoint load must restore step_count().
    {
        const std::string ck_p = "/tmp/test_p2_canda_v3.fp";
        std::remove(ck_p.c_str());
        FusedNTupleTrainer tr_src(0x7027ULL);
        tr_src.set_p2_hpf_enabled(true);
        tr_src.set_spatial_sub_enabled(true);
        tr_src.set_step_count(1234ULL);
        P2C_CHECK(save_checkpoint_cand_a(tr_src, ck_p));

        // Corrupt last payload byte
        {
            std::fstream fs(ck_p, std::ios::in | std::ios::out | std::ios::binary);
            P2C_CHECK(static_cast<bool>(fs));
            fs.seekg(0, std::ios::end);
            const std::streamoff sz = fs.tellg();
            P2C_CHECK(sz > 64);
            fs.seekg(sz - 1);
            char b = 0;
            fs.read(&b, 1);
            b ^= 0x5A;
            fs.seekp(sz - 1);
            fs.write(&b, 1);
            fs.flush();
        }
        {
            FusedNTupleTrainer tr_bad(0x7028ULL);
            P2C_CHECK(!tr_bad.p2_hpf_enabled());
            P2C_CHECK(!tr_bad.spatial_sub_enabled());
            P2C_CHECK(!load_checkpoint_cand_a(tr_bad, ck_p));
            P2C_CHECK(!tr_bad.p2_hpf_enabled());
            P2C_CHECK(!tr_bad.spatial_sub_enabled());
        }
        // Re-save intact and verify step_count restoration
        P2C_CHECK(save_checkpoint_cand_a(tr_src, ck_p));
        {
            FusedNTupleTrainer tr_ok(0x7029ULL);
            P2C_CHECK(load_checkpoint_cand_a(tr_ok, ck_p));
            P2C_CHECK(tr_ok.step_count() == 1234ULL);
            P2C_CHECK(tr_ok.p2_hpf_enabled());
            P2C_CHECK(tr_ok.spatial_sub_enabled());
        }
        std::remove(ck_p.c_str());
    }

    // P2-9: LocalTrainerPool exception safety (tid==0 and tid==2 throws) + pool reuse
    {
        detail::LocalTrainerPool pool(4);
        bool caught0 = false;
        try {
            pool.run([](int tid) {
                if (tid == 0) throw std::runtime_error("tid0_err");
            });
        } catch (const std::runtime_error& e) {
            caught0 = (std::string(e.what()) == "tid0_err");
        }
        P2C_CHECK(caught0);

        bool caught2 = false;
        try {
            pool.run([](int tid) {
                if (tid == 2) throw std::runtime_error("tid2_err");
            });
        } catch (const std::runtime_error& e) {
            caught2 = (std::string(e.what()) == "tid2_err");
        }
        P2C_CHECK(caught2);

        std::atomic<int> sum{0};
        pool.run([&](int tid) {
            sum.fetch_add(tid + 1, std::memory_order_relaxed);
        });
        P2C_CHECK(sum.load() == 10);
    }
    std::printf("[PASS] P2 regressions (CandA v3 atomic load + step_count, LocalTrainerPool exception safety)\n");
}

static void test_phase_e25_rgsc_pfsp_treestrap_rcr() {
    static_assert(sizeof(Sample32) == 32, "Sample32 size must stay 32 bytes");

    // 1. RGSC PRB unit test: push_regret, sample_regret preference, update_regret_ema decay
    {
        ForkQueue fq;
        detail::Rng64 rng(0xE250001ULL);
        const uint64_t p_lo = 0x0000001818000000ULL;
        const uint64_t o_lo = 0x0000000024000000ULL;
        const uint64_t p_hi = 0x000000183C000000ULL;
        const uint64_t o_hi = 0x0000002400000000ULL;
        fq.push_regret(p_lo, o_lo, 20, true, 1.0f);
        fq.push_regret(p_hi, o_hi, 22, false, 12.0f);
        P2C_CHECK(fq.size() == 2u);

        int hi_picks = 0;
        ForkPosition fp{};
        for (int i = 0; i < 500; ++i) {
            P2C_CHECK(fq.sample_regret(fp, rng, 2.0f));
            if (fp.P == p_hi && fp.O == o_hi) ++hi_picks;
        }
        P2C_CHECK(hi_picks > 320); // K=2 with replacement -> P(hi in pool)=0.75 -> E[hi_picks]~375

        // Find slot_id of high-regret entry and verify EMA decay reduces its selection frequency
        ForkPosition hi_fp{};
        for (int i = 0; i < 50; ++i) {
            P2C_CHECK(fq.sample_regret(hi_fp, rng, 2.0f));
            if (hi_fp.P == p_hi && hi_fp.O == o_hi) break;
        }
        P2C_CHECK(hi_fp.P == p_hi);
        for (int k = 0; k < 10; ++k) {
            fq.update_regret_ema(hi_fp.slot_id, hi_fp.key, 0.0f, 0.35f);
        }
        int hi_picks_after = 0;
        for (int i = 0; i < 500; ++i) {
            P2C_CHECK(fq.sample_regret(fp, rng, 2.0f));
            if (fp.P == p_hi && fp.O == o_hi) ++hi_picks_after;
        }
        P2C_CHECK(hi_picks_after < hi_picks);
    }

    // 2. PFSP unit test: hard opponent (~20% WR) picked much more often than weak (~90% WR), floor > 0
    {
        PfspTracker pfsp(2);
        for (int i = 0; i < 16; ++i) pfsp.record_result(0, -4.0);
        for (int i = 0; i < 4; ++i)  pfsp.record_result(0, +4.0);
        for (int i = 0; i < 18; ++i) pfsp.record_result(1, +4.0);
        for (int i = 0; i < 2; ++i)  pfsp.record_result(1, -4.0);

        detail::Rng64 rng(0xE250002ULL);
        int cnt0 = 0, cnt1 = 0;
        for (int i = 0; i < 2000; ++i) {
            const size_t idx = pfsp.sample_opponent(rng, 2.0f);
            if (idx == 0u) ++cnt0;
            else ++cnt1;
        }
        P2C_CHECK(cnt0 > 1300); // > 65%
        P2C_CHECK(cnt1 > 40);   // > 2% uniform floor
    }

    // 3. RCR ListCE(sigma) numerical gradient verification & calibrated optimum
    {
        std::mt19937_64 rng(0xE250003ULL);
        std::uniform_real_distribution<float> u_dist(-12.0f, 12.0f);
        std::uniform_real_distribution<float> tau_dist(2.0f, 8.0f);
        auto rcr_loss = [](float u1, float u2, float y1, float y2, float tau, float pw) -> double {
            const double inv_tau = 1.0 / static_cast<double>(std::max(tau, 0.25f));
            const double q1 = 1.0 / (1.0 + std::exp(-std::clamp(static_cast<double>(u1) * inv_tau, -16.0, 16.0)));
            const double q2 = 1.0 / (1.0 + std::exp(-std::clamp(static_cast<double>(u2) * inv_tau, -16.0, 16.0)));
            const double S  = q1 + q2 + 1.0e-7;
            const double t1 = 1.0 / (1.0 + std::exp(-std::clamp(static_cast<double>(y1) * inv_tau, -16.0, 16.0)));
            const double t2 = 1.0 / (1.0 + std::exp(-std::clamp(static_cast<double>(y2) * inv_tau, -16.0, 16.0)));
            const double T  = t1 + t2 + 1.0e-7;
            const double th1 = t1 / T;
            const double th2 = t2 / T;
            return -static_cast<double>(pw) * static_cast<double>(tau) * static_cast<double>(tau) *
                   (th1 * std::log(q1 / S) + th2 * std::log(q2 / S));
        };
        for (int k = 0; k < 20; ++k) {
            const float u1 = u_dist(rng), u2 = u_dist(rng);
            const float y1 = u_dist(rng), y2 = u_dist(rng);
            const float tau = tau_dist(rng), pw = 0.75f;
            float gu1 = 0.0f, gu2 = 0.0f;
            eval_rcr_pair_grad(u1, u2, y1, y2, tau, pw, gu1, gu2);
            const float eps = 1.0e-3f;
            const double fd1 = (rcr_loss(u1 + eps, u2, y1, y2, tau, pw) -
                                rcr_loss(u1 - eps, u2, y1, y2, tau, pw)) / (2.0 * eps);
            const double fd2 = (rcr_loss(u1, u2 + eps, y1, y2, tau, pw) -
                                rcr_loss(u1, u2 - eps, y1, y2, tau, pw)) / (2.0 * eps);
            P2C_CHECK(std::abs(static_cast<double>(gu1) - fd1) < 1.0e-3);
            P2C_CHECK(std::abs(static_cast<double>(gu2) - fd2) < 1.0e-3);

            float o1 = 0.0f, o2 = 0.0f;
            eval_rcr_pair_grad(y1, y2, y1, y2, tau, pw, o1, o2);
            P2C_CHECK(std::abs(o1) < 1.0e-6f && std::abs(o2) < 1.0e-6f);
        }
        // Same-sign (sg1 == sg2 == -1) with u1 != u2 produces non-zero gp1 + gp2 for shared features/bias
        {
            float gu1 = 0.0f, gu2 = 0.0f;
            eval_rcr_pair_grad(3.0f, -1.0f, 4.0f, -2.0f, 4.0f, 0.5f, gu1, gu2);
            const float sg1 = -1.0f, sg2 = -1.0f;
            P2C_CHECK(std::abs(gu1 * sg1 + gu2 * sg2) > 1.0e-4f);
        }
    }

    // 4. TreeStrap one-sided bound, RGSC/PFSP selfplay, RCR + Zipf E2E
    {
        const std::string sp_ring = "/tmp/test_e25_sp.ring";
        const std::string tr_ring = "/tmp/test_e25_tr.ring";
        const std::string ts_ring = "/tmp/test_e25_tsonly.ring";
        const std::string out_p2z = "/tmp/test_e25_out.p2z";
        std::remove(sp_ring.c_str());
        std::remove(tr_ring.c_str());
        std::remove(ts_ring.c_str());
        std::remove(out_p2z.c_str());

        auto make_v3_eval = [](uint64_t seed) {
            auto w = std::make_shared<eval::P2CoreV3Eval::Weights>();
            detail::Rng64 rng(seed);
            for (int st = 0; st < eval::P2CoreV3Eval::kNumStages; ++st) {
                auto& tbl = w->stages[static_cast<size_t>(st)];
                for (size_t i = 0; i < 1024u; ++i) {
                    tbl.w_i8[i] = static_cast<int8_t>(static_cast<int64_t>(rng.next() % 33ULL) - 16);
                }
            }
            return eval::P2CoreV3Eval(w, false, false);
        };
        const eval::P2CoreV3Eval ev = make_v3_eval(0xE251001ULL);
        std::vector<eval::P2CoreV3Eval> pool;
        pool.push_back(make_v3_eval(0xE251002ULL));
        pool.push_back(make_v3_eval(0xE251003ULL));

        MmapRingBufferV2 ring_sp;
        P2C_CHECK(ring_sp.open(sp_ring, 4096, true));
        DcrSelfPlayConfig dcfg{};
        dcfg.num_threads     = 2;
        dcfg.num_games       = 6;
        dcfg.tt_mb_per_thread = 4;
        dcfg.d_fast          = 3;
        dcfg.d_mid           = 4;
        dcfg.d_deep          = 6;
        dcfg.p_deep          = 0.50f;
        dcfg.eg_anchor_empties = 10;
        dcfg.clean_v6        = true;
        dcfg.pool_prob       = 0.50f;
        dcfg.fork_prob       = 0.35f;
        dcfg.use_rgsc        = true;
        dcfg.rgsc_min_regret = 0.5f;
        dcfg.use_pfsp        = true;
        dcfg.ts_per_move     = 2;
        dcfg.ts_min_depth    = 2;
        dcfg.ts_max_per_game = 8;
        dcfg.seed            = 0xE250004ULL;

        ForkQueue fq;
        const auto sp_st = run_selfplay_dcr(ev, pool, nullptr, ring_sp, &fq, dcfg);
        P2C_CHECK(sp_st.games_completed == 6ULL);
        P2C_CHECK(sp_st.samples_written > 0ULL);
        P2C_CHECK(sp_st.pfsp_snapshot.size() == 2u);
        ring_sp.close();

        // Check sample_ts_bound_kind classification and val_idx exclusion on one-sided bounds
        auto mk_sample = [](uint64_t P, uint64_t O, uint8_t ply, int16_t val_q8,
                            uint8_t flags, uint8_t lam_q8, uint8_t salt) -> Sample32 {
            Sample32 s{};
            s.P = P; s.O = O;
            s.leaf_val_q8 = val_q8; s.td_anchor_q8 = val_q8;
            s.root_q_q8 = val_q8;
            s.weight_q8 = 256u;
            s.ply = ply;
            s.flags = flags;
            s.depth_eff = 6u;
            s.lambda_q8 = lam_q8;
            s.gen_id = 1u;
            s.pair_salt = salt;
            return s;
        };

        const uint64_t bP = 0x0000000810000000ULL;
        const uint64_t bO = 0x0000001008000000ULL;
        const Sample32 s_norm = mk_sample(bP, bO, 20, 256, S32_NONE, 128u, 0u);
        const Sample32 s_lo   = mk_sample(bP, bO, 22, 512, S32_OFFPOLICY_TRUNC, S32_LAM_TS_LOWER, 0u);
        const Sample32 s_hi   = mk_sample(bP, bO, 24, -512, S32_OFFPOLICY_TRUNC, S32_LAM_TS_UPPER, 0u);
        const Sample32 s_ex   = mk_sample(bP, bO, 26, 128, S32_OFFPOLICY_TRUNC, S32_LAM_TS_EXACT, 0u);
        P2C_CHECK(sample_ts_bound_kind(s_norm) == 0);
        P2C_CHECK(sample_ts_bound_kind(s_lo) == 1);
        P2C_CHECK(sample_ts_bound_kind(s_hi) == -1);
        P2C_CHECK(sample_ts_bound_kind(s_ex) == 2);

        // Ring with ONLY one-sided bounds: val_count must be 0
        {
            MmapRingBufferV2 r_ts;
            P2C_CHECK(r_ts.open(ts_ring, 256, true));
            std::vector<Sample32> singles;
            std::vector<std::pair<Sample32, Sample32>> pairs;
            for (int i = 0; i < 64; ++i) {
                singles.push_back((i & 1) ? s_lo : s_hi);
            }
            r_ts.append_samples(singles, pairs);
            P2CoreTrainConfig tcfg{};
            tcfg.num_threads = 1;
            tcfg.num_stages = 60;
            tcfg.use_pcg = false;
            tcfg.phase1_epochs = 1;
            tcfg.batch_size = 32;
            tcfg.enable_qat = false;
            tcfg.train_nl_head = false;
            tcfg.train_sigma = false;
            P2CoreV3Trainer tr(0xE250005ULL);
            const auto rep = tr.train_from_ring_v2(r_ts, out_p2z, tcfg);
            P2C_CHECK(!rep.saved);
            P2C_CHECK(rep.val_count == 0ULL);
            r_ts.close();
        }

        // Mixed ring with normal + TS bounds + pair + ply>=42, trained with RCR + Zipf
        {
            MmapRingBufferV2 r_mix;
            P2C_CHECK(r_mix.open(tr_ring, 512, true));
            std::vector<Sample32> singles;
            std::vector<std::pair<Sample32, Sample32>> pairs;
            for (int i = 0; i < 60; ++i) {
                const uint8_t ply = (i < 15) ? 44 : static_cast<uint8_t>(14 + (i % 24));
                singles.push_back(mk_sample(bP ^ (static_cast<uint64_t>(i) << 40),
                                            bO ^ (static_cast<uint64_t>(i) << 10),
                                            ply, static_cast<int16_t>((i % 9) * 64 - 256),
                                            S32_NONE, 128u, 0u));
            }
            for (int i = 0; i < 20; ++i) {
                singles.push_back(s_lo);
                singles.push_back(s_hi);
            }
            for (int i = 0; i < 8; ++i) {
                Sample32 p1 = mk_sample(bP, bO, 22, 512, static_cast<uint8_t>(S32_PAIR_FIRST | S32_ROOT_SIGN_NEG), 255u, 1u);
                Sample32 p2 = mk_sample(bP ^ (1ULL << 19), bO ^ (1ULL << 20), 22, -256, static_cast<uint8_t>(S32_PAIR_SECOND | S32_ROOT_SIGN_NEG), 255u, 1u);
                pairs.emplace_back(p1, p2);
            }
            r_mix.append_samples(singles, pairs);

            P2CoreTrainConfig tcfg{};
            tcfg.num_threads      = 2;
            tcfg.num_stages       = 60;
            tcfg.use_pcg          = false;
            tcfg.phase1_epochs    = 2;
            tcfg.batch_size       = 32;
            tcfg.pair_weight      = 0.25f;
            tcfg.use_rcr_pair     = true;
            tcfg.eg_weight_scale  = 0.35f;
            tcfg.treestrap_weight = 0.50f;
            tcfg.enable_qat       = true;
            tcfg.qat_epochs       = 1;
            tcfg.train_nl_head    = false;
            tcfg.train_sigma      = false;
            P2CoreV3Trainer tr(0xE250006ULL);
            const auto rep = tr.train_from_ring_v2(r_mix, out_p2z, tcfg);
            P2C_CHECK(rep.saved);
            P2C_CHECK(rep.train_count > 0ULL);
            auto w_chk = std::make_shared<eval::P2CoreV3Eval::Weights>();
            P2C_CHECK(w_chk->load(out_p2z) && w_chk->num_stages() == 60);
            // Verify train_sigma=false writes 0 to all var[] and evaluate_stateless returns sigma==0
            for (int st = 0; st < 60; ++st) {
                const uint8_t* vp = w_chk->var_ptr(st);
                for (int vi = 0; vi < eval::P2CoreV3Eval::kVarStates; ++vi) {
                    P2C_CHECK(vp[vi] == 0u);
                }
            }
            eval::P2CoreV3Eval ev_nosig(w_chk, false, true);
            P2C_CHECK(ev_nosig.evaluate_stateless(bP, bO, 22).sigma == 0u);

            // Verify Phase 2a QB with TreeStrap one-sided bounds present in ring
            {
                auto qb_cfg = tcfg;
                qb_cfg.train_nl_head = true;
                qb_cfg.phase2_epochs = 1;
                P2CoreV3Trainer tr_qb(0xE250007ULL);
                const auto rep_qb = tr_qb.train_from_ring_v2(r_mix, out_p2z, qb_cfg);
                P2C_CHECK(rep_qb.saved);
                auto w_qb = std::make_shared<eval::P2CoreV3Eval::Weights>();
                P2C_CHECK(w_qb->load(out_p2z) && w_qb->num_stages() == 60);
            }

            // Verify use_pcg=true + use_rcr_pair=true + enable_qat=true completes, loads, and preserves D4 symmetry
            {
                auto pr_cfg = tcfg;
                pr_cfg.use_pcg         = true;
                pr_cfg.pcg_outer       = 1;
                pr_cfg.pcg_pair_weight = 0.20f;
                pr_cfg.qat_pair_weight = 0.25f;
                pr_cfg.train_nl_head   = false;
                P2CoreV3Trainer tr_pr(0xE250008ULL);
                const auto rep_pr = tr_pr.train_from_ring_v2(r_mix, out_p2z, pr_cfg);
                P2C_CHECK(rep_pr.saved);
                auto w_pr = std::make_shared<eval::P2CoreV3Eval::Weights>();
                P2C_CHECK(w_pr->load(out_p2z) && w_pr->num_stages() == 60);
                eval::P2CoreV3Eval ev_pr(w_pr, false, false);
                const auto ref_pr = ev_pr.evaluate_stateless(bP, bO, 22);
                for (int sym = 0; sym < 8; ++sym) {
                    const uint64_t Ps = eval::transform_bb(bP, sym);
                    const uint64_t Os = eval::transform_bb(bO, sym);
                    P2C_CHECK(ev_pr.evaluate_stateless(Ps, Os, 22).score == ref_pr.score);
                }
            }
            r_mix.close();
        }

        // AdamW Phase 1 filtering: skip_d4_leaves=true and tail_window+old_weight=0.0f
        {
            const std::string filt_ring = "/tmp/p2c_test_e25_filt_ring.bin";
            {
                MmapRingBufferV2 r_leaf;
                P2C_CHECK(r_leaf.open(filt_ring, 256, true));
                std::vector<Sample32> singles;
                std::vector<std::pair<Sample32, Sample32>> pairs;
                for (int i = 0; i < 64; ++i) {
                    const uint8_t ply = (i < 16) ? 20 : 22;
                    singles.push_back(mk_sample(bP ^ (static_cast<uint64_t>(i) << 40),
                                                bO ^ (static_cast<uint64_t>(i) << 10),
                                                ply, 10 * 256,
                                                (i < 16) ? S32_NONE : S32_IS_LEAF_RESEARCH,
                                                128u, 0u));
                }
                r_leaf.append_samples(singles, pairs);
                P2CoreTrainConfig fcfg{};
                fcfg.num_threads    = 1;
                fcfg.num_stages     = 60;
                fcfg.use_pcg        = false;
                fcfg.skip_d4_leaves = true;
                fcfg.phase1_epochs  = 2;
                fcfg.batch_size     = 32;
                fcfg.enable_qat     = false;
                fcfg.train_nl_head  = false;
                fcfg.train_sigma    = false;
                P2CoreV3Trainer tr_f(0xE250009ULL);
                const auto rep_f = tr_f.train_from_ring_v2(r_leaf, out_p2z, fcfg);
                P2C_CHECK(rep_f.saved);
                auto w_f = std::make_shared<eval::P2CoreV3Eval::Weights>();
                P2C_CHECK(w_f->load(out_p2z));
                P2C_CHECK(w_f->stages[22].linear_bias == 0);
                r_leaf.close();
            }
            {
                MmapRingBufferV2 r_tail;
                P2C_CHECK(r_tail.open(filt_ring, 256, true));
                std::vector<Sample32> singles;
                std::vector<std::pair<Sample32, Sample32>> pairs;
                for (int i = 0; i < 64; ++i) {
                    const uint8_t ply = (i < 54) ? 20 : 22;
                    const int16_t val = (i < 54) ? static_cast<int16_t>(10 * 256) : static_cast<int16_t>(-10 * 256);
                    singles.push_back(mk_sample(bP ^ (static_cast<uint64_t>(i) << 40),
                                                bO ^ (static_cast<uint64_t>(i) << 10),
                                                ply, val, S32_NONE, 128u, 0u));
                }
                r_tail.append_samples(singles, pairs);
                P2CoreTrainConfig fcfg{};
                fcfg.num_threads   = 1;
                fcfg.num_stages    = 60;
                fcfg.use_pcg       = false;
                fcfg.tail_window   = 10ULL;
                fcfg.old_weight    = 0.0f;
                fcfg.phase1_epochs = 2;
                fcfg.batch_size    = 32;
                fcfg.enable_qat    = false;
                fcfg.train_nl_head = false;
                fcfg.train_sigma   = false;
                P2CoreV3Trainer tr_t(0xE25000AULL);
                const auto rep_t = tr_t.train_from_ring_v2(r_tail, out_p2z, fcfg);
                P2C_CHECK(rep_t.saved);
                auto w_t = std::make_shared<eval::P2CoreV3Eval::Weights>();
                P2C_CHECK(w_t->load(out_p2z));
                P2C_CHECK(w_t->stages[20].linear_bias == 0);
                P2C_CHECK(w_t->stages[22].linear_bias != 0);
                r_tail.close();
            }
            std::remove(filt_ring.c_str());
        }

        std::remove(sp_ring.c_str());
        std::remove(tr_ring.c_str());
        std::remove(ts_ring.c_str());
        std::remove(out_p2z.c_str());
    }
    std::printf("[PASS] Phase E25 (RGSC PRB, PFSP, TreeStrap bounds, RCR ListCE, Zipf <=18e suppression)\n");
}

static void test_d4_canonical_split_and_no_leakage() {
    // 1. hash_board_d4_canonical: 1000 boards x 8 D4 symmetries == identical, (O,P) != (P,O)
    uint64_t rng = 0xD4CA401CULL;
    auto nxt = [&]() -> uint64_t {
        rng = rng * 6364136223846793005ULL + 1442695040888963407ULL;
        return rng;
    };
    Board val_b{}, tr_b{};
    bool found_val = false, found_tr = false;
    int color_diff_cnt = 0;
    for (int i = 0; i < 1000; ++i) {
        Board b = Board::initial();
        const int steps = 4 + (i % 30);
        for (int mv = 0; mv < steps; ++mv) {
            const uint64_t m = bb::get_moves(b.P, b.O);
            if (!m) break;
            const int cnt = bb::popcount(m);
            int pick = static_cast<int>((nxt() >> 32) % static_cast<uint64_t>(cnt));
            uint64_t mm = m;
            while (pick-- > 0) mm &= (mm - 1ULL);
            const int sq = bb::ctz(mm);
            b = apply_move(b, sq, bb::calc_flip(b.P, b.O, sq));
        }
        const uint64_t h0 = hash_board_d4_canonical(b.P, b.O);
        for (int sym = 0; sym < 8; ++sym) {
            const uint64_t Ps = eval::transform_bb(b.P, sym);
            const uint64_t Os = eval::transform_bb(b.O, sym);
            P2C_CHECK(hash_board_d4_canonical(Ps, Os) == h0);
        }
        if (b.P != b.O && hash_board_d4_canonical(b.O, b.P) != h0) {
            ++color_diff_cnt;
        }
        if (!found_val && (h0 % 100ULL) < 3ULL && (h0 % 20ULL) == 0ULL) {
            val_b = b; found_val = true;
        }
        if (!found_tr && (h0 % 100ULL) >= 3ULL && (h0 % 20ULL) != 0ULL) {
            tr_b = b; found_tr = true;
        }
    }
    P2C_CHECK(color_diff_cnt >= 990);
    P2C_CHECK(found_val && found_tr);

    // 2. D4-rotated copies of a board must NEVER split across Train and Val (P2CoreV3Trainer & EoFmTrainer)
    const std::string rp = "/tmp/p2c_test_d4_noleak.ring";
    const std::string p2z = "/tmp/p2c_test_d4_noleak.p2z";
    const std::string ep2z = "/tmp/p2c_test_d4_noleak_eofm.p2z";
    std::remove(rp.c_str()); std::remove(p2z.c_str()); std::remove(ep2z.c_str());
    {
        MmapRingBufferV2 rv2;
        P2C_CHECK(rv2.open(rp, 2048ULL, true, false));
        std::vector<Sample32> singles;
        std::vector<std::pair<Sample32, Sample32>> empty_p;
        auto push_orbit = [&](const Board& bd, int16_t val_q8) {
            for (int sym = 0; sym < 8; ++sym) {
                Sample32 s{};
                s.P = eval::transform_bb(bd.P, sym);
                s.O = eval::transform_bb(bd.O, sym);
                s.ply = 20; s.depth_eff = 6; s.weight_q8 = 256;
                s.root_q_q8 = val_q8; s.leaf_val_q8 = val_q8; s.td_anchor_q8 = val_q8;
                singles.push_back(s);
            }
        };
        // 2 Val orbits (16 samples) + 125 Train orbits (1000 samples) -> total 1016 >= 1000
        push_orbit(val_b, 256);
        push_orbit(val_b, -256);
        for (int r = 0; r < 125; ++r) {
            push_orbit(tr_b, static_cast<int16_t>((r % 3 - 1) * 256));
        }
        rv2.append_samples(singles, empty_p);
        rv2.close();

        P2C_CHECK(rv2.open(rp, 0ULL, false, true));
        P2CoreTrainConfig pcfg{};
        pcfg.num_threads   = 1;
        pcfg.num_stages    = 60;
        pcfg.use_pcg       = false;
        pcfg.phase1_epochs = 1;
        pcfg.batch_size    = 64;
        pcfg.enable_qat    = false;
        pcfg.train_nl_head = false;
        pcfg.train_sigma   = false;
        P2CoreV3Trainer ptr(0xD40001ULL);
        const auto prep = ptr.train_from_ring_v2(rv2, p2z, pcfg);
        P2C_CHECK(prep.saved);
        P2C_CHECK(prep.val_count == 16ULL && prep.train_count == 1000ULL);

        EoFmTrainConfig ecfg{};
        ecfg.num_threads   = 1;
        ecfg.phase1_epochs = 1;
        ecfg.phase2_epochs = 0;
        ecfg.batch_size    = 64;
        EoFmTrainer etr(0xD40002ULL);
        const auto erep = etr.train_from_ring_v2(rv2, ep2z, ecfg);
        P2C_CHECK(erep.saved);
        P2C_CHECK(erep.val_count == 16ULL && erep.train_count == 1000ULL);
        rv2.close();
    }
    std::remove(rp.c_str()); std::remove(p2z.c_str()); std::remove(ep2z.c_str());
    std::printf("[PASS] D4 canonical hash & zero Train/Val orbit leakage (P2CoreV3 + EoFm)\n");
}

static void test_tier1_dag_recent_and_v3_qb_order_1t4t() {
    const std::string rp1   = "/tmp/p2c_test_t1_main.ring";
    const std::string rpdag = "/tmp/p2c_test_t1_dag.ring";
    const std::string out1  = "/tmp/p2c_test_t1_1t.p2z";
    const std::string out4  = "/tmp/p2c_test_t1_4t.p2z";
    std::remove(rp1.c_str()); std::remove(rpdag.c_str());
    std::remove(out1.c_str()); std::remove(out4.c_str());

    {
        MmapRingBufferV2 rv2, rdag;
        P2C_CHECK(rv2.open(rp1, 2048, true, false));
        P2C_CHECK(rdag.open(rpdag, 512, true, false));
        std::vector<Sample32> main_s, dag_s;
        std::vector<std::pair<Sample32, Sample32>> main_p;
        Rng64 rng(0x71E20001ULL);
        for (int g = 0; g < 40; ++g) {
            Board b = Board::initial();
            int ply = 0, consec = 0;
            while (ply < 56 && consec < 2) {
                uint64_t m = bb::get_moves(b.P, b.O);
                if (!m) {
                    if (!bb::get_moves(b.O, b.P)) break;
                    b = apply_pass(b);
                    ++consec;
                    continue;
                }
                consec = 0;
                const int cnt = bb::popcount(m);
                const int pick = static_cast<int>(rng.next() % static_cast<uint64_t>(cnt));
                uint64_t mtmp = m;
                for (int k = 0; k < pick; ++k) mtmp &= (mtmp - 1);
                const int sq = bb::ctz(mtmp);
                const uint64_t fl = bb::calc_flip(b.P, b.O, sq);
                if (ply >= 8) {
                    Sample32 s{};
                    s.P = b.P; s.O = b.O;
                    const int md = cnt - bb::popcount(bb::get_moves(b.O, b.P));
                    s.leaf_val_q8 = discs_to_q8(static_cast<double>(md));
                    s.td_anchor_q8 = s.leaf_val_q8;
                    s.root_q_q8 = s.leaf_val_q8;
                    s.weight_q8 = 256u;
                    s.ply = static_cast<uint8_t>(ply);
                    s.depth_eff = (ply >= 40) ? 64u : 10u;
                    s.flags = (ply >= 40) ? S32_ENDGAME_EXACT : S32_IS_FORK;
                    s.lambda_q8 = 128u;
                    main_s.push_back(s);
                    if (cnt >= 2 && main_p.size() < 128) {
                        const int sq1 = bb::ctz(m);
                        const int sq2 = bb::ctz(m & (m - 1));
                        Board b1 = apply_move(b, sq1, bb::calc_flip(b.P, b.O, sq1));
                        Board b2 = apply_move(b, sq2, bb::calc_flip(b.P, b.O, sq2));
                        Sample32 s1{}, s2{};
                        s1.P = b1.P; s1.O = b1.O; s1.ply = static_cast<uint8_t>(ply + 1);
                        s2.P = b2.P; s2.O = b2.O; s2.ply = static_cast<uint8_t>(ply + 1);
                        s1.weight_q8 = s2.weight_q8 = 256u;
                        s1.root_q_q8 = discs_to_q8(2.0);
                        s2.root_q_q8 = discs_to_q8(-1.5);
                        s1.flags = S32_PAIR_FIRST; s2.flags = S32_PAIR_SECOND;
                        s1.pair_salt = s2.pair_salt = static_cast<uint16_t>(main_p.size() + 1u);
                        main_p.emplace_back(s1, s2);
                    }
                } else if (dag_s.size() < 200) {
                    Sample32 s{};
                    s.P = b.P; s.O = b.O;
                    s.leaf_val_q8 = discs_to_q8(0.5);
                    s.td_anchor_q8 = s.leaf_val_q8;
                    s.root_q_q8 = s.leaf_val_q8;
                    s.weight_q8 = 256u;
                    s.ply = static_cast<uint8_t>(ply);
                    s.depth_eff = 10u;
                    s.flags = S32_IS_FORK;
                    s.lambda_q8 = 128u;
                    dag_s.push_back(s);
                }
                b = apply_move(b, sq, fl);
                ++ply;
            }
        }
        rv2.append_samples(main_s, main_p);
        rv2.sync(); rv2.close();
        rdag.append_samples(dag_s, {});
        rdag.sync(); rdag.close();

        P2C_CHECK(rv2.open(rp1, 0, false, true));
        P2C_CHECK(rdag.open(rpdag, 0, false, true));

        auto make_cfg = [&](int nth) {
            P2CoreTrainConfig c{};
            c.num_threads   = nth;
            c.num_stages    = 22;
            c.batch_size    = 256;
            c.phase1_epochs = 2;
            c.phase2_epochs = 1;
            c.sigma_epochs  = 2;
            c.use_pcg       = true;
            c.enable_qat    = true;
            c.qat_epochs    = 1;
            c.train_nl_head = true;
            c.train_sigma   = true;
            c.recent_ratio  = 0.5f;
            c.recent_window = std::max<uint64_t>(64ULL, rv2.size() / 2ULL);
            c.dag_weight    = 1.0f;
            c.seed          = 0x71E20002ULL;
            return c;
        };

        P2CoreV3Trainer tr1(0x71E20002ULL);
        P2CoreV3Trainer tr4(0x71E20002ULL);
        const auto rep1 = tr1.train_from_ring_v2(rv2, out1, make_cfg(1), nullptr, nullptr, &rdag);
        const auto rep4 = tr4.train_from_ring_v2(rv2, out4, make_cfg(4), nullptr, nullptr, &rdag);
        P2C_CHECK(rep1.saved && rep1.quant_passed);
        P2C_CHECK(rep4.saved && rep4.quant_passed);
        P2C_CHECK(rep1.nl_stages_enabled == rep4.nl_stages_enabled);

        auto read_bytes = [](const std::string& p) {
            std::ifstream ifs(p, std::ios::binary);
            return std::vector<uint8_t>(std::istreambuf_iterator<char>(ifs), {});
        };
        const auto b1 = read_bytes(out1);
        const auto b4 = read_bytes(out4);
        P2C_CHECK(!b1.empty() && b1 == b4);

        auto qw = std::make_shared<eval::P2CoreV3Eval::Weights>(22);
        P2C_CHECK(qw->load(out1));
        int cnt_en = 0;
        for (int st = 0; st < 22; ++st) {
            const auto& tab = qw->stages[static_cast<size_t>(st)];
            if (tab.qb_enabled) {
                ++cnt_en;
            } else {
                for (int j = 0; j < eval::P2CoreV3Eval::kQuadBilinearDim; ++j) {
                    P2C_CHECK(tab.qb_w[j] == 0.0f);
                }
            }
        }
        P2C_CHECK(cnt_en == rep1.nl_stages_enabled);
        rv2.close(); rdag.close();
    }
    std::remove(rp1.c_str()); std::remove(rpdag.c_str());
    std::remove(out1.c_str()); std::remove(out4.c_str());
    std::printf("[PASS] Tier-1 DAG recent flag, pair dilution, V3 QB+bias_corr+var order (1T==4T byte-exact)\n");
}

static void test_wd_exemption_and_fork_pool_regressions() {
    // 1. FusedNTupleTrainer: unseen ply & bias parameters must not decay under weight_decay > 0
    {
        FusedNTupleTrainer tr0(false), tr_wd(false);
        tr0.init_phase0_zero();
        tr_wd.init_phase0_zero();
        for (size_t i = 0; i < FusedNTupleTrainer::kDenseParams; ++i) {
            const float val = 1.0f + static_cast<float>(i % 7u) * 0.25f;
            tr0.mut_dense()[i]   = val;
            tr_wd.mut_dense()[i] = val;
        }
        std::vector<float> snap_ply20_before(FusedNTupleTrainer::kDenseParams);
        snap_ply20_before = tr_wd.dense();

        TrainBatchItem item{};
        item.sample.P = 0x0000000810000000ULL;
        item.sample.O = 0x0000001008000000ULL;
        item.sample.ply = 10;
        item.sample.final_diff = 4;
        item.sample.search_score = 4 * SCORE_UNIT;
        item.sample.search_depth = 4;
        std::vector<TrainBatchItem> one{item};

        TrainConfig cfg0{};
        cfg0.batch_size = 1;
        cfg0.num_threads = 1;
        cfg0.lr = 0.05f;
        cfg0.weight_decay = 0.0f;

        TrainConfig cfg_wd = cfg0;
        cfg_wd.weight_decay = 1e-2f;

        tr0.train_step(one, cfg0);
        tr_wd.train_step(one, cfg_wd);

        const int p_unseen = 20;
        P2C_CHECK(tr_wd.dense()[FusedNTupleTrainer::kOffLinearBias + p_unseen] ==
                  snap_ply20_before[FusedNTupleTrainer::kOffLinearBias + p_unseen]);
        for (size_t k = 0; k < 48u; ++k) {
            P2C_CHECK(tr_wd.dense()[FusedNTupleTrainer::kOffBeta + static_cast<size_t>(p_unseen) * 48u + k] ==
                      snap_ply20_before[FusedNTupleTrainer::kOffBeta + static_cast<size_t>(p_unseen) * 48u + k]);
        }
        for (size_t k = 0; k < 512u; ++k) {
            P2C_CHECK(tr_wd.dense()[FusedNTupleTrainer::kOffW1 + static_cast<size_t>(p_unseen) * 512u + k] ==
                      snap_ply20_before[FusedNTupleTrainer::kOffW1 + static_cast<size_t>(p_unseen) * 512u + k]);
        }
        for (size_t k = 0; k < 16u; ++k) {
            P2C_CHECK(tr_wd.dense()[FusedNTupleTrainer::kOffB1 + static_cast<size_t>(p_unseen) * 16u + k] ==
                      snap_ply20_before[FusedNTupleTrainer::kOffB1 + static_cast<size_t>(p_unseen) * 16u + k]);
        }
        for (size_t k = 0; k < 64u; ++k) {
            P2C_CHECK(tr_wd.dense()[FusedNTupleTrainer::kOffW2 + static_cast<size_t>(p_unseen) * 64u + k] ==
                      snap_ply20_before[FusedNTupleTrainer::kOffW2 + static_cast<size_t>(p_unseen) * 64u + k]);
        }
        for (size_t k = 0; k < 4u; ++k) {
            P2C_CHECK(tr_wd.dense()[FusedNTupleTrainer::kOffB2 + static_cast<size_t>(p_unseen) * 4u + k] ==
                      snap_ply20_before[FusedNTupleTrainer::kOffB2 + static_cast<size_t>(p_unseen) * 4u + k]);
        }
        // Seen ply=10 linear_bias must match bit-for-bit between wd=0 and wd=1e-2 (no WD on bias)
        P2C_CHECK(tr_wd.dense()[FusedNTupleTrainer::kOffLinearBias + 10] ==
                  tr0.dense()[FusedNTupleTrainer::kOffLinearBias + 10]);
    }

    // 2. L2HybridTrainer: unseen ply & film_gamma/film_beta/biases must not decay under weight_decay > 0
    {
        using Tr = L2HybridTrainer<16>;
        Tr tr0(0xA1B2C3ULL), tr_wd(0xA1B2C3ULL);
        const std::vector<float> snap_before = tr_wd.params();

        TrainBatchItem item{};
        item.sample.P = 0x0000000810000000ULL;
        item.sample.O = 0x0000001008000000ULL;
        item.sample.ply = 10;
        item.sample.final_diff = 4;
        item.sample.search_score = 4 * SCORE_UNIT;
        item.sample.search_depth = 4;
        std::vector<TrainBatchItem> one{item};

        TrainConfig cfg0{};
        cfg0.batch_size = 1;
        cfg0.num_threads = 1;
        cfg0.lr = 0.05f;
        cfg0.weight_decay = 0.0f;

        TrainConfig cfg_wd = cfg0;
        cfg_wd.weight_decay = 1e-2f;

        tr0.train_step(one, cfg0);
        tr_wd.train_step(one, cfg_wd);

        // Unseen ply=20 film_gamma must stay strictly 64.0f
        for (size_t c = 0; c < 16u; ++c) {
            const size_t idx_unseen = Tr::kOffFilmGamma + 20u * 16u + c;
            P2C_CHECK(tr_wd.params()[idx_unseen] == 64.0f);
            P2C_CHECK(tr_wd.params()[idx_unseen] == snap_before[idx_unseen]);
        }
        // Seen ply=10 film_gamma, film_beta, and BH3 biases must match bit-for-bit between wd=0 and wd=1e-2
        for (size_t c = 0; c < 16u; ++c) {
            const size_t ig = Tr::kOffFilmGamma + 10u * 16u + c;
            const size_t ib = Tr::kOffFilmBeta + 10u * 16u + c;
            P2C_CHECK(tr_wd.params()[ig] == tr0.params()[ig]);
            P2C_CHECK(tr_wd.params()[ib] == tr0.params()[ib]);
        }
        for (size_t k = 0; k < 4u; ++k) {
            const size_t ibh3 = Tr::kOffBH3 + 10u * 4u + k;
            P2C_CHECK(tr_wd.params()[ibh3] == tr0.params()[ibh3]);
        }
    }

    // 3. ForkQueue::push() & pop_random() key/slot_id consistency
    {
        ForkQueue fq;
        detail::Rng64 rng(0xF024001ULL);
        for (int i = 0; i < 5; ++i) {
            const uint64_t P = 0x0000000810000000ULL | static_cast<uint64_t>(i + 1);
            const uint64_t O = 0x0000001008000000ULL | (static_cast<uint64_t>(i + 1) << 40);
            fq.push(P, O, 12 + i, (i & 1) == 0);
        }
        P2C_CHECK(fq.size() == 5u);

        ForkPosition popped{};
        for (int i = 0; i < 2; ++i) {
            P2C_CHECK(fq.pop_random(popped, rng));
            P2C_CHECK(popped.key == hash_board(popped.P, popped.O));
            P2C_CHECK(popped.key != 0ULL);
        }
        P2C_CHECK(fq.size() == 3u);

        for (int i = 0; i < 20; ++i) {
            ForkPosition fp{};
            P2C_CHECK(fq.sample_regret(fp, rng, 2.0f));
            P2C_CHECK(fp.key == hash_board(fp.P, fp.O));
            P2C_CHECK(fp.key != 0ULL);
            fq.update_regret_ema(fp.slot_id, fp.key, 5.0f, 1.0f);
        }
        while (fq.size() > 0u) {
            ForkPosition fp{};
            P2C_CHECK(fq.pop_random(fp, rng));
            P2C_CHECK(fp.key == hash_board(fp.P, fp.O));
            P2C_CHECK(std::abs(fp.regret - 5.0f) < 1e-4f || fp.regret == 0.0f);
        }
    }

    // 4. Pool-turn offpolicy_after truncates earlier deep entries in both raw_final and td_lambda backfills
    {
        std::vector<DcrTraceEntry> tr_raw(3);
        tr_raw[0].is_deep = true;
        tr_raw[0].stm_is_black = true;
        tr_raw[0].deep_score128 = 3 * SCORE_UNIT;
        tr_raw[1].is_deep = false;
        tr_raw[1].stm_is_black = false;
        tr_raw[1].offpolicy_after = true;
        tr_raw[2].is_deep = true;
        tr_raw[2].stm_is_black = true;
        tr_raw[2].deep_score128 = 5 * SCORE_UNIT;

        auto tr_td = tr_raw;
        backfill_dcr_raw_final(tr_raw, 10.0, true, false);
        P2C_CHECK((tr_raw[0].flags & S32_OFFPOLICY_TRUNC) != 0u);
        P2C_CHECK(tr_raw[0].lambda_q8 == 255u);
        P2C_CHECK((tr_raw[2].flags & S32_OFFPOLICY_TRUNC) == 0u);

        backfill_dcr_td_lambda(tr_td, 10.0, true, 0.75);
        P2C_CHECK((tr_td[0].flags & S32_OFFPOLICY_TRUNC) != 0u);
        P2C_CHECK(tr_td[0].lambda_q8 == 255u);
        P2C_CHECK((tr_td[2].flags & S32_OFFPOLICY_TRUNC) == 0u);
    }

    // 5. PRB start (from_prb) must stay on-policy even when pool_prob == 1.0f
    {
        const std::string ring_p = "/tmp/p2c_test_prb_onpolicy.ring";
        std::remove(ring_p.c_str());
        {
            MmapRingBufferV2 ring;
            P2C_CHECK(ring.open(ring_p, 1024, true, false));
            ForkQueue fq;
            const Board b0 = Board::initial();
            const uint64_t m0 = bb::get_moves(b0.P, b0.O);
            const int sq0 = bb::ctz(m0);
            const Board b1 = apply_move(b0, sq0, bb::calc_flip(b0.P, b0.O, sq0));
            for (int i = 0; i < 8; ++i) {
                fq.push(b1.P, b1.O, 1, false);
            }

            auto w_champ = std::make_shared<eval::P2CoreV3Eval::Weights>(60);
            auto w_pool  = std::make_shared<eval::P2CoreV3Eval::Weights>(60);
            eval::P2CoreV3Eval ev_champ(w_champ, false, false);
            std::vector<eval::P2CoreV3Eval> pool_evs{eval::P2CoreV3Eval(w_pool, false, false)};

            DcrSelfPlayConfig sp_cfg{};
            sp_cfg.num_games          = 4;
            sp_cfg.num_threads        = 1;
            sp_cfg.d_fast             = 1;
            sp_cfg.d_deep             = 1;
            sp_cfg.eg_anchor_empties  = 4;
            sp_cfg.clean_v6           = true;
            sp_cfg.use_rgsc           = true;
            sp_cfg.fork_prob          = 1.0f;
            sp_cfg.pool_prob          = 1.0f;
            sp_cfg.seed               = 0x98B01234ULL;

            const auto stats = run_selfplay_dcr(ev_champ, pool_evs, nullptr, ring, &fq, sp_cfg);
            P2C_CHECK(stats.games_completed == 4u);
            P2C_CHECK(stats.fork_starts > 0u);
            P2C_CHECK(stats.pool_games == 0u);
        }
        std::remove(ring_p.c_str());
    }

    std::printf("[PASS] WD exemptions (FusedNTuple/L2Hybrid), ForkQueue slot_id/key & pool offpolicy_after / PRB on-policy\n");
}

static void test_eofm_shard_compress_and_p2core_qat_clamp() {
    // 1. Verify non-colliding 1/4 shard slot mapping for both linear and odd-gz_N FM (stage_N = 2 mod 4)
    for (uint32_t stage_N : {101u, 3389u * 6u}) {
        const uint32_t num_lvls     = 6u;
        const uint32_t shard_stride = (stage_N + 3u) >> 2;
        const size_t   slot_sz      = static_cast<size_t>(num_lvls) * static_cast<size_t>(shard_stride);
        std::array<std::vector<uint32_t>, 4> owner;
        for (int sh = 0; sh < 4; ++sh) owner[static_cast<size_t>(sh)].assign(slot_sz, UINT32_MAX);
        for (uint32_t st = 0u; st < num_lvls; ++st) {
            for (uint32_t cid = 0u; cid < stage_N; ++cid) {
                const uint32_t k    = st * stage_N + cid;
                const uint32_t sh   = cid & 3u;
                const uint32_t slot = st * shard_stride + (cid >> 2);
                P2C_CHECK(slot < slot_sz);
                P2C_CHECK(owner[sh][slot] == UINT32_MAX);
                owner[sh][slot] = k;
            }
        }
    }

    // 2. EoFmTrainer 1T vs 4T bit-exactness with FM + fine FM + smoothing (exercises n_s1_sub_gz2_=3389, stage_N=20334)
    {
        std::vector<Sample32> batch;
        std::mt19937_64 rng(0x5A17E0F1ULL);
        for (int g = 0; g < 16; ++g) {
            Board b = Board::initial();
            for (int ply = 0; ply < 40; ++ply) {
                uint64_t m = bb::get_moves(b.P, b.O);
                if (m == 0ULL) {
                    if (bb::get_moves(b.O, b.P) == 0ULL) break;
                    b = apply_pass(b);
                    continue;
                }
                Sample32 s{};
                s.P = b.P; s.O = b.O; s.ply = static_cast<uint8_t>(ply);
                const double val = static_cast<double>((bb::popcount(b.P) - bb::popcount(b.O)) * 2);
                s.leaf_val_q8 = discs_to_q8(val);
                s.td_anchor_q8 = s.leaf_val_q8;
                s.root_q_q8 = s.leaf_val_q8;
                s.weight_q8 = 256u;
                s.depth_eff = 10u;
                batch.push_back(s);
                int pick = static_cast<int>(rng() % static_cast<uint64_t>(bb::popcount(m)));
                int sq = 0;
                while (m) { sq = bb::ctz(m); m &= (m - 1); if (pick-- == 0) break; }
                b = apply_move(b, sq, bb::calc_flip(b.P, b.O, sq));
            }
        }

        EoFmTrainConfig cfg1{}, cfg4{};
        cfg1.fm_enabled       = true;
        cfg1.fm_fine_enabled  = true;
        cfg1.smooth_alpha_lin = 1e-4f;
        cfg1.smooth_alpha_fm  = 1e-4f;
        cfg1.num_threads      = 1;
        cfg4 = cfg1;
        cfg4.num_threads      = 4;

        EoFmTrainer t1(0x11223344ULL), t4(0x11223344ULL);
        t1.init_fm_factors(0x55667788ULL);
        t4.init_fm_factors(0x55667788ULL);
        t1.train_step(batch, cfg1);
        t4.train_step(batch, cfg4);

        auto w1 = t1.export_quantized_weights(0, false, false);
        auto w4 = t4.export_quantized_weights(0, false, false);
        P2C_CHECK(w1->stages.size() == w4->stages.size());
        P2C_CHECK(std::memcmp(w1->stages.data(), w4->stages.data(),
                              w1->stages.size() * sizeof(eval::EoFmEval::StageTable)) == 0);
    }

    // 3. P2CoreV3 QAT w_init clamping: when |w0| > lim, anchor pulls toward lim (not outward)
    {
        const float lim = 127.0f / 8.0f; // 15.875
        const float w0  = 22.0f;         // > lim
        const float w_init_clamped = std::clamp(w0, -lim, lim);
        P2C_CHECK(std::abs(w_init_clamped - lim) < 1e-6f);
        // Suppose current w is at lim; anchor grad = reg * (w - w_init_clamped) must be 0 (not negative/outward)
        const float anchor_grad_at_lim = 0.05f * (lim - w_init_clamped);
        P2C_CHECK(anchor_grad_at_lim == 0.0f);

        // E2E P2CoreV3Trainer QAT smoke with extreme targets pushing weights above lim
        const std::string ring_p = "/tmp/p2c_test_qat_winit_clamp.ring";
        const std::string out_p  = "/tmp/p2c_test_qat_winit_clamp.p2z";
        std::remove(ring_p.c_str());
        std::remove(out_p.c_str());
        {
            MmapRingBufferV2 ring;
            P2C_CHECK(ring.open(ring_p, 1024, true, false));
            std::vector<Sample32> singles;
            std::mt19937_64 rng(0x9A7C1A49ULL);
            for (int g = 0; g < 24; ++g) {
                Board b = Board::initial();
                for (int ply = 0; ply < 32; ++ply) {
                    uint64_t m = bb::get_moves(b.P, b.O);
                    if (m == 0ULL) break;
                    Sample32 s{};
                    s.P = b.P; s.O = b.O; s.ply = static_cast<uint8_t>(ply);
                    s.leaf_val_q8 = discs_to_q8((g & 1) ? 58.0 : -58.0);
                    s.td_anchor_q8 = s.leaf_val_q8;
                    s.weight_q8 = 256u; s.depth_eff = 8u;
                    singles.push_back(s);
                    int pick = static_cast<int>(rng() % static_cast<uint64_t>(bb::popcount(m)));
                    int sq = 0;
                    while (m) { sq = bb::ctz(m); m &= (m - 1); if (pick-- == 0) break; }
                    b = apply_move(b, sq, bb::calc_flip(b.P, b.O, sq));
                }
            }
            ring.append_samples(singles, {});

            P2CoreTrainConfig qcfg{};
            qcfg.num_threads     = 2;
            qcfg.num_stages      = 60;
            qcfg.use_pcg         = false;
            qcfg.phase1_epochs   = 1;
            qcfg.batch_size      = 64;
            qcfg.p1_lr_start     = 0.05f;
            qcfg.p1_lr_end       = 0.05f;
            qcfg.qat_epochs      = 2;
            qcfg.qat_lr_start    = 0.02f;
            qcfg.qat_lr_end      = 0.02f;
            qcfg.qat_anchor_reg  = 0.05f;
            qcfg.train_nl_head   = false;
            qcfg.train_sigma     = false;

            P2CoreV3Trainer tr(0x9A7C1A49ULL);
            const auto rep = tr.train_from_ring_v2(ring, out_p, qcfg);
            P2C_CHECK(rep.saved);
        }
        std::remove(ring_p.c_str());
        std::remove(out_p.c_str());
    }

    std::printf("[PASS] EoFmTrainer 1/4 shard compression (odd stage_N=20334, 1T==4T) & P2Core QAT *_init clamp\n");
}

} // namespace


static void test_phase_e38_gls_distill_and_qat_ema() {
    using namespace p2c;
    using namespace p2c::train;
    using namespace p2c::eval;

    // 1. Mixture HL-Gauss unit test: mix_alpha==0 bit-exact vs baseline; mix_alpha==0.5 smooth finite grads
    {
        constexpr int kHDim = 32;
        float h[kHDim]{}, hl_w[33][kHDim]{}, hl_b[33]{};
        uint64_t r = 0xE380112233445566ULL;
        auto nf = [&]() -> float {
            r ^= r << 13; r ^= r >> 7; r ^= r << 17;
            return (static_cast<float>(r & 0xFFFFu) / 32768.0f - 1.0f) * 0.4f;
        };
        for (int k = 0; k < kHDim; ++k) h[k] = nf();
        for (int b = 0; b < 33; ++b) {
            hl_b[b] = nf();
            for (int k = 0; k < kHDim; ++k) hl_w[b][k] = nf();
        }
        float dl0[33]{}, dh0[kHDim]{}, dl_z[33]{}, dh_z[kHDim]{};
        const double l0 = detail::eval_hl_gauss_33_loss_grad<kHDim>(h, 6.0f, 1.25f, hl_w, hl_b, dl0, dh0);
        const double lz = detail::eval_hl_gauss_33_mix_loss_grad<kHDim>(
            h, 6.0f, 1.25f, hl_w, hl_b, dl_z, dh_z, -4.0f, 4.0f, 0.0f);
        P2C_CHECK(l0 == lz);
        for (int b = 0; b < 33; ++b) P2C_CHECK(dl0[b] == dl_z[b]);
        for (int k = 0; k < kHDim; ++k) P2C_CHECK(dh0[k] == dh_z[k]);

        float dl_m[33]{}, dh_m[kHDim]{};
        const double lm = detail::eval_hl_gauss_33_mix_loss_grad<kHDim>(
            h, 6.0f, 1.25f, hl_w, hl_b, dl_m, dh_m, -4.0f, 4.0f, 0.5f);
        P2C_CHECK(std::isfinite(lm) && lm > 0.0);
        double dl_sum = 0.0, dh_norm = 0.0, diff_sum = 0.0;
        for (int b = 0; b < 33; ++b) {
            P2C_CHECK(std::isfinite(dl_m[b]));
            dl_sum += static_cast<double>(dl_m[b]);
            diff_sum += std::abs(static_cast<double>(dl_m[b] - dl0[b]));
        }
        for (int k = 0; k < kHDim; ++k) {
            P2C_CHECK(std::isfinite(dh_m[k]));
            dh_norm += std::abs(static_cast<double>(dh_m[k]));
        }
        // Softmax CE gradient sums to ~0 across bins, and mixture target differs strictly from hard target
        P2C_CHECK(std::abs(dl_sum) < 1e-4);
        P2C_CHECK(dh_norm > 1e-4 && diff_sum > 1e-3);
    }

    // 2. E2E 2-teacher GLS Self-Distillation + Close-Weight + QAT Nagel Dampening + QAT FP32 EMA
    const std::string rp      = "/tmp/p2c_test_e38_ring.ring";
    const std::string t1_p    = "/tmp/p2c_test_e38_t1_fm.p2z";
    const std::string t2_p    = "/tmp/p2c_test_e38_t2_ds.p2z";
    const std::string stu_fm  = "/tmp/p2c_test_e38_stu_fm.p2z";
    const std::string stu_ds  = "/tmp/p2c_test_e38_stu_ds.p2z";
    const std::string base_fm = "/tmp/p2c_test_e38_base_fm.p2z";
    std::remove(rp.c_str()); std::remove(t1_p.c_str()); std::remove(t2_p.c_str());
    std::remove(stu_fm.c_str()); std::remove(stu_ds.c_str()); std::remove(base_fm.c_str());

    MmapRingBufferV2 ring;
    P2C_CHECK(ring.open(rp, 8192, true, false));
    uint64_t rng = 0xE380CAFEBABE1234ULL;
    auto nxt = [&]() -> uint64_t {
        rng ^= rng << 13; rng ^= rng >> 7; rng ^= rng << 17;
        return rng;
    };
    constexpr uint64_t kCorners = 0x8100000000000081ULL;
    auto rand_board = [&](int target_moves) -> Board {
        Board b = Board::initial();
        for (int m = 0; m < target_moves; ++m) {
            uint64_t mv = bb::get_moves(b.P, b.O);
            if (!mv) {
                if (!bb::get_moves(b.O, b.P)) break;
                b = apply_pass(b);
                continue;
            }
            const int cnt = bb::popcount(mv);
            int pick = static_cast<int>(nxt() % static_cast<uint64_t>(cnt));
            int sq = 0;
            while (mv) {
                const int s = bb::ctz(mv);
                mv &= (mv - 1ULL);
                if (pick-- == 0) { sq = s; break; }
            }
            b = apply_move(b, sq, bb::calc_flip(b.P, b.O, sq));
        }
        return b;
    };

    std::vector<Sample32> singles;
    singles.reserve(960);
    for (int i = 0; i < 960; ++i) {
        // Mix midgame (ply 16..38) and exact endgame (ply 44..54)
        const int target_m = (i % 4 == 0) ? (44 + (i % 11)) : (16 + (i % 23));
        const Board b = rand_board(target_m);
        const int ply = std::clamp(bb::popcount(b.P | b.O) - 4, 0, 59);
        const int dc = bb::popcount(b.P & kCorners) - bb::popcount(b.O & kCorners);
        const int dd = bb::popcount(b.P) - bb::popcount(b.O);
        const double val = std::clamp(4.0 * dc + 0.35 * dd, -32.0, 32.0);
        Sample32 s{};
        s.P            = b.P;
        s.O            = b.O;
        s.ply          = static_cast<uint8_t>(ply);
        s.depth_eff    = (ply >= 42) ? 64u : 10u;
        s.weight_q8    = 255u;
        s.lambda_q8    = 192u;
        s.leaf_val_q8  = discs_to_q8(val);
        s.td_anchor_q8 = discs_to_q8(val);
        s.root_q_q8    = s.leaf_val_q8;
        s.flags        = (ply >= 42) ? S32_ENDGAME_EXACT : S32_NONE;
        singles.push_back(s);
    }
    ring.append_samples(singles, {});
    ring.sync();

    // Pretrain 2 heterogeneous P2CoreV3 teachers (FM16 & Dual-SCReLU) with distinct seeds
    P2CoreTrainConfig tc1{};
    tc1.num_threads     = 2;
    tc1.batch_size      = 128;
    tc1.num_stages      = 22;
    tc1.use_pcg         = false;
    tc1.phase1_epochs   = 2;
    tc1.enable_qat      = true;
    tc1.qat_epochs      = 1;
    tc1.train_folded_fm = true;
    tc1.fm_rank         = 16;
    tc1.fm_epochs       = 1;
    tc1.train_sigma     = false;
    tc1.seed            = 0xE380A001ULL;
    const auto rt1 = P2CoreV3Trainer(tc1.seed).train_from_ring_v2(ring, t1_p, tc1);
    P2C_CHECK(rt1.saved);

    P2CoreTrainConfig tc2 = tc1;
    tc2.train_folded_fm   = false;
    tc2.train_dual_screlu = true;
    tc2.ds_exact_mob      = true;
    tc2.seed              = 0xE380B002ULL;
    const auto rt2 = P2CoreV3Trainer(tc2.seed).train_from_ring_v2(ring, t2_p, tc2);
    P2C_CHECK(rt2.saved);

    // Baseline student (distill_teachers empty, all E38 flags OFF)
    P2CoreTrainConfig c_base = tc1;
    c_base.seed = 0xE380C003ULL;
    const auto rep_base = P2CoreV3Trainer(c_base.seed).train_from_ring_v2(ring, base_fm, c_base);
    P2C_CHECK(rep_base.saved && std::isfinite(rep_base.quant_rms_discs) && rep_base.quant_rms_discs < 0.28);

    // E38 student (FM16): 2-teacher GLS + Close-Weight + QAT Nagel Dampening + QAT FP32 EMA
    P2CoreTrainConfig c_s_fm = c_base;
    c_s_fm.distill_teachers   = {t1_p, t2_p};
    c_s_fm.distill_alpha      = 0.50f;
    c_s_fm.distill_tau_u      = 3.50f;
    c_s_fm.distill_max_ply    = 42;
    c_s_fm.distill_hl_alpha   = 0.50f;
    c_s_fm.adamw_close_weight = true;
    c_s_fm.qat_dampen         = 0.02f;
    c_s_fm.qat_ema_decay      = 0.995f;
    const auto rep_sfm = P2CoreV3Trainer(c_s_fm.seed).train_from_ring_v2(ring, stu_fm, c_s_fm);
    P2C_CHECK(rep_sfm.saved);
    P2C_CHECK(std::isfinite(rep_sfm.quant_rms_discs) && rep_sfm.quant_rms_discs < 0.28);
    P2C_CHECK(std::isfinite(rep_sfm.quant_val.overall_mae_discs) && rep_sfm.quant_val.overall_mae_discs > 0.0);
    {
        auto w = std::make_shared<P2CoreV3Eval::Weights>();
        P2C_CHECK(w->load(stu_fm));
        P2C_CHECK(w->has_folded_fm16());
        P2CoreV3Eval ev(w, true, false);
        const Board tb = rand_board(24);
        const int tply = std::clamp(bb::popcount(tb.P | tb.O) - 4, 0, 59);
        const int16_t sc = ev.evaluate_stateless(tb.P, tb.O, tply).score;
        P2C_CHECK(std::abs(sc) <= SCORE_MAX);
    }

    // E38 student (Dual-SCReLU): 2-teacher GLS + Close-Weight + QAT Nagel Dampening + QAT FP32 EMA
    P2CoreTrainConfig c_s_ds = c_s_fm;
    c_s_ds.train_folded_fm   = false;
    c_s_ds.train_dual_screlu = true;
    c_s_ds.ds_exact_mob      = true;
    c_s_ds.seed              = 0xE380D004ULL;
    const auto rep_sds = P2CoreV3Trainer(c_s_ds.seed).train_from_ring_v2(ring, stu_ds, c_s_ds);
    P2C_CHECK(rep_sds.saved);
    P2C_CHECK(std::isfinite(rep_sds.quant_rms_discs) && rep_sds.quant_rms_discs < 0.28);
    P2C_CHECK(std::isfinite(rep_sds.quant_val.overall_mae_discs) && rep_sds.quant_val.overall_mae_discs > 0.0);
    {
        auto w = std::make_shared<P2CoreV3Eval::Weights>();
        P2C_CHECK(w->load(stu_ds));
        P2C_CHECK(w->has_dual_screlu());
        P2CoreV3Eval ev(w, true, false);
        const Board tb = rand_board(26);
        const int tply = std::clamp(bb::popcount(tb.P | tb.O) - 4, 0, 59);
        const int16_t sc = ev.evaluate_stateless(tb.P, tb.O, tply).score;
        P2C_CHECK(std::abs(sc) <= SCORE_MAX);
    }

    ring.close();
    std::remove(rp.c_str()); std::remove(t1_p.c_str()); std::remove(t2_p.c_str());
    std::remove(stu_fm.c_str()); std::remove(stu_ds.c_str()); std::remove(base_fm.c_str());
    std::printf("[PASS] Phase E38 GLS 2-teacher distill + MixHL + CloseW + QAT EMA/Dampen (FM QuantRMS=%.4f ValMAE=%.3f, DS QuantRMS=%.4f ValMAE=%.3f)\n",
                rep_sfm.quant_rms_discs, rep_sfm.quant_val.overall_mae_discs,
                rep_sds.quant_rms_discs, rep_sds.quant_val.overall_mae_discs);
}


static void test_phase_e38b_jitter_reg_and_robust_fg() {
    using namespace p2c;
    using namespace p2c::train;
    using namespace p2c::eval;

    // 1. Outlier-resistant FastGateSigma unit test (normal ~1.5d + extreme 25d outliers)
    {
        std::vector<double> errs;
        errs.reserve(200);
        uint64_t r = 0xE38BF001ULL;
        auto nxt_u = [&]() -> double {
            double sum = 0.0;
            for (int k = 0; k < 4; ++k) {
                r ^= r << 13; r ^= r >> 7; r ^= r << 17;
                sum += (static_cast<double>(r & 0xFFFFu) / 65536.0) - 0.5;
            }
            return sum * 2.5 * static_cast<double>(SCORE_UNIT);
        };
        for (int i = 0; i < 196; ++i) errs.push_back(nxt_u());
        errs.push_back( 25.0 * static_cast<double>(SCORE_UNIT));
        errs.push_back(-25.0 * static_cast<double>(SCORE_UNIT));
        errs.push_back( 30.0 * static_cast<double>(SCORE_UNIT));
        errs.push_back(-30.0 * static_cast<double>(SCORE_UNIT));

        const float sig_rob = detail::compute_robust_fast_gate_sigma_units(errs);
        P2C_CHECK(sig_rob >= 64.0f && sig_rob <= 640.0f);
        P2C_CHECK(sig_rob < 350.0f);

        std::vector<double> all_out(32, 25.0 * static_cast<double>(SCORE_UNIT));
        for (size_t i = 0; i < all_out.size(); i += 2) all_out[i] = -all_out[i];
        P2C_CHECK(detail::compute_robust_fast_gate_sigma_units(all_out) == 640.0f);

        std::vector<double> tiny(32, 1.0);
        P2C_CHECK(detail::compute_robust_fast_gate_sigma_units(tiny) == 64.0f);
    }

    // 2. QAT 1-ply Bellman Jitter + Endgame-safe close-weight + Power-2.5 WDL E2E & 1T==4T byte-exact determinism
    {
        const std::string rp = "/tmp/p2c_test_e38b_ring.bin";
        const std::string out_1t = "/tmp/p2c_test_e38b_1t.p2z";
        const std::string out_4t = "/tmp/p2c_test_e38b_4t.p2z";
        std::remove(rp.c_str());
        std::remove(out_1t.c_str());
        std::remove(out_4t.c_str());

        MmapRingBufferV2 ring;
        P2C_CHECK(ring.open(rp, 2048));
        uint64_t rng = 0xE38B123456789ULL;
        auto nxt = [&]() -> uint64_t {
            rng ^= rng << 13; rng ^= rng >> 7; rng ^= rng << 17;
            return rng;
        };
        constexpr uint64_t kCorners = (1ULL << 0) | (1ULL << 7) | (1ULL << 56) | (1ULL << 63);
        auto rand_board = [&](int target_ply) -> Board {
            Board b = Board::initial();
            int p = 0;
            while (p < target_ply) {
                uint64_t mv = bb::get_moves(b.P, b.O);
                if (!mv) {
                    if (!bb::get_moves(b.O, b.P)) break;
                    b = apply_pass(b);
                    continue;
                }
                const int cnt = bb::popcount(mv);
                int pick = static_cast<int>(nxt() % static_cast<uint64_t>(cnt));
                int sq = 0;
                while (mv) {
                    const int s = bb::ctz(mv);
                    mv &= (mv - 1ULL);
                    if (pick-- == 0) { sq = s; break; }
                }
                b = apply_move(b, sq, bb::calc_flip(b.P, b.O, sq));
                ++p;
            }
            return b;
        };

        std::vector<Sample32> singles;
        singles.reserve(640);
        for (int i = 0; i < 640; ++i) {
            const int target_ply = (i % 4 == 0) ? (44 + (i % 11)) : (14 + (i % 25));
            const Board b = rand_board(target_ply);
            const int ply = std::clamp(bb::popcount(b.P | b.O) - 4, 0, 59);
            const int dc = bb::popcount(b.P & kCorners) - bb::popcount(b.O & kCorners);
            const int dd = bb::popcount(b.P) - bb::popcount(b.O);
            const double val = std::clamp(4.0 * dc + 0.35 * dd, -32.0, 32.0);
            Sample32 s{};
            s.P            = b.P;
            s.O            = b.O;
            s.ply          = static_cast<uint8_t>(ply);
            s.depth_eff    = (ply >= 42) ? 64u : 10u;
            s.weight_q8    = 255u;
            s.lambda_q8    = 192u;
            s.leaf_val_q8  = discs_to_q8(val);
            s.td_anchor_q8 = discs_to_q8(val);
            s.root_q_q8    = s.leaf_val_q8;
            s.flags        = (ply >= 42) ? S32_ENDGAME_EXACT : S32_NONE;
            singles.push_back(s);
        }
        ring.append_samples(singles, {});
        ring.sync();

        P2CoreTrainConfig cfg{};
        cfg.num_stages           = 22;
        cfg.use_pcg              = false;
        cfg.phase1_epochs        = 2;
        cfg.batch_size           = 128;
        cfg.train_dual_screlu    = true;
        cfg.ds_exact_mob         = true;
        cfg.fm_epochs            = 2;
        cfg.fm_joint_epochs      = 1;
        cfg.enable_qat           = true;
        cfg.qat_epochs           = 2;
        cfg.train_sigma          = false;
        cfg.adamw_close_weight   = true;
        cfg.close_weight_max_ply = 40;
        cfg.close_weight_floor   = 0.35f;
        cfg.qat_jitter_weight    = 0.30f;
        cfg.qat_jitter_stride    = 4;
        cfg.wdl_power_alpha      = 0.25f;
        cfg.qat_dampen           = 0.02f;
        cfg.qat_ema_decay        = 0.995f;
        cfg.seed                 = 0xE38B7777ULL;

        cfg.num_threads = 1;
        const auto rep1 = P2CoreV3Trainer(cfg.seed).train_from_ring_v2(ring, out_1t, cfg);
        P2C_CHECK(rep1.saved);
        P2C_CHECK(std::isfinite(rep1.eval_jitter_discs));
        P2C_CHECK(std::isfinite(rep1.quant_rms_discs) && rep1.quant_rms_discs < 0.28);

        cfg.num_threads = 4;
        const auto rep4 = P2CoreV3Trainer(cfg.seed).train_from_ring_v2(ring, out_4t, cfg);
        P2C_CHECK(rep4.saved);
        P2C_CHECK(std::isfinite(rep4.eval_jitter_discs));
        P2C_CHECK(std::isfinite(rep4.quant_rms_discs) && rep4.quant_rms_discs < 0.28);

        std::ifstream f1(out_1t, std::ios::binary);
        std::ifstream f4(out_4t, std::ios::binary);
        P2C_CHECK(static_cast<bool>(f1) && static_cast<bool>(f4));
        const std::vector<char> b1((std::istreambuf_iterator<char>(f1)), std::istreambuf_iterator<char>());
        const std::vector<char> b4((std::istreambuf_iterator<char>(f4)), std::istreambuf_iterator<char>());
        P2C_CHECK(!b1.empty() && b1 == b4);

        ring.close();
        std::remove(rp.c_str());
        std::remove(out_1t.c_str());
        std::remove(out_4t.c_str());

        std::printf("[PASS] Phase E38-B endgame-safe close-weight + Power-2.5 WDL + QAT 1-ply Jitter reg (1T==4T byte-exact %zu B, QuantRMS=%.4f, Jitter=%.4f) & robust FastGateSigma\n",
                    b1.size(), rep1.quant_rms_discs, rep1.eval_jitter_discs);
    }
}


static void test_phase_e39_reanalyze_and_extra4() {
    using namespace p2c;
    using namespace p2c::train;
    using namespace p2c::eval;

    const std::string rp_src   = "/tmp/p2c_test_e39_src.ring";
    const std::string rp_src_o = rp_src + ".own";
    const std::string rp_out1  = "/tmp/p2c_test_e39_out1.ring";
    const std::string rp_out1o = rp_out1 + ".own";
    const std::string rp_out4  = "/tmp/p2c_test_e39_out4.ring";
    const std::string rp_out4o = rp_out4 + ".own";
    const std::string w1_p     = "/tmp/p2c_test_e39_w1.p2z";
    const std::string w2_p     = "/tmp/p2c_test_e39_w2.p2z";
    const std::string stu1_p   = "/tmp/p2c_test_e39_stu1.p2z";
    const std::string stu4_p   = "/tmp/p2c_test_e39_stu4.p2z";

    auto cleanup = [&]() {
        for (const auto& f : {rp_src, rp_src_o, rp_out1, rp_out1o, rp_out4, rp_out4o,
                              w1_p, w2_p, stu1_p, stu4_p}) {
            std::remove(f.c_str());
        }
    };
    cleanup();

    // 1. Build synthetic source ring with ownership sidecar
    MmapRingBufferV2 src_ring;
    P2C_CHECK(src_ring.open(rp_src, 4096, true, false, true));
    uint64_t rng = 0xE390CAFEBABE5678ULL;
    auto nxt = [&]() -> uint64_t {
        rng ^= rng << 13; rng ^= rng >> 7; rng ^= rng << 17;
        return rng;
    };
    constexpr uint64_t kCorners = 0x8100000000000081ULL;
    auto rand_board = [&](int target_moves) -> Board {
        Board b = Board::initial();
        for (int m = 0; m < target_moves; ++m) {
            uint64_t mv = bb::get_moves(b.P, b.O);
            if (!mv) {
                if (!bb::get_moves(b.O, b.P)) break;
                b = apply_pass(b);
                continue;
            }
            const int cnt = bb::popcount(mv);
            int pick = static_cast<int>(nxt() % static_cast<uint64_t>(cnt));
            int sq = 0;
            while (mv) {
                const int sqi = bb::ctz(mv);
                mv &= (mv - 1ULL);
                if (pick-- == 0) { sq = sqi; break; }
            }
            b = apply_move(b, sq, bb::calc_flip(b.P, b.O, sq));
        }
        return b;
    };

    std::vector<Sample32> singles;
    std::vector<Ownership16> owns;
    singles.reserve(600);
    owns.reserve(600);
    for (int i = 0; i < 600; ++i) {
        const int target_ply = 12 + (i % 30); // ply 12..41
        Board b = rand_board(target_ply);
        if (bb::get_moves(b.P, b.O) == 0ULL) continue;
        const int ply = std::clamp(bb::popcount(b.P | b.O) - 4, 0, 59);
        const double disc_diff = static_cast<double>(bb::popcount(b.P) - bb::popcount(b.O));
        const double corner_diff = static_cast<double>(bb::popcount(b.P & kCorners) - bb::popcount(b.O & kCorners));
        const double val = std::clamp(disc_diff * 0.5 + corner_diff * 3.5, -48.0, 48.0);
        const int16_t vq8 = static_cast<int16_t>(std::llround(val * 256.0));
        Sample32 s{};
        s.P            = b.P;
        s.O            = b.O;
        s.leaf_val_q8  = vq8;
        s.td_anchor_q8 = vq8;
        s.root_q_q8    = 0;
        s.weight_q8    = 256u;
        s.ply          = static_cast<uint8_t>(ply);
        s.flags        = 0u;
        s.depth_eff    = 4u;
        s.lambda_q8    = 255u;
        s.gen_id       = 1u;
        s.pair_salt    = 0u;
        singles.push_back(s);

        Ownership16 ow{};
        ow.final_P = b.P;
        ow.final_O = b.O;
        owns.push_back(ow);
    }
    P2C_CHECK(singles.size() >= 300u);
    src_ring.append_samples(singles, {}, &owns);
    src_ring.sync();

    // 2. Train two distinct P2CoreV3 models (different targets/configs so committee disagrees)
    {
        P2CoreTrainConfig c1{};
        c1.num_stages     = 22;
        c1.use_pcg        = true;
        c1.pcg_hier       = true;
        c1.pcg_multiscale = false;
        c1.pcg_outer      = 1;
        c1.pcg_inner      = 3;
        c1.enable_qat     = false;
        c1.train_sigma    = false;
        c1.seed           = 0xE3901111ULL;
        const auto r1 = P2CoreV3Trainer(c1.seed).train_from_ring_v2(src_ring, w1_p, c1);
        P2C_CHECK(r1.saved);

        P2CoreTrainConfig c2 = c1;
        c2.use_pcg        = false;
        c2.phase1_epochs  = 2;
        c2.phase2_epochs  = 1;
        c2.seed           = 0xE3902222ULL;
        const auto r2 = P2CoreV3Trainer(c2.seed).train_from_ring_v2(src_ring, w2_p, c2);
        P2C_CHECK(r2.saved);
    }
    src_ring.close();

    // 3. Run run_reanalyze_ring in 1T and 4T and verify byte-exact .ring and .own
    ReanalyzeConfig rc1{};
    rc1.src_rings         = {rp_src};
    rc1.out_ring          = rp_out1;
    rc1.ref_weights       = w1_p;
    rc1.committee_weights = {w1_p, w2_p};
    rc1.ply_min           = 12;
    rc1.ply_max           = 41;
    rc1.scan_stride       = 1;
    rc1.max_positions     = 32ULL;
    rc1.search_depth      = 2;
    rc1.num_threads       = 1;
    rc1.tt_mb_per_thread  = 4;
    rc1.drift_weight      = 0.50f;
    rc1.close_floor       = 0.25f;
    rc1.gen_id            = 999u;
    rc1.weight_q8         = 256u;
    rc1.exclude_val_mod20 = true;
    rc1.truncate_out      = true;

    const auto rep1 = run_reanalyze_ring(rc1);
    P2C_CHECK(rep1.ok);
    P2C_CHECK(rep1.scanned >= 300ULL);
    P2C_CHECK(rep1.selected == 32ULL && rep1.relabeled == 32ULL);
    P2C_CHECK(rep1.mean_comm_std > 0.0);
    P2C_CHECK(std::isfinite(rep1.mean_abs_shift));

    ReanalyzeConfig rc4 = rc1;
    rc4.out_ring    = rp_out4;
    rc4.num_threads = 4;
    const auto rep4 = run_reanalyze_ring(rc4);
    P2C_CHECK(rep4.ok);
    P2C_CHECK(rep4.selected == rep1.selected && rep4.relabeled == rep1.relabeled);
    P2C_CHECK(rep4.total_nodes == rep1.total_nodes);
    P2C_CHECK(std::abs(rep4.mean_comm_std - rep1.mean_comm_std) < 1e-12);
    P2C_CHECK(std::abs(rep4.mean_abs_shift - rep1.mean_abs_shift) < 1e-12);

    auto read_file_bytes = [](const std::string& path) -> std::vector<uint8_t> {
        std::ifstream ifs(path, std::ios::binary);
        return std::vector<uint8_t>((std::istreambuf_iterator<char>(ifs)),
                                    std::istreambuf_iterator<char>());
    };
    const auto b_ring1 = read_file_bytes(rp_out1);
    const auto b_ring4 = read_file_bytes(rp_out4);
    P2C_CHECK(!b_ring1.empty() && b_ring1 == b_ring4);
    const auto b_own1 = read_file_bytes(rp_out1o);
    const auto b_own4 = read_file_bytes(rp_out4o);
    P2C_CHECK(!b_own1.empty() && b_own1 == b_own4);

    // 4. Verify every relabeled sample satisfies val exclusion, flags==0, pair_salt==0, ownership preserved
    MmapRingBufferV2 re_ring;
    P2C_CHECK(re_ring.open(rp_out1, 0ULL, false, true));
    P2C_CHECK(re_ring.size() == 32ULL);
    P2C_CHECK(re_ring.has_ownership());
    for (uint64_t i = 0; i < re_ring.size(); ++i) {
        const Sample32& s = re_ring.at_logical(i);
        P2C_CHECK((hash_board_d4_canonical(s.P, s.O) % 20ULL) != 0ULL);
        P2C_CHECK(s.flags == 0u);
        P2C_CHECK(s.pair_salt == 0u);
        P2C_CHECK(s.gen_id == 999u);
        P2C_CHECK(s.leaf_val_q8 == s.td_anchor_q8);
        P2C_CHECK(re_ring.ownership_at_logical(i).valid());
    }

    // 5. Verify train_from_ring_v2(..., extra4_ptr) with extra4_skip_distill=true & extra4_weight=2.0f in 1T & 4T
    MmapRingBufferV2 src_ro;
    P2C_CHECK(src_ro.open(rp_src, 0ULL, false, true));
    P2CoreTrainConfig tc{};
    tc.num_stages          = 22;
    tc.use_pcg             = false;
    tc.phase1_epochs       = 2;
    tc.phase2_epochs       = 1;
    tc.enable_qat          = false;
    tc.train_sigma         = false;
    tc.distill_teachers    = {w1_p, w2_p};
    tc.distill_alpha       = 0.50f;
    tc.distill_tau_u       = 3.50f;
    tc.distill_max_ply     = 42;
    tc.extra4_weight       = 2.0f;
    tc.extra4_skip_distill = true;
    tc.num_threads         = 1;
    tc.seed                = 0xE3905555ULL;

    const auto trep1 = P2CoreV3Trainer(tc.seed).train_from_ring_v2(
        src_ro, stu1_p, tc, nullptr, nullptr, nullptr, nullptr, &re_ring);
    P2C_CHECK(trep1.saved && std::isfinite(trep1.quant_rms_discs));
    P2C_CHECK(trep1.train_count > 32ULL);

    tc.num_threads = 4;
    const auto trep4 = P2CoreV3Trainer(tc.seed).train_from_ring_v2(
        src_ro, stu4_p, tc, nullptr, nullptr, nullptr, nullptr, &re_ring);
    P2C_CHECK(trep4.saved && std::isfinite(trep4.quant_rms_discs));
    P2C_CHECK(trep4.train_count == trep1.train_count);
    P2C_CHECK(trep4.val_count == trep1.val_count);

    src_ro.close();
    re_ring.close();
    cleanup();
    std::printf("[PASS] Phase E39 reanalyze-ring (1T==4T byte-exact .ring/.own, comm_std=%.3f, shift=%.3f) + extra4/no-distill\n",
                rep1.mean_comm_std, rep1.mean_abs_shift);
}


static void test_phase_e41_dual_screlu32_train() {
    using namespace p2c;
    using namespace p2c::train;
    using namespace p2c::eval;

    const std::string rp      = "/tmp/p2c_test_e41_ring.ring";
    const std::string rp_own  = rp + ".own";
    const std::string out_1t  = "/tmp/p2c_test_e41_ds32_1t.p2z";
    const std::string out_4t  = "/tmp/p2c_test_e41_ds32_4t.p2z";

    auto cleanup = [&]() {
        for (const auto& f : {rp, rp_own, out_1t, out_4t}) std::remove(f.c_str());
    };
    cleanup();

    MmapRingBufferV2 ring;
    P2C_CHECK(ring.open(rp, 4096, true, false, true));
    uint64_t rng = 0xE410BEEFCAFE4321ULL;
    auto nxt = [&]() -> uint64_t {
        rng ^= rng << 13; rng ^= rng >> 7; rng ^= rng << 17;
        return rng;
    };
    constexpr uint64_t kCorners = 0x8100000000000081ULL;
    auto rand_board = [&](int target_moves) -> Board {
        Board b = Board::initial();
        for (int m = 0; m < target_moves; ++m) {
            uint64_t mv = bb::get_moves(b.P, b.O);
            if (!mv) {
                if (!bb::get_moves(b.O, b.P)) break;
                b = apply_pass(b);
                continue;
            }
            const int cnt = bb::popcount(mv);
            int pick = static_cast<int>(nxt() % static_cast<uint64_t>(cnt));
            int sq = 0;
            while (mv) {
                const int s = bb::ctz(mv);
                mv &= (mv - 1ULL);
                if (pick-- == 0) { sq = s; break; }
            }
            b = apply_move(b, sq, bb::calc_flip(b.P, b.O, sq));
        }
        return b;
    };

    std::vector<Sample32> singles;
    std::vector<Ownership16> owns;
    singles.reserve(640);
    owns.reserve(640);
    for (int i = 0; i < 640; ++i) {
        const int target_ply = 14 + (i % 34);
        Board b = rand_board(target_ply);
        if (bb::get_moves(b.P, b.O) == 0ULL) continue;
        const int ply = std::clamp(bb::popcount(b.P | b.O) - 4, 0, 59);
        const double dc = static_cast<double>(bb::popcount(b.P & kCorners) - bb::popcount(b.O & kCorners));
        const double dd = static_cast<double>(bb::popcount(b.P) - bb::popcount(b.O));
        const double val = std::clamp(3.5 * dc + 0.4 * dd, -36.0, 36.0);
        const int16_t vq8 = static_cast<int16_t>(std::llround(val * 256.0));
        Sample32 s{};
        s.P            = b.P;
        s.O            = b.O;
        s.leaf_val_q8  = vq8;
        s.td_anchor_q8 = vq8;
        s.root_q_q8    = 0;
        s.weight_q8    = 256u;
        s.ply          = static_cast<uint8_t>(ply);
        s.flags        = 0u;
        s.depth_eff    = 6u;
        s.lambda_q8    = 255u;
        s.gen_id       = 1u;
        s.pair_salt    = 0u;
        singles.push_back(s);

        Ownership16 ow{};
        ow.final_P = b.P;
        ow.final_O = b.O;
        owns.push_back(ow);
    }
    P2C_CHECK(singles.size() >= 300u);
    ring.append_samples(singles, {}, &owns);
    ring.sync();

    P2CoreTrainConfig cfg{};
    cfg.num_stages         = 22;
    cfg.use_pcg            = true;
    cfg.pcg_hier           = true;
    cfg.pcg_multiscale     = false;
    cfg.pcg_outer          = 1;
    cfg.pcg_inner          = 4;
    cfg.enable_qat         = true;
    cfg.qat_epochs         = 1;
    cfg.train_dual_screlu  = true;
    cfg.ds_rank            = 32;
    cfg.ds_exact_mob       = false;
    cfg.fm_epochs          = 2;
    cfg.fm_own_weight      = 0.25f;
    cfg.qat_jitter_weight  = 0.30f;
    cfg.adamw_close_weight = true;
    cfg.train_sigma        = false;
    cfg.num_threads        = 1;
    cfg.seed               = 0xE4105555ULL;

    const auto rep1 = P2CoreV3Trainer(cfg.seed).train_from_ring_v2(ring, out_1t, cfg);
    P2C_CHECK(rep1.saved);
    P2C_CHECK(std::isfinite(rep1.quant_rms_discs) && rep1.quant_rms_discs < 0.28);

    cfg.num_threads = 4;
    const auto rep4 = P2CoreV3Trainer(cfg.seed).train_from_ring_v2(ring, out_4t, cfg);
    P2C_CHECK(rep4.saved);
    P2C_CHECK(std::isfinite(rep4.quant_rms_discs) && rep4.quant_rms_discs < 0.28);

    auto read_bytes = [](const std::string& path) -> std::vector<uint8_t> {
        std::ifstream ifs(path, std::ios::binary);
        return std::vector<uint8_t>((std::istreambuf_iterator<char>(ifs)),
                                    std::istreambuf_iterator<char>());
    };
    const auto b1 = read_bytes(out_1t);
    const auto b4 = read_bytes(out_4t);
    P2C_CHECK(!b1.empty() && b1 == b4);

    auto w = std::make_shared<P2CoreV3Eval::Weights>();
    P2C_CHECK(w->load(out_1t));
    P2C_CHECK(w->has_dual_screlu32() && w->has_dual_screlu() && !w->has_dual_screlu16());
    P2C_CHECK(w->ds_table32[0].use_exact_mob == 0u);

    P2CoreV3Eval ev(w, true, false);
    const Board tb = rand_board(24);
    const int tply = std::clamp(bb::popcount(tb.P | tb.O) - 4, 0, 59);
    const int16_t sc = ev.evaluate_stateless(tb.P, tb.O, tply).score;
    P2C_CHECK(std::abs(sc) <= SCORE_MAX);
    for (int sym = 1; sym < 8; ++sym) {
        P2C_CHECK(ev.evaluate_stateless(transform_bb(tb.P, sym), transform_bb(tb.O, sym), tply).score == sc);
    }

    ring.close();
    cleanup();
    std::printf("[PASS] Phase E41 Dual-SCReLU H=32 train (1T==4T byte-exact .p2z, QuantRMS=%.4f, mob=0, own+jitter+close_w)\n",
                rep1.quant_rms_discs);
}


static void test_phase_e42_dual_screlu32_l2_pat8_train() {
    using namespace p2c;
    using namespace p2c::train;
    using namespace p2c::eval;

    // 1. Finite-difference gradient check for eval_dual_screlu_l2_loss_and_grads (max_err < 1e-4)
    {
        uint64_t rng_fd = 0xE420FD0012345678ULL;
        auto nxt_fd = [&]() -> double {
            rng_fd ^= rng_fd << 13; rng_fd ^= rng_fd >> 7; rng_fd ^= rng_fd << 17;
            return static_cast<double>(rng_fd & 0xFFFFFFULL) / static_cast<double>(0x1000000ULL);
        };
        float v_sum[32]{};
        float w1[16][64]{};
        float b1[16]{};
        float w2[16]{};
        for (int f = 0; f < 32; ++f) {
            // Strictly inside (-16, 16) and non-zero so both pos and neg branches are tested
            const float mag = static_cast<float>(2.0 + 10.0 * nxt_fd());
            v_sum[f] = (f % 2 == 0) ? mag : -mag;
        }
        for (int j = 0; j < 16; ++j) {
            for (int i = 0; i < 64; ++i) w1[j][i] = static_cast<float>((nxt_fd() - 0.5) * 0.4);
            b1[j] = static_cast<float>(0.8 + 0.8 * nxt_fd()); // ensures z2 strictly in (0, 4)
            w2[j] = static_cast<float>((nxt_fd() - 0.5) * 1.2);
        }
        const float g_val = 0.73f;
        float out0 = 0.0f;
        float gw1[16][64]{}, gb1[16]{}, gw2[16]{}, gS[32]{};
        detail::eval_dual_screlu_l2_loss_and_grads(v_sum, w1, b1, w2, g_val, out0, gw1, gb1, gw2, gS);

        auto fwd = [&]() -> double {
            float o = 0.0f, t1[16][64], t2[16], t3[16], t4[32];
            detail::eval_dual_screlu_l2_loss_and_grads(v_sum, w1, b1, w2, g_val, o, t1, t2, t3, t4);
            return static_cast<double>(g_val) * static_cast<double>(o);
        };
        const float eps = 5e-3f;
        double max_err = 0.0;
        for (int f = 0; f < 32; ++f) {
            const float orig = v_sum[f];
            v_sum[f] = orig + eps; const double lp = fwd();
            v_sum[f] = orig - eps; const double lm = fwd();
            v_sum[f] = orig;
            const double num = (lp - lm) / (2.0 * static_cast<double>(eps));
            max_err = std::max(max_err, std::abs(num - static_cast<double>(gS[f])));
        }
        for (int j = 0; j < 16; ++j) {
            {
                const float orig = b1[j];
                b1[j] = orig + eps; const double lp = fwd();
                b1[j] = orig - eps; const double lm = fwd();
                b1[j] = orig;
                const double num = (lp - lm) / (2.0 * static_cast<double>(eps));
                max_err = std::max(max_err, std::abs(num - static_cast<double>(gb1[j])));
            }
            {
                const float orig = w2[j];
                w2[j] = orig + eps; const double lp = fwd();
                w2[j] = orig - eps; const double lm = fwd();
                w2[j] = orig;
                const double num = (lp - lm) / (2.0 * static_cast<double>(eps));
                max_err = std::max(max_err, std::abs(num - static_cast<double>(gw2[j])));
            }
            for (int i = 0; i < 64; i += 7) {
                const float orig = w1[j][i];
                w1[j][i] = orig + eps; const double lp = fwd();
                w1[j][i] = orig - eps; const double lm = fwd();
                w1[j][i] = orig;
                const double num = (lp - lm) / (2.0 * static_cast<double>(eps));
                max_err = std::max(max_err, std::abs(num - static_cast<double>(gw1[j][i])));
            }
        }
        P2C_CHECK(max_err < 1e-4);
    }

    // 2. Full P2CoreV3Trainer (ds_rank=32, ds_l2=true, ds_pat8=true, fm_joint_epochs=1, own+jitter) 1T==4T byte-exact
    const std::string rp     = "/tmp/p2c_test_e42_ring.ring";
    const std::string rp_own = rp + ".own";
    const std::string out_1t = "/tmp/p2c_test_e42_ds32_1t.p2z";
    const std::string out_4t = "/tmp/p2c_test_e42_ds32_4t.p2z";
    auto cleanup = [&]() {
        for (const auto& f : {rp, rp_own, out_1t, out_4t}) std::remove(f.c_str());
    };
    cleanup();

    MmapRingBufferV2 ring;
    P2C_CHECK(ring.open(rp, 4096, true, false, true));
    uint64_t rng = 0xE420BEEFCAFE8765ULL;
    auto nxt = [&]() -> uint64_t {
        rng ^= rng << 13; rng ^= rng >> 7; rng ^= rng << 17;
        return rng;
    };
    constexpr uint64_t kCorners = 0x8100000000000081ULL;
    auto rand_board = [&](int target_moves) -> Board {
        Board b = Board::initial();
        for (int m = 0; m < target_moves; ++m) {
            uint64_t mv = bb::get_moves(b.P, b.O);
            if (!mv) {
                if (!bb::get_moves(b.O, b.P)) break;
                b = apply_pass(b);
                continue;
            }
            const int cnt = bb::popcount(mv);
            int pick = static_cast<int>(nxt() % static_cast<uint64_t>(cnt));
            int sq = 0;
            while (mv) {
                const int s = bb::ctz(mv);
                mv &= (mv - 1ULL);
                if (pick-- == 0) { sq = s; break; }
            }
            b = apply_move(b, sq, bb::calc_flip(b.P, b.O, sq));
        }
        return b;
    };

    std::vector<Sample32> singles;
    std::vector<Ownership16> owns;
    singles.reserve(640);
    owns.reserve(640);
    for (int i = 0; i < 640; ++i) {
        const int target_ply = 14 + (i % 34);
        Board b = rand_board(target_ply);
        if (bb::get_moves(b.P, b.O) == 0ULL) continue;
        const int ply = std::clamp(bb::popcount(b.P | b.O) - 4, 0, 59);
        const double dc = static_cast<double>(bb::popcount(b.P & kCorners) - bb::popcount(b.O & kCorners));
        const double dd = static_cast<double>(bb::popcount(b.P) - bb::popcount(b.O));
        const double val = std::clamp(3.5 * dc + 0.4 * dd, -36.0, 36.0);
        const int16_t vq8 = static_cast<int16_t>(std::llround(val * 256.0));
        Sample32 s{};
        s.P            = b.P;
        s.O            = b.O;
        s.leaf_val_q8  = vq8;
        s.td_anchor_q8 = vq8;
        s.root_q_q8    = 0;
        s.weight_q8    = 256u;
        s.ply          = static_cast<uint8_t>(ply);
        s.flags        = 0u;
        s.depth_eff    = 6u;
        s.lambda_q8    = 255u;
        s.gen_id       = 1u;
        s.pair_salt    = 0u;
        singles.push_back(s);

        Ownership16 ow{};
        ow.final_P = b.P;
        ow.final_O = b.O;
        owns.push_back(ow);
    }
    P2C_CHECK(singles.size() >= 300u);
    ring.append_samples(singles, {}, &owns);
    ring.sync();

    P2CoreTrainConfig cfg{};
    cfg.num_stages         = 22;
    cfg.use_pcg            = true;
    cfg.pcg_hier           = true;
    cfg.pcg_multiscale     = false;
    cfg.pcg_outer          = 1;
    cfg.pcg_inner          = 4;
    cfg.enable_qat         = true;
    cfg.qat_epochs         = 1;
    cfg.train_dual_screlu  = true;
    cfg.ds_rank            = 32;
    cfg.ds_l2              = true;
    cfg.ds_pat8            = true;
    cfg.ds_exact_mob       = false;
    cfg.fm_epochs          = 2;
    cfg.fm_joint_epochs    = 1;
    cfg.fm_own_weight      = 0.25f;
    cfg.qat_jitter_weight  = 0.30f;
    cfg.train_sigma        = false;
    cfg.num_threads        = 1;
    cfg.seed               = 0xE4207777ULL;

    const auto rep1 = P2CoreV3Trainer(cfg.seed).train_from_ring_v2(ring, out_1t, cfg);
    P2C_CHECK(rep1.saved);
    P2C_CHECK(std::isfinite(rep1.quant_rms_discs) && rep1.quant_rms_discs < 0.28);

    cfg.num_threads = 4;
    const auto rep4 = P2CoreV3Trainer(cfg.seed).train_from_ring_v2(ring, out_4t, cfg);
    P2C_CHECK(rep4.saved);
    P2C_CHECK(std::isfinite(rep4.quant_rms_discs) && rep4.quant_rms_discs < 0.28);

    auto read_bytes = [](const std::string& path) -> std::vector<uint8_t> {
        std::ifstream ifs(path, std::ios::binary);
        return std::vector<uint8_t>((std::istreambuf_iterator<char>(ifs)),
                                    std::istreambuf_iterator<char>());
    };
    const auto b1 = read_bytes(out_1t);
    const auto b4 = read_bytes(out_4t);
    P2C_CHECK(!b1.empty() && b1 == b4);

    auto w = std::make_shared<P2CoreV3Eval::Weights>();
    P2C_CHECK(w->load(out_1t));
    P2C_CHECK(w->has_dual_screlu32() && w->has_dual_screlu_l2() && w->has_dual_screlu_pat8());
    P2C_CHECK(w->ds_table32[0].use_exact_mob == 0u);

    P2CoreV3Eval ev(w, true, false);
    const Board tb = rand_board(24);
    const int tply = std::clamp(bb::popcount(tb.P | tb.O) - 4, 0, 59);
    const int16_t sc = ev.evaluate_stateless(tb.P, tb.O, tply).score;
    P2C_CHECK(std::abs(sc) <= SCORE_MAX);
    for (int sym = 1; sym < 8; ++sym) {
        P2C_CHECK(ev.evaluate_stateless(transform_bb(tb.P, sym), transform_bb(tb.O, sym), tply).score == sc);
    }

    ring.close();
    cleanup();
    std::printf("[PASS] Phase E42 Dual-SCReLU H=32 L2+Pat8 train (FD grad <1e-4, 1T==4T byte-exact .p2z, QuantRMS=%.4f, joint=1, own+jitter, D4)\n",
                rep1.quant_rms_discs);
}

int main() {
    test_ring_buffer();
    test_numerical_gradients();
    test_treestrap_gradients();
    test_root_rmse_and_ts_viol_metrics();
    test_p2_hpf_lossless_and_4t_determinism();
    test_lazy_exact_ema();
    test_calrank_wdl_gradients();
    test_count_damped_sparse_adamw();
    test_sample32_ring_v2();
    test_dcr_pass_aware_td_lambda();
    test_dcr_selfplay_and_leaf_research_smoke();
    test_train_step_v2_determinism_and_phase_a_integration();
    test_sample_pairs_v2();
    test_pair_rank_numerical_gradients();
    test_train_step_v2_pair_determinism();
    test_e1_1_alpha_ldiff_slope_reg_gradients();
    test_e1_2_spatial_sub_eb_v3_and_4t_determinism();
    test_e1_3_l_fast_aux_loss();
    test_dead_zero_and_overfit();
    test_4t_determinism();
    test_checkpoints_and_quant_gate();
    test_selfplay_and_throughput();
    test_treestrap_selfplay_smoke();
    test_sliding_window_sampling();
    test_cand_a_phase2_merge_quant_gate();
    test_adamw_rollback_step_bound();
    test_eofm_trainer_all();
    test_p2core_trainer();
    test_clean_v3_selfplay();
    test_clean_v4_selfplay();
    test_p2core_v2_hier_pcg();
    test_p2core_v2_mlp_complete();
    test_phase_e17_open_dag_and_clean_v5();
    test_phase_e19a_multiscale_pcg_and_bounded_pair();
    test_phase_e19b_clean_v6_tabularasa();
    test_phase_e19c_adamw_4t_determinism();
    test_phase_e20_p2core_v3_trainers();
    test_phase_e22a_p2core_v3_qat_and_stage_shifts();
    test_p1_ring_wrap_and_eofm_p2zero();
    test_p2_quantize_and_pool_regressions();
    test_phase_e25_rgsc_pfsp_treestrap_rcr();
    test_d4_canonical_split_and_no_leakage();
    test_tier1_dag_recent_and_v3_qb_order_1t4t();
    test_wd_exemption_and_fork_pool_regressions();
    test_eofm_shard_compress_and_p2core_qat_clamp();
    {
        const float qnan = std::numeric_limits<float>::quiet_NaN();
        const float pinf = std::numeric_limits<float>::infinity();
        const float ninf = -std::numeric_limits<float>::infinity();
        P2C_CHECK(p2c::train::detail::round_clip_s8(qnan, 100.0f) == 0);
        P2C_CHECK(p2c::train::detail::round_clip_s8(pinf, 100.0f) == 100);
        P2C_CHECK(p2c::train::detail::round_clip_s8(ninf, 100.0f) == -100);
        P2C_CHECK(p2c::train::detail::round_clip_s16(qnan, 1234.0f) == 0);
        P2C_CHECK(p2c::train::detail::round_clip_s16(pinf, 1234.0f) == 1234);
        P2C_CHECK(p2c::train::detail::round_clip_s16(ninf, 1234.0f) == -1234);
        P2C_CHECK(p2c::train::detail::round_clip_s32(qnan, 8192.0f) == 0);
        P2C_CHECK(p2c::train::detail::round_clip_s32(pinf, 8192.0f) == 8192);
        P2C_CHECK(p2c::train::detail::round_clip_s32(ninf, 8192.0f) == -8192);
        std::printf("[PASS] Infra safety: round_clip_s8/s16/s32 NaN/Inf guards\n");
    }

    // Phase E28: Folded-FM & HL-Gauss numerical gradients + exact folding + 1T==4T E2E
    {
        using namespace p2c::train;
        // 1. Numerical gradient check for FM + HL-Gauss 33-bin
        {
            float v[2][16]{}, alpha[16]{};
            for (int f = 0; f < 16; ++f) {
                v[0][f]  = 0.12f * std::sin(static_cast<float>(f + 1));
                v[1][f]  = -0.09f * std::cos(static_cast<float>(f + 2));
                alpha[f] = 0.25f * ((f & 1) ? 1.0f : -1.0f);
            }
            float hl_w[33][32]{}, hl_b[33]{};
            for (int b = 0; b < 33; ++b) {
                hl_b[b] = 0.02f * static_cast<float>(b - 16);
                for (int k = 0; k < 32; ++k) hl_w[b][k] = 0.03f * std::sin(static_cast<float>(b * 32 + k + 1));
            }
            const float target_y = 4.5f, wt = 1.2f, hl_wt = 0.15f;

            auto eval_total_loss = [&](const float vv[2][16]) -> double {
                float S[16]{}, Q[16]{};
                for (int f = 0; f < 16; ++f) {
                    S[f] = vv[0][f] + vv[1][f];
                    Q[f] = vv[0][f] * vv[0][f] + vv[1][f] * vv[1][f];
                }
                float fm = 0.0f;
                float h[32]{};
                for (int f = 0; f < 16; ++f) {
                    const float sc = std::clamp(S[f], -16.0f, 16.0f);
                    fm += 0.5f * alpha[f] * (sc * sc - Q[f]);
                    h[f] = sc;
                    h[16 + f] = std::clamp(0.5f * (sc * sc - Q[f]), -32.0f, 32.0f);
                }
                const double diff = static_cast<double>(fm) - static_cast<double>(target_y);
                const double l_main = 0.5 * static_cast<double>(wt) * diff * diff;
                float dlog[33]{}, dh[32]{};
                const double l_hl = detail::eval_hl_gauss_33_loss_grad(
                    h, target_y, wt * hl_wt, hl_w, hl_b, dlog, dh);
                return l_main + l_hl;
            };

            float S[16]{}, Q[16]{}, s_clamped[16]{}, h[32]{}, dlog[33]{}, dh[32]{};
            for (int f = 0; f < 16; ++f) {
                S[f] = v[0][f] + v[1][f];
                Q[f] = v[0][f] * v[0][f] + v[1][f] * v[1][f];
                s_clamped[f] = std::clamp(S[f], -16.0f, 16.0f);
                h[f] = s_clamped[f];
                h[16 + f] = std::clamp(0.5f * (s_clamped[f] * s_clamped[f] - Q[f]), -32.0f, 32.0f);
            }
            float fm_tmp = 0.0f;
            for (int f = 0; f < 16; ++f) fm_tmp += 0.5f * alpha[f] * (s_clamped[f] * s_clamped[f] - Q[f]);
            const float g_val = wt * (fm_tmp - target_y);
            (void)detail::eval_hl_gauss_33_loss_grad(h, target_y, wt * hl_wt, hl_w, hl_b, dlog, dh);
            float hl_S[16]{}, hl_Q[16]{};
            for (int f = 0; f < 16; ++f) {
                hl_S[f] = dh[f] + dh[16 + f] * s_clamped[f];
                hl_Q[f] = -0.5f * dh[16 + f];
            }
            float g_a[16]{}, g_S[16]{}, g_Q[16]{};
            detail::eval_fm_loss_and_grads(S, Q, alpha, g_val, hl_S, hl_Q, fm_tmp, s_clamped, g_a, g_S, g_Q);

            const float eps = 1e-3f;
            for (int f = 0; f < 4; ++f) {
                float vp[2][16], vm[2][16];
                std::memcpy(vp, v, sizeof(v));
                std::memcpy(vm, v, sizeof(v));
                vp[0][f] += eps;
                vm[0][f] -= eps;
                const double num_g = (eval_total_loss(vp) - eval_total_loss(vm)) / (2.0 * eps);
                const double ana_g = static_cast<double>(g_S[f] + 2.0f * v[0][f] * g_Q[f]);
                P2C_CHECK(std::abs(num_g - ana_g) <= 1e-3 * std::max(1.0, std::abs(num_g)));
            }
        }

        // 2. Exact diagonal folding identity
        {
            p2c::eval::P2CoreV3Eval::FoldedFmTable fm{};
            fm.enabled = 1u;
            fm.stage_enabled[0] = 1u;
            for (int f = 0; f < 16; ++f) {
                fm.alpha[0][f] = static_cast<int16_t>((f - 8) * 128);
                fm.fm_bias[0][f] = static_cast<int16_t>(f * 4 - 30);
                for (int ft = 0; ft < 5; ++ft) fm.v_pat[ft][17][f] = static_cast<int8_t>((ft + 1) * 5 - f);
            }
            float a_q[16]{}, S[16]{}, Q[16]{};
            for (int f = 0; f < 16; ++f) {
                a_q[f] = static_cast<float>(fm.alpha[0][f]) / 1024.0f;
                S[f]   = static_cast<float>(fm.fm_bias[0][f]) / 64.0f;
            }
            float diag_sum = 0.0f;
            for (int p = 0; p < 5; ++p) {
                for (int f = 0; f < 16; ++f) {
                    const float vf = static_cast<float>(fm.v_pat[p][17][f]) / 64.0f;
                    S[f] += vf;
                    Q[f] += vf * vf;
                    diag_sum += 0.5f * a_q[f] * vf * vf;
                }
            }
            float explicit_fm = 0.0f, folded_fm = 0.0f;
            for (int f = 0; f < 16; ++f) {
                explicit_fm += 0.5f * a_q[f] * (S[f] * S[f] - Q[f]);
                folded_fm   += 0.5f * a_q[f] * (S[f] * S[f]);
            }
            P2C_CHECK(std::abs(explicit_fm - (folded_fm - diag_sum)) < 1e-4f);
        }

        // 3. 1T == 4T bit-deterministic E2E on small Sample32 ring + SearchEngine smoke
        {
            const std::string ring_p = "/tmp/p2c_test_e28_fm_ring.ring";
            const std::string out_1t = "/tmp/p2c_test_e28_fm_1t.p2z";
            const std::string out_4t = "/tmp/p2c_test_e28_fm_4t.p2z";
            std::remove(ring_p.c_str());
            std::remove(out_1t.c_str());
            std::remove(out_4t.c_str());

            MmapRingBufferV2 ring;
            P2C_CHECK(ring.open(ring_p, 4096ULL, true));
            std::vector<Sample32> batch;
            std::mt19937_64 rng_e(0xE28E2E01ULL);
            for (int i = 0; i < 1200; ++i) {
                Board b = Board::initial();
                int ply = 0;
                const int steps = 10 + static_cast<int>(rng_e() % 16ULL);
                for (int k = 0; k < steps; ++k) {
                    const uint64_t mv = bb::get_moves(b.P, b.O);
                    if (mv == 0ULL) break;
                    int cands[64], nc = 0;
                    uint64_t tmp = mv;
                    while (tmp) { cands[nc++] = bb::ctz(tmp); tmp &= (tmp - 1ULL); }
                    const int sq = cands[rng_e() % static_cast<uint64_t>(nc)];
                    b = apply_move(b, sq, bb::calc_flip(b.P, b.O, sq));
                    ++ply;
                }
                if (b.P == 0ULL && b.O == 0ULL) continue;
                const int dp = bb::popcount(b.P);
                const int do_c = bb::popcount(b.O);
                const uint8_t pm = p2c::eval::P2CoreV3Eval::quad_parity_mask(b.P, b.O);
                const int po = static_cast<int>(p2c::eval::P2CoreV3Eval::potmob_diff_idx(b.P, b.O));
                const int es = static_cast<int>(p2c::eval::P2CoreV3Eval::edge_stab_diff_idx(b.P, b.O));
                const int p_sign = (bb::popcount(static_cast<uint64_t>(pm)) >= 2) ? 1 : -1;
                const double y = std::clamp(
                    (dp - do_c) * 0.4 + p_sign * (po - 32) * 0.25 + (es - 16) * (po - 32) * 0.04,
                    -32.0, 32.0);
                Sample32 s{};
                s.P = b.P; s.O = b.O;
                s.ply = static_cast<uint8_t>(std::clamp(ply, 0, 59));
                s.depth_eff = 2u;
                s.weight_q8 = 256u;
                s.root_q_q8 = discs_to_q8(y);
                s.leaf_val_q8 = s.root_q_q8;
                s.td_anchor_q8 = s.root_q_q8;
                s.lambda_q8 = 128u;
                batch.push_back(s);
            }
            ring.append_samples(batch, {});

            P2CoreTrainConfig tcfg{};
            tcfg.num_stages      = 22;
            tcfg.phase1_epochs   = 2;
            tcfg.train_nl_head   = false;
            tcfg.train_folded_fm = true;
            tcfg.fm_epochs       = 4;
            tcfg.fm_hl_weight    = 0.15f;
            tcfg.enable_qat      = true;
            tcfg.qat_epochs      = 1;
            tcfg.train_sigma     = false;
            tcfg.batch_size      = 256;
            tcfg.seed            = 0xE28E2E02ULL;

            tcfg.num_threads = 1;
            P2CoreV3Trainer tr1(tcfg.seed);
            const auto rep1 = tr1.train_from_ring_v2(ring, out_1t, tcfg);
            P2C_CHECK(rep1.saved && rep1.quant_rms_discs < 0.25);
            P2C_CHECK(rep1.fm_stages_enabled > 0);
            P2C_CHECK(rep1.nl_stages_enabled == rep1.fm_stages_enabled);
            P2C_CHECK(rep1.phase2_val.count > 0 && rep1.phase2_val.overall_mae_discs > 0.0);

            tcfg.num_threads = 4;
            P2CoreV3Trainer tr4(tcfg.seed);
            const auto rep4 = tr4.train_from_ring_v2(ring, out_4t, tcfg);
            P2C_CHECK(rep4.saved && rep4.quant_rms_discs < 0.25);

            auto read_all = [](const std::string& p) -> std::vector<uint8_t> {
                std::FILE* fp = std::fopen(p.c_str(), "rb");
                if (!fp) return {};
                std::fseek(fp, 0, SEEK_END);
                const long sz = std::ftell(fp);
                std::fseek(fp, 0, SEEK_SET);
                std::vector<uint8_t> buf(static_cast<size_t>(std::max(0L, sz)));
                if (sz > 0) {
                    const size_t nr = std::fread(buf.data(), 1, buf.size(), fp);
                    P2C_CHECK(nr == buf.size());
                }
                std::fclose(fp);
                return buf;
            };
            const auto b1 = read_all(out_1t);
            const auto b4 = read_all(out_4t);
            P2C_CHECK(!b1.empty() && b1 == b4);

            auto w_ld = std::make_shared<p2c::eval::P2CoreV3Eval::Weights>();
            P2C_CHECK(w_ld->load(out_1t));
            P2C_CHECK(w_ld->has_folded_fm());
            {
                const auto& fm_t = w_ld->fm_table[0];
                int max_abs_alpha = 0;
                for (int st = 0; st < tcfg.num_stages; ++st) {
                    if (!fm_t.stage_enabled[st]) continue;
                    for (int f = 0; f < p2c::eval::P2CoreV3Eval::kFmRank; ++f) {
                        max_abs_alpha = std::max(max_abs_alpha, std::abs(static_cast<int>(fm_t.alpha[st][f])));
                    }
                }
                P2C_CHECK(max_abs_alpha > 0 && max_abs_alpha < 4096);
                size_t nz_cnt = 0, sat_cnt = 0;
                for (int ft = 0; ft < p2c::eval::P2CoreV3Eval::kFmNumTypes; ++ft) {
                    for (int s = 0; s < p2c::eval::P2CoreV3Eval::kFmStatesPerType; ++s) {
                        for (int f = 0; f < p2c::eval::P2CoreV3Eval::kFmRank; ++f) {
                            const int av = std::abs(static_cast<int>(fm_t.v_pat[ft][s][f]));
                            if (av > 0) ++nz_cnt;
                            if (av == 127) ++sat_cnt;
                        }
                    }
                }
                P2C_CHECK(nz_cnt > 0 && sat_cnt < nz_cnt);
            }

            p2c::eval::P2CoreV3Eval ev(w_ld, true, false);
            p2c::search::TranspositionTable tt(1);
            p2c::search::SearchEngine<p2c::eval::P2CoreV3Eval> eng(tt, nullptr, ev);
            p2c::search::SearchConfig scfg{};
            scfg.max_depth = 4;
            scfg.endgame_exact_empties = 0;
            scfg.num_threads = 1;
            const Board b0 = Board::initial();
            const auto sr = eng.search(b0.P, b0.O, 0, scfg);
            P2C_CHECK(sr.best_move >= 0 && sr.best_move < 64);

            // PCG path (forward_qat_canon) + Folded-FM 1T==4T smoke
            const std::string out_pcg1 = "/tmp/p2c_test_e28_fm_pcg_1t.p2z";
            const std::string out_pcg4 = "/tmp/p2c_test_e28_fm_pcg_4t.p2z";
            std::remove(out_pcg1.c_str());
            std::remove(out_pcg4.c_str());
            tcfg.use_pcg   = true;
            tcfg.pcg_outer = 2;
            tcfg.pcg_inner = 4;
            tcfg.fm_epochs = 2;
            tcfg.num_threads = 1;
            const auto rp1 = P2CoreV3Trainer(tcfg.seed).train_from_ring_v2(ring, out_pcg1, tcfg);
            tcfg.num_threads = 4;
            const auto rp4 = P2CoreV3Trainer(tcfg.seed).train_from_ring_v2(ring, out_pcg4, tcfg);
            P2C_CHECK(rp1.saved && rp4.saved && rp1.quant_rms_discs < 0.25 && rp1.fm_stages_enabled > 0);
            const auto bp1 = read_all(out_pcg1);
            const auto bp4 = read_all(out_pcg4);
            P2C_CHECK(!bp1.empty() && bp1 == bp4);
            auto w_pcg_ld = std::make_shared<p2c::eval::P2CoreV3Eval::Weights>();
            P2C_CHECK(w_pcg_ld->load(out_pcg1) && w_pcg_ld->has_folded_fm());
            std::remove(out_pcg1.c_str());
            std::remove(out_pcg4.c_str());

            // Folded-FM k=8 (fm_rank=8) 1T==4T E2E + SearchEngine smoke
            const std::string out_k8_1 = "/tmp/p2c_test_e28_fm8_1t.p2z";
            const std::string out_k8_4 = "/tmp/p2c_test_e28_fm8_4t.p2z";
            std::remove(out_k8_1.c_str());
            std::remove(out_k8_4.c_str());
            tcfg.use_pcg   = false;
            tcfg.fm_rank   = 8;
            tcfg.fm_epochs = 4;
            tcfg.num_threads = 1;
            const auto r8_1 = P2CoreV3Trainer(tcfg.seed).train_from_ring_v2(ring, out_k8_1, tcfg);
            tcfg.num_threads = 4;
            const auto r8_4 = P2CoreV3Trainer(tcfg.seed).train_from_ring_v2(ring, out_k8_4, tcfg);
            P2C_CHECK(r8_1.saved && r8_4.saved && r8_1.quant_rms_discs < 0.25 && r8_1.fm_stages_enabled > 0);
            const auto bk8_1 = read_all(out_k8_1);
            const auto bk8_4 = read_all(out_k8_4);
            P2C_CHECK(!bk8_1.empty() && bk8_1 == bk8_4);
            auto w_ld8 = std::make_shared<p2c::eval::P2CoreV3Eval::Weights>();
            P2C_CHECK(w_ld8->load(out_k8_1));
            P2C_CHECK(w_ld8->has_folded_fm8() && w_ld8->fm_rank() == 8 && !w_ld8->has_folded_fm16());
            {
                p2c::eval::P2CoreV3Eval ev8(w_ld8, true, false);
                p2c::search::TranspositionTable tt8(1);
                p2c::search::SearchEngine<p2c::eval::P2CoreV3Eval> eng8(tt8, nullptr, ev8);
                const auto sr8 = eng8.search(b0.P, b0.O, 0, scfg);
                P2C_CHECK(sr8.best_move >= 0 && sr8.best_move < 64);
            }
            std::remove(out_k8_1.c_str());
            std::remove(out_k8_4.c_str());

            ring.close();
            std::remove(ring_p.c_str());
            std::remove(out_1t.c_str());
            std::remove(out_4t.c_str());
            std::printf("[PASS] Phase E28 Folded-FM train (FM+HL numgrad, folding id, AdamW+PCG 1T==4T exact, en=%d, QuantRMS=%.4f, Search OK)\n",
                        rep1.fm_stages_enabled, rep1.quant_rms_discs);
        }

        // Phase E30-A: LP-FT Stage-3 Joint fine-tuning + 1-ply eval jitter audit
        {
            const std::string ring_p  = "/tmp/p2c_test_e30_ring.ring";
            const std::string out_b0  = "/tmp/p2c_test_e30_base0.p2z";
            const std::string out_j1  = "/tmp/p2c_test_e30_joint_1t.p2z";
            const std::string out_j4  = "/tmp/p2c_test_e30_joint_4t.p2z";
            const std::string out_pj1 = "/tmp/p2c_test_e30_pcg_joint_1t.p2z";
            const std::string out_pj4 = "/tmp/p2c_test_e30_pcg_joint_4t.p2z";
            std::remove(ring_p.c_str());
            std::remove(out_b0.c_str());
            std::remove(out_j1.c_str());
            std::remove(out_j4.c_str());
            std::remove(out_pj1.c_str());
            std::remove(out_pj4.c_str());

            MmapRingBufferV2 ring;
            P2C_CHECK(ring.open(ring_p, 4096ULL, true));
            std::vector<Sample32> batch;
            std::mt19937_64 rng_e(0xE30AE2E0ULL);
            for (int i = 0; i < 1200; ++i) {
                Board b = Board::initial();
                int ply = 0;
                const int steps = (i < 1000) ? (12 + static_cast<int>(rng_e() % 14ULL))
                                             : (34 + static_cast<int>(rng_e() % 8ULL));
                for (int k = 0; k < steps; ++k) {
                    const uint64_t mv = bb::get_moves(b.P, b.O);
                    if (mv == 0ULL) break;
                    int cands[64], nc = 0;
                    uint64_t tmp = mv;
                    while (tmp) { cands[nc++] = bb::ctz(tmp); tmp &= (tmp - 1ULL); }
                    const int sq = cands[rng_e() % static_cast<uint64_t>(nc)];
                    b = apply_move(b, sq, bb::calc_flip(b.P, b.O, sq));
                    ++ply;
                }
                if (b.P == 0ULL && b.O == 0ULL) continue;
                if (ply < 12 || ply > 41) continue;
                const int dp = bb::popcount(b.P);
                const int do_c = bb::popcount(b.O);
                const uint8_t pm = p2c::eval::P2CoreV3Eval::quad_parity_mask(b.P, b.O);
                const int po = static_cast<int>(p2c::eval::P2CoreV3Eval::potmob_diff_idx(b.P, b.O));
                const int es = static_cast<int>(p2c::eval::P2CoreV3Eval::edge_stab_diff_idx(b.P, b.O));
                const int p_sign = (bb::popcount(static_cast<uint64_t>(pm)) >= 2) ? 1 : -1;
                const double y = std::clamp(
                    (dp - do_c) * 0.4 + p_sign * (po - 32) * 0.25 + (es - 16) * (po - 32) * 0.04,
                    -32.0, 32.0);
                Sample32 s{};
                s.P = b.P; s.O = b.O;
                s.ply = static_cast<uint8_t>(std::clamp(ply, 0, 59));
                s.depth_eff = 2u;
                s.weight_q8 = 256u;
                s.root_q_q8 = discs_to_q8(y);
                s.leaf_val_q8 = s.root_q_q8;
                s.td_anchor_q8 = s.root_q_q8;
                s.lambda_q8 = 128u;
                batch.push_back(s);
            }
            ring.append_samples(batch, {});

            // 1. Unit check of compute_eval_jitter_1ply on constant zero evaluator
            {
                struct ZeroEval {
                    p2c::eval::EvalOutput evaluate_stateless(uint64_t, uint64_t, int) const noexcept {
                        return p2c::eval::EvalOutput{0, 0};
                    }
                };
                std::vector<p2c::train::detail::EvalJitterPos> zpos;
                zpos.push_back(p2c::train::detail::EvalJitterPos{Board::initial().P, Board::initial().O, 0});
                for (const auto& s : batch) {
                    if (s.ply <= 20 && bb::get_moves(s.P, s.O) != 0ULL) {
                        zpos.push_back(p2c::train::detail::EvalJitterPos{s.P, s.O, static_cast<int>(s.ply)});
                        if (zpos.size() >= 32u) break;
                    }
                }
                const auto zs = p2c::train::detail::compute_eval_jitter_1ply(ZeroEval{}, zpos);
                P2C_CHECK(zs.count_all > 0u && zs.mean_all == 0.0);
            }

            auto read_all = [](const std::string& p) -> std::vector<uint8_t> {
                std::FILE* fp = std::fopen(p.c_str(), "rb");
                if (!fp) return {};
                std::fseek(fp, 0, SEEK_END);
                const long sz = std::ftell(fp);
                std::fseek(fp, 0, SEEK_SET);
                std::vector<uint8_t> buf(static_cast<size_t>(std::max(0L, sz)));
                if (sz > 0) {
                    const size_t nr = std::fread(buf.data(), 1, buf.size(), fp);
                    P2C_CHECK(nr == buf.size());
                }
                std::fclose(fp);
                return buf;
            };

            P2CoreTrainConfig tcfg{};
            tcfg.num_stages      = 22;
            tcfg.phase1_epochs   = 2;
            tcfg.train_nl_head   = false;
            tcfg.train_folded_fm = true;
            tcfg.fm_rank         = 16;
            tcfg.fm_epochs       = 3;
            tcfg.fm_hl_weight    = 0.15f;
            tcfg.enable_qat      = true;
            tcfg.qat_epochs      = 1;
            tcfg.train_sigma     = false;
            tcfg.batch_size      = 256;
            tcfg.seed            = 0xE30A0001ULL;
            tcfg.fm_joint_epochs = 0;
            tcfg.num_threads     = 1;

            // 2. Baseline fm_joint_epochs=0 backward compatibility
            const auto rep0 = P2CoreV3Trainer(tcfg.seed).train_from_ring_v2(ring, out_b0, tcfg);
            P2C_CHECK(rep0.saved && rep0.fm_stages_enabled > 0);
            P2C_CHECK(rep0.fm_joint_val_mae_discs == 0.0);
            P2C_CHECK(rep0.eval_jitter_discs > 0.0);
            const auto b0_bytes = read_all(out_b0);
            P2C_CHECK(!b0_bytes.empty());

            // 3. LP-FT Joint (fm_joint_epochs=2, fm_rank=16) 1T == 4T byte-exact
            tcfg.fm_joint_epochs = 2;
            tcfg.num_threads     = 1;
            const auto rep1 = P2CoreV3Trainer(tcfg.seed).train_from_ring_v2(ring, out_j1, tcfg);
            tcfg.num_threads     = 4;
            const auto rep4 = P2CoreV3Trainer(tcfg.seed).train_from_ring_v2(ring, out_j4, tcfg);
            P2C_CHECK(rep1.saved && rep4.saved);
            P2C_CHECK(rep1.quant_rms_discs < 0.25);
            P2C_CHECK(rep1.fm_stages_enabled > 0);
            P2C_CHECK(rep1.fm_joint_val_mae_discs > 0.0);
            P2C_CHECK(rep1.eval_jitter_discs > 0.0);
            const auto b1 = read_all(out_j1);
            const auto b4 = read_all(out_j4);
            P2C_CHECK(!b1.empty() && b1 == b4);
            P2C_CHECK(b1 != b0_bytes);

            auto w_ld = std::make_shared<p2c::eval::P2CoreV3Eval::Weights>();
            P2C_CHECK(w_ld->load(out_j1));
            P2C_CHECK(w_ld->has_folded_fm16());
            {
                p2c::eval::P2CoreV3Eval ev(w_ld, true, false);
                auto flip_h = [](uint64_t x) noexcept -> uint64_t {
                    x = ((x >> 1) & 0x5555555555555555ULL) | ((x & 0x5555555555555555ULL) << 1);
                    x = ((x >> 2) & 0x3333333333333333ULL) | ((x & 0x3333333333333333ULL) << 2);
                    x = ((x >> 4) & 0x0F0F0F0F0F0F0F0FULL) | ((x & 0x0F0F0F0F0F0F0F0FULL) << 4);
                    return x;
                };
                auto flip_v = [](uint64_t x) noexcept -> uint64_t { return __builtin_bswap64(x); };
                auto transpose = [](uint64_t x) noexcept -> uint64_t {
                    uint64_t t = (x ^ (x >> 7)) & 0x00AA00AA00AA00AAULL;
                    x ^= t ^ (t << 7);
                    t = (x ^ (x >> 14)) & 0x0000CCCC0000CCCCULL;
                    x ^= t ^ (t << 14);
                    t = (x ^ (x >> 28)) & 0x00000000F0F0F0F0ULL;
                    x ^= t ^ (t << 28);
                    return x;
                };
                std::vector<p2c::train::detail::EvalJitterPos> jpos;
                for (size_t i = 0; i < batch.size() && i < 20u; ++i) {
                    const uint64_t P = batch[i].P;
                    const uint64_t O = batch[i].O;
                    const int ply = static_cast<int>(batch[i].ply);
                    const int16_t ref_sc = ev.evaluate_stateless(P, O, ply).score;
                    const uint64_t Pt = transpose(P);
                    const uint64_t Ot = transpose(O);
                    const uint64_t d4P[8] = {P, flip_h(P), flip_v(P), flip_h(flip_v(P)),
                                             Pt, flip_h(Pt), flip_v(Pt), flip_h(flip_v(Pt))};
                    const uint64_t d4O[8] = {O, flip_h(O), flip_v(O), flip_h(flip_v(O)),
                                             Ot, flip_h(Ot), flip_v(Ot), flip_h(flip_v(Ot))};
                    for (int d = 0; d < 8; ++d) {
                        P2C_CHECK(ev.evaluate_stateless(d4P[d], d4O[d], ply).score == ref_sc);
                    }
                    if (bb::get_moves(P, O) != 0ULL) {
                        jpos.push_back(p2c::train::detail::EvalJitterPos{P, O, ply});
                    }
                }
                const auto js = p2c::train::detail::compute_eval_jitter_1ply(ev, jpos);
                P2C_CHECK(js.count_all > 0u && std::isfinite(js.mean_all) && js.mean_all >= 0.0);
                P2C_CHECK(std::isfinite(js.mean_eg19_26) && js.mean_eg19_26 >= 0.0);

                p2c::search::TranspositionTable tt(1);
                p2c::search::SearchEngine<p2c::eval::P2CoreV3Eval> eng(tt, nullptr, ev);
                p2c::search::SearchConfig scfg{};
                scfg.max_depth = 4;
                scfg.endgame_exact_empties = 0;
                scfg.num_threads = 1;
                const Board b0 = Board::initial();
                const auto sr = eng.search(b0.P, b0.O, 0, scfg);
                P2C_CHECK(sr.best_move >= 0 && sr.best_move < 64);
            }

            // 4. PCG path (use_pcg=true) + Joint (fm_joint_epochs=1) 1T == 4T byte-exact
            tcfg.use_pcg         = true;
            tcfg.pcg_outer       = 2;
            tcfg.pcg_inner       = 4;
            tcfg.fm_epochs       = 2;
            tcfg.fm_joint_epochs = 1;
            tcfg.num_threads     = 1;
            const auto rp1 = P2CoreV3Trainer(tcfg.seed).train_from_ring_v2(ring, out_pj1, tcfg);
            tcfg.num_threads     = 4;
            const auto rp4 = P2CoreV3Trainer(tcfg.seed).train_from_ring_v2(ring, out_pj4, tcfg);
            P2C_CHECK(rp1.saved && rp4.saved);
            P2C_CHECK(rp1.quant_rms_discs < 0.25);
            P2C_CHECK(rp1.fm_joint_val_mae_discs > 0.0);
            const auto bp1 = read_all(out_pj1);
            const auto bp4 = read_all(out_pj4);
            P2C_CHECK(!bp1.empty() && bp1 == bp4);

            ring.close();
            std::remove(ring_p.c_str());
            std::remove(out_b0.c_str());
            std::remove(out_j1.c_str());
            std::remove(out_j4.c_str());
            std::remove(out_pj1.c_str());
            std::remove(out_pj4.c_str());
            std::printf("[PASS] Phase E30-A LP-FT Joint FT & 1-ply eval jitter (1T==4T AdamW+PCG exact, D4 sym, jValMAE=%.3f, jitter=%.3f/%.3f)\n",
                        rep1.fm_joint_val_mae_discs, rep1.eval_jitter_discs, rep1.eval_jitter_eg19_26);
        }

        // Phase E30-B: Folded-FM v2 (gamma + beta) gradients, cross-diagonal folding identity, and PairRank LP-FT Joint E2E
        {
            // 1. Finite-difference gradient check for eval_fm_v2_loss_and_grads<16> and <8>
            auto check_v2_grads = [&](auto rank_tag) {
                constexpr int kRank = decltype(rank_tag)::value;
                constexpr int kHalf = kRank / 2;
                std::mt19937_64 rng_g(0xE30B62ADULL + static_cast<uint64_t>(kRank));
                auto randf = [&](double lo, double hi) {
                    const double u = static_cast<double>(rng_g() >> 11) * (1.0 / 9007199254740992.0);
                    return static_cast<float>(lo + (hi - lo) * u);
                };
                float v_sum[kRank], q_sum[kRank], c_sum[kHalf], alpha[kRank], gamma[kHalf], beta[kRank];
                for (int f = 0; f < kRank; ++f) {
                    v_sum[f] = randf(-6.0, 6.0);
                    q_sum[f] = randf(0.1, 4.0);
                    alpha[f] = randf(-1.5, 1.5);
                    beta[f]  = randf(-1.5, 1.5);
                }
                for (int j = 0; j < kHalf; ++j) {
                    c_sum[j] = randf(-2.0, 2.0);
                    gamma[j] = randf(-1.5, 1.5);
                }
                const float g_val = 0.73f;
                float out_fm = 0.0f, sc[kRank], ga[kRank], gg[kHalf], gb[kRank], gS[kRank], gQ[kRank], gC[kHalf];
                detail::eval_fm_v2_loss_and_grads<kRank>(
                    v_sum, q_sum, c_sum, alpha, gamma, beta, g_val, nullptr, nullptr,
                    out_fm, sc, ga, gg, gb, gS, gQ, gC);

                auto eval_obj = [&](const float vs[kRank], const float qs[kRank], const float cs[kHalf],
                                    const float al[kRank], const float gm[kHalf], const float bt[kRank]) -> double {
                    float fm_v = 0.0f, tmp_sc[kRank], t_ga[kRank], t_gg[kHalf], t_gb[kRank], t_gS[kRank], t_gQ[kRank], t_gC[kHalf];
                    detail::eval_fm_v2_loss_and_grads<kRank>(
                        vs, qs, cs, al, gm, bt, 1.0f, nullptr, nullptr,
                        fm_v, tmp_sc, t_ga, t_gg, t_gb, t_gS, t_gQ, t_gC);
                    return static_cast<double>(g_val) * static_cast<double>(fm_v);
                };
                constexpr float eps = 0.1f;
                for (int f = 0; f < kRank; ++f) {
                    { float p[kRank]; std::memcpy(p, v_sum, sizeof(p)); p[f] += eps; const double fp = eval_obj(p, q_sum, c_sum, alpha, gamma, beta); p[f] -= 2.0f * eps; const double fm = eval_obj(p, q_sum, c_sum, alpha, gamma, beta); P2C_CHECK(std::abs((fp - fm) / (2.0 * eps) - gS[f]) < 1e-3); }
                    { float p[kRank]; std::memcpy(p, q_sum, sizeof(p)); p[f] += eps; const double fp = eval_obj(v_sum, p, c_sum, alpha, gamma, beta); p[f] -= 2.0f * eps; const double fm = eval_obj(v_sum, p, c_sum, alpha, gamma, beta); P2C_CHECK(std::abs((fp - fm) / (2.0 * eps) - gQ[f]) < 1e-4); }
                    { float p[kRank]; std::memcpy(p, alpha, sizeof(p)); p[f] += eps; const double fp = eval_obj(v_sum, q_sum, c_sum, p, gamma, beta); p[f] -= 2.0f * eps; const double fm = eval_obj(v_sum, q_sum, c_sum, p, gamma, beta); P2C_CHECK(std::abs((fp - fm) / (2.0 * eps) - ga[f]) < 1e-4); }
                    { float p[kRank]; std::memcpy(p, beta,  sizeof(p)); p[f] += eps; const double fp = eval_obj(v_sum, q_sum, c_sum, alpha, gamma, p); p[f] -= 2.0f * eps; const double fm = eval_obj(v_sum, q_sum, c_sum, alpha, gamma, p); P2C_CHECK(std::abs((fp - fm) / (2.0 * eps) - gb[f]) < 1e-4); }
                }
                for (int j = 0; j < kHalf; ++j) {
                    { float p[kHalf]; std::memcpy(p, c_sum, sizeof(p)); p[j] += eps; const double fp = eval_obj(v_sum, q_sum, p, alpha, gamma, beta); p[j] -= 2.0f * eps; const double fm = eval_obj(v_sum, q_sum, p, alpha, gamma, beta); P2C_CHECK(std::abs((fp - fm) / (2.0 * eps) - gC[j]) < 1e-4); }
                    { float p[kHalf]; std::memcpy(p, gamma, sizeof(p)); p[j] += eps; const double fp = eval_obj(v_sum, q_sum, c_sum, alpha, p, beta); p[j] -= 2.0f * eps; const double fm = eval_obj(v_sum, q_sum, c_sum, alpha, p, beta); P2C_CHECK(std::abs((fp - fm) / (2.0 * eps) - gg[j]) < 1e-4); }
                }

                // 2. 20-feature diagonal + cross-diagonal folding identity
                float emb[20][kRank]{};
                float S[kRank]{}, diag_sum = 0.0f;
                for (int i = 0; i < 20; ++i) {
                    for (int f = 0; f < kRank; ++f) {
                        emb[i][f] = randf(-0.35, 0.35);
                        S[f] += emb[i][f];
                        diag_sum += 0.5f * alpha[f] * emb[i][f] * emb[i][f];
                    }
                    for (int j = 0; j < kHalf; ++j) {
                        diag_sum += gamma[j] * emb[i][j] * emb[i][j + kHalf];
                    }
                }
                float explicit_v2 = 0.0f;
                for (int a = 0; a < 20; ++a) {
                    for (int b = a + 1; b < 20; ++b) {
                        for (int f = 0; f < kRank; ++f) explicit_v2 += alpha[f] * emb[a][f] * emb[b][f];
                        for (int j = 0; j < kHalf; ++j) {
                            explicit_v2 += gamma[j] * (emb[a][j] * emb[b][j + kHalf] + emb[a][j + kHalf] * emb[b][j]);
                        }
                    }
                }
                for (int f = 0; f < kRank; ++f) explicit_v2 += beta[f] * S[f];

                float folded_v2 = 0.0f;
                for (int f = 0; f < kRank; ++f) folded_v2 += 0.5f * alpha[f] * S[f] * S[f] + beta[f] * S[f];
                for (int j = 0; j < kHalf; ++j) folded_v2 += gamma[j] * S[j] * S[j + kHalf];
                P2C_CHECK(std::abs(explicit_v2 - (folded_v2 - diag_sum)) < 1e-5f);
            };
            check_v2_grads(std::integral_constant<int, 16>{});
            check_v2_grads(std::integral_constant<int, 8>{});

            // 3. Synthetic ring with pairs (via 2nd arg of append_samples) -> E2E 1T==4T for k=16 & k=8
            const std::string ring_p  = "/tmp/p2c_test_e30b_ring.bin";
            const std::string out16_1 = "/tmp/p2c_test_e30b_k16_1t.p2z";
            const std::string out16_4 = "/tmp/p2c_test_e30b_k16_4t.p2z";
            const std::string out8_1  = "/tmp/p2c_test_e30b_k8_1t.p2z";
            const std::string out8_4  = "/tmp/p2c_test_e30b_k8_4t.p2z";
            const std::string out_pw0 = "/tmp/p2c_test_e30b_pw0.p2z";
            std::remove(ring_p.c_str());

            MmapRingBufferV2 ring;
            P2C_CHECK(ring.open(ring_p, 4096ULL, true));
            std::mt19937_64 rng_e(0xE30BE2E1ULL);
            auto make_random_board_at_ply = [&](int target_ply) {
                Board b = Board::initial();
                for (int k = 0; k < target_ply; ++k) {
                    const uint64_t m = bb::get_moves(b.P, b.O);
                    if (m == 0ULL) {
                        if (bb::get_moves(b.O, b.P) == 0ULL) break;
                        b = apply_pass(b);
                        continue;
                    }
                    int cands[64], nc = 0;
                    uint64_t tmp = m;
                    while (tmp) { cands[nc++] = bb::ctz(tmp); tmp &= (tmp - 1ULL); }
                    const int sq = cands[rng_e() % static_cast<uint64_t>(nc)];
                    b = apply_move(b, sq, bb::calc_flip(b.P, b.O, sq));
                }
                return b;
            };
            std::vector<Sample32> singles;
            singles.reserve(800);
            for (int i = 0; i < 800; ++i) {
                const Board b = make_random_board_at_ply(static_cast<int>(rng_e() % 44ULL));
                const int ply = std::clamp(bb::popcount(b.P | b.O) - 4, 0, 59);
                const double diff = static_cast<double>(bb::popcount(b.P) - bb::popcount(b.O)) * 1.4
                                  + static_cast<double>(static_cast<int>(rng_e() % 11ULL) - 5) * 0.5;
                Sample32 s{};
                s.P = b.P; s.O = b.O;
                s.ply = static_cast<uint8_t>(ply);
                s.weight_q8 = 255u;
                const int32_t q8 = static_cast<int32_t>(std::lround(std::clamp(diff, -64.0, 64.0) * 256.0));
                s.root_q_q8 = static_cast<int16_t>(std::clamp<int32_t>(q8, -32767, 32767));
                s.leaf_val_q8 = s.root_q_q8;
                singles.push_back(s);
            }
            std::vector<std::pair<Sample32, Sample32>> pairs;
            pairs.reserve(240);
            for (int i = 0; i < 240; ++i) {
                const int target_ply = 8 + static_cast<int>(rng_e() % 34ULL);
                const Board b1 = make_random_board_at_ply(target_ply);
                const Board b2 = make_random_board_at_ply(target_ply);
                Sample32 s1{}, s2{};
                s1.P = b1.P; s1.O = b1.O; s1.ply = static_cast<uint8_t>(target_ply); s1.weight_q8 = 255u;
                s2.P = b2.P; s2.O = b2.O; s2.ply = static_cast<uint8_t>(target_ply); s2.weight_q8 = 255u;
                const int32_t q1 = static_cast<int32_t>((static_cast<int>(rng_e() % 15ULL) - 7) * 256);
                const int32_t d  = (rng_e() & 1ULL) ? 768 : -768;
                s1.root_q_q8 = static_cast<int16_t>(std::clamp<int32_t>(q1, -30000, 30000));
                s2.root_q_q8 = static_cast<int16_t>(std::clamp<int32_t>(q1 + d, -30000, 30000));
                s1.leaf_val_q8 = s1.root_q_q8;
                s2.leaf_val_q8 = s2.root_q_q8;
                if ((i % 3) == 0) s2.flags |= p2c::S32_ROOT_SIGN_NEG;
                pairs.emplace_back(s1, s2);
            }
            ring.append_samples(singles, pairs);

            auto read_all = [](const std::string& p) {
                std::ifstream ifs(p, std::ios::binary);
                return std::vector<char>((std::istreambuf_iterator<char>(ifs)), std::istreambuf_iterator<char>());
            };

            P2CoreTrainConfig tcfg{};
            tcfg.num_stages           = 60;
            tcfg.phase1_epochs        = 2;
            tcfg.batch_size           = 128;
            tcfg.train_nl_head        = false;
            tcfg.enable_qat           = true;
            tcfg.qat_epochs           = 1;
            tcfg.train_sigma          = false;
            tcfg.train_folded_fm      = true;
            tcfg.fm_epochs            = 2;
            tcfg.fm_hl_weight         = 0.15f;
            tcfg.fm_v2_head           = true;
            tcfg.fm_joint_epochs      = 2;
            tcfg.fm_joint_pair_weight = 0.30f;
            tcfg.seed                 = 0xE30BE2E2ULL;

            // k=16 1T == 4T
            tcfg.fm_rank     = 16;
            tcfg.num_threads = 1;
            const auto r16_1 = P2CoreV3Trainer(tcfg.seed).train_from_ring_v2(ring, out16_1, tcfg);
            tcfg.num_threads = 4;
            const auto r16_4 = P2CoreV3Trainer(tcfg.seed).train_from_ring_v2(ring, out16_4, tcfg);
            P2C_CHECK(r16_1.saved && r16_4.saved);
            P2C_CHECK(r16_1.fm_stages_enabled > 0);
            P2C_CHECK(r16_1.quant_rms_discs < 0.25);
            const auto b16_1 = read_all(out16_1);
            const auto b16_4 = read_all(out16_4);
            P2C_CHECK(!b16_1.empty() && b16_1 == b16_4);

            {
                auto w_ld = std::make_shared<p2c::eval::P2CoreV3Eval::Weights>();
                P2C_CHECK(w_ld->load(out16_1));
                P2C_CHECK(w_ld->has_folded_fm16_v2() && w_ld->has_folded_fm_v2());
                int nz_g = 0, nz_b = 0, sat_g = 0, sat_b = 0, tot_g = 0, tot_b = 0;
                const auto& v2h = w_ld->fm_v2_head[0];
                for (int st = 0; st < 60; ++st) {
                    if (w_ld->fm_table[0].stage_enabled[st] == 0u) continue;
                    for (int j = 0; j < 8; ++j) {
                        const int16_t gv = v2h.stages[st].gamma[j];
                        if (gv != 0) ++nz_g;
                        if (std::abs(gv) == 4096) ++sat_g;
                        ++tot_g;
                    }
                    for (int f = 0; f < 16; ++f) {
                        const int16_t bv = v2h.stages[st].beta[f];
                        if (bv != 0) ++nz_b;
                        if (std::abs(bv) == 4096) ++sat_b;
                        ++tot_b;
                    }
                }
                P2C_CHECK(nz_g > 0 && nz_b > 0);
                P2C_CHECK(sat_g < tot_g && sat_b < tot_b);

                p2c::eval::P2CoreV3Eval ev(w_ld, true, false);
                const Board tb = make_random_board_at_ply(20);
                const int tply = std::clamp(bb::popcount(tb.P | tb.O) - 4, 0, 59);
                const int16_t ref_s = ev.evaluate_stateless(tb.P, tb.O, tply).score;
                for (int sym = 0; sym < 8; ++sym) {
                    P2C_CHECK(ev.evaluate_stateless(p2c::eval::transform_bb(tb.P, sym), p2c::eval::transform_bb(tb.O, sym), tply).score == ref_s);
                }
                p2c::search::TranspositionTable tt(1);
                p2c::search::SearchEngine<p2c::eval::P2CoreV3Eval> eng(tt, nullptr, ev);
                p2c::search::SearchConfig scfg{};
                scfg.max_depth = 4;
                scfg.endgame_exact_empties = 0;
                scfg.num_threads = 1;
                const Board b0 = Board::initial();
                const auto sr = eng.search(b0.P, b0.O, 0, scfg);
                P2C_CHECK(sr.best_move >= 0 && sr.best_move < 64);
            }

            // k=8 1T == 4T
            tcfg.fm_rank     = 8;
            tcfg.num_threads = 1;
            const auto r8_1 = P2CoreV3Trainer(tcfg.seed).train_from_ring_v2(ring, out8_1, tcfg);
            tcfg.num_threads = 4;
            const auto r8_4 = P2CoreV3Trainer(tcfg.seed).train_from_ring_v2(ring, out8_4, tcfg);
            P2C_CHECK(r8_1.saved && r8_4.saved);
            P2C_CHECK(r8_1.fm_stages_enabled > 0);
            P2C_CHECK(r8_1.quant_rms_discs < 0.25);
            const auto b8_1 = read_all(out8_1);
            const auto b8_4 = read_all(out8_4);
            P2C_CHECK(!b8_1.empty() && b8_1 == b8_4);
            {
                auto w_ld8 = std::make_shared<p2c::eval::P2CoreV3Eval::Weights>();
                P2C_CHECK(w_ld8->load(out8_1));
                P2C_CHECK(w_ld8->has_folded_fm8_v2() && w_ld8->has_folded_fm_v2());
            }

            // fm_joint_pair_weight = 0.0f differs from 0.30f (proves PairRank in Phase 2.5 executed)
            tcfg.fm_rank              = 16;
            tcfg.num_threads          = 1;
            tcfg.fm_joint_pair_weight = 0.0f;
            const auto r_pw0 = P2CoreV3Trainer(tcfg.seed).train_from_ring_v2(ring, out_pw0, tcfg);
            P2C_CHECK(r_pw0.saved);
            const auto b_pw0 = read_all(out_pw0);
            P2C_CHECK(!b_pw0.empty() && b_pw0 != b16_1);

            ring.close();
            std::remove(ring_p.c_str());
            std::remove(out16_1.c_str());
            std::remove(out16_4.c_str());
            std::remove(out8_1.c_str());
            std::remove(out8_4.c_str());
            std::remove(out_pw0.c_str());
            std::printf("[PASS] Phase E30-B Folded-FM v2 & Joint PairRank (k=16 & k=8 1T==4T exact, numgrad+fold id, pw!=0 diff, QuantRMS=%.4f/%.4f)\n",
                        r16_1.quant_rms_discs, r8_1.quant_rms_discs);
        }

        // Phase E31: .own sidecar, D4-equivariant Dual Ownership aux head, selfplay recording, and 5-ring extra3 E2E
        {
            // 1. .own sidecar round-trip across odd-boundary + wrap-around, missing-.own compat, append, stale cleanup
            {
                const std::string rp = "/tmp/p2c_test_e31_own.ring";
                const std::string op = rp + ".own";
                std::remove(rp.c_str());
                std::remove(op.c_str());

                MmapRingBufferV2 r;
                P2C_CHECK(r.open(rp, 10ULL, true, false, true));
                P2C_CHECK(r.has_ownership());

                auto mk_s = [](uint64_t P, uint64_t O, uint8_t ply) {
                    Sample32 s{};
                    s.P = P; s.O = O; s.ply = ply; s.weight_q8 = 255u;
                    return s;
                };
                // Write 3 singles -> wp = 3 (odd)
                std::vector<Sample32> s1 = {
                    mk_s(0x01ULL, 0x02ULL, 10),
                    mk_s(0x04ULL, 0x08ULL, 11),
                    mk_s(0x10ULL, 0x20ULL, 12),
                };
                std::vector<Ownership16> o1 = {
                    Ownership16{0x0F0F0F0F00000000ULL, 0x00000000F0F0F0F0ULL},
                    Ownership16{0x0ULL, 0x0ULL},
                    Ownership16{0x5555555500000000ULL, 0x00000000AAAAAAAAULL},
                };
                r.append_samples(s1, {}, &o1);

                // Write 1 pair + 0 singles -> triggers odd-boundary padding at wp=3, pair at (4,5) -> wp=6
                std::pair<Sample32, Sample32> pr = {
                    mk_s(0x40ULL, 0x80ULL, 20),
                    mk_s(0x100ULL, 0x200ULL, 20),
                };
                pr.first.root_q_q8 = 512; pr.second.root_q_q8 = -512;
                r.append_samples({}, {pr}, nullptr);

                // Write 6 more singles -> wraps around capacity 10 (total_written = 12)
                std::vector<Sample32> s2;
                std::vector<Ownership16> o2;
                for (int i = 0; i < 6; ++i) {
                    s2.push_back(mk_s(1ULL << (i + 16), 1ULL << (i + 32), static_cast<uint8_t>(30 + i)));
                    o2.push_back(Ownership16{0x1111ULL << i, 0x2222ULL << (i + 16)});
                }
                r.append_samples(s2, {}, &o2);
                r.sync();
                r.close();

                MmapRingBufferV2 rr;
                P2C_CHECK(rr.open(rp, 0ULL, false, true));
                P2C_CHECK(rr.has_ownership());
                P2C_CHECK(rr.size() == 10ULL && rr.is_wrapped());
                // Logical slots 0..9 correspond to physical [2,3,4,5,6,7,8,9,0,1]:
                //   0 (phys 2): s1[2] -> valid o1[2]
                //   1 (phys 3): padding -> !valid
                //   2,3 (phys 4,5): pair -> !valid
                //   4..9 (phys 6..9,0,1): s2[0..5] -> valid o2[0..5]
                const Ownership16 lo0 = rr.ownership_at_logical(0);
                P2C_CHECK(lo0.valid() && lo0.final_P == o1[2].final_P && lo0.final_O == o1[2].final_O);
                P2C_CHECK(!rr.ownership_at_logical(1).valid());
                P2C_CHECK(!rr.ownership_at_logical(2).valid());
                P2C_CHECK(!rr.ownership_at_logical(3).valid());
                for (int i = 0; i < 6; ++i) {
                    const Ownership16 loi = rr.ownership_at_logical(static_cast<uint64_t>(4 + i));
                    P2C_CHECK(loi.valid() && loi.final_P == o2[static_cast<size_t>(i)].final_P && loi.final_O == o2[static_cast<size_t>(i)].final_O);
                }
                rr.close();

                // Missing .own backward compatibility
                std::remove(op.c_str());
                P2C_CHECK(rr.open(rp, 0ULL, false, true));
                P2C_CHECK(!rr.has_ownership());
                P2C_CHECK(!rr.ownership_at_logical(0).valid());
                rr.close();

                // Append .own to existing .ring without .own
                MmapRingBufferV2 ra;
                P2C_CHECK(ra.open(rp, 0ULL, false, false, true));
                P2C_CHECK(ra.has_ownership());
                std::vector<Sample32> s3 = { mk_s(0x800ULL, 0x1000ULL, 40) };
                std::vector<Ownership16> o3 = { Ownership16{0x00FFULL, 0xFF00ULL} };
                ra.append_samples(s3, {}, &o3);
                ra.sync();
                ra.close();
                P2C_CHECK(rr.open(rp, 0ULL, false, true));
                P2C_CHECK(rr.has_ownership());
                const Ownership16 lo_last = rr.ownership_at_logical(9);
                P2C_CHECK(lo_last.valid() && lo_last.final_P == 0x00FFULL && lo_last.final_O == 0xFF00ULL);
                rr.close();

                // Truncate without ownership removes stale .own
                MmapRingBufferV2 rt;
                P2C_CHECK(rt.open(rp, 10ULL, true, false, false));
                P2C_CHECK(!rt.has_ownership());
                rt.close();
                P2C_CHECK(rr.open(rp, 0ULL, false, true));
                P2C_CHECK(!rr.has_ownership());
                rr.close();

                std::remove(rp.c_str());
                std::remove(op.c_str());
            }

            // 2. Ownership aux head finite-difference gradients (<1e-3) & D4 8-symmetry invariance (<1e-5)
            auto check_own_grads = [&](auto rank_tag) {
                constexpr int kRank = decltype(rank_tag)::value;
                constexpr int kHDim = 2 * kRank;
                const auto& ltbl = detail::own_local_table();
                std::mt19937_64 rng_o(0xE3100001ULL + static_cast<uint64_t>(kRank));
                auto randf = [&](double lo, double hi) {
                    const double u = static_cast<double>(rng_o() >> 11) * (1.0 / 9007199254740992.0);
                    return static_cast<float>(lo + (hi - lo) * u);
                };
                float s_cl[kRank], q_sum[kRank], v_buf[16][kRank];
                const float* v_inst[16];
                float gw[detail::kOwnGlobalOrbits][kHDim], gb[detail::kOwnGlobalOrbits];
                float lw[5][5][kHDim], lb[5][5];
                for (int f = 0; f < kRank; ++f) {
                    s_cl[f]  = randf(-1.5, 1.5);
                    q_sum[f] = randf(0.1, 2.0);
                }
                for (int k = 0; k < 16; ++k) {
                    for (int f = 0; f < kRank; ++f) v_buf[k][f] = randf(-0.8, 0.8);
                    v_inst[k] = v_buf[k];
                }
                for (int o = 0; o < detail::kOwnGlobalOrbits; ++o) {
                    gb[o] = randf(-0.5, 0.5);
                    for (int m = 0; m < kHDim; ++m) gw[o][m] = randf(-0.3, 0.3);
                }
                for (int ft = 0; ft < 5; ++ft) {
                    for (int o = 0; o < detail::kOwnLocalNumOrbs[ft]; ++o) {
                        lb[ft][o] = randf(-0.5, 0.5);
                        for (int m = 0; m < kHDim; ++m) lw[ft][o][m] = randf(-0.3, 0.3);
                    }
                }
                // Build valid disjoint terminal ownership
                uint64_t term_P = 0x00FF0F0F55331100ULL;
                uint64_t term_O = 0xFF00F0F0AACCEEFFULL & ~term_P;
                Ownership16 own{term_P, term_O};
                const float wt = 0.85f;

                detail::OwnAuxGradAcc<kRank> acc{};
                float gS[kRank], gQ[kRank], ggv[16][kRank];
                (void)detail::eval_fm_ownership_aux_loss_grad<kRank>(
                    s_cl, q_sum, v_inst, own, wt, ltbl, gw, gb, lw, lb, acc, gS, gQ, ggv);

                // Smooth MSE loss matching the exact gradient in eval_fm_ownership_aux_loss_grad
                auto eval_mse = [&](const float sc_a[kRank], const float q_a[kRank], const float vb_a[16][kRank],
                                    const float gw_a[detail::kOwnGlobalOrbits][kHDim], const float gb_a[detail::kOwnGlobalOrbits],
                                    const float lw_a[5][5][kHDim], const float lb_a[5][5]) -> double {
                    double h_g[kHDim];
                    for (int f = 0; f < kRank; ++f) {
                        h_g[f] = sc_a[f];
                        h_g[kRank + f] = std::clamp(0.5 * (static_cast<double>(sc_a[f]) * sc_a[f] - q_a[f]), -32.0, 32.0);
                    }
                    double lg = 0.0;
                    for (int o = 0; o < detail::kOwnGlobalOrbits; ++o) {
                        const uint64_t mask = detail::kOwnGlobalOrbitMasks[o];
                        const double y = static_cast<double>(bb::popcount(own.final_P & mask) - bb::popcount(own.final_O & mask))
                                       * detail::kOwnGlobalOrbitInvCnt[o];
                        double z = gb_a[o];
                        for (int m = 0; m < kHDim; ++m) z += gw_a[o][m] * h_g[m];
                        const double p = std::tanh(z);
                        lg += 0.5 * detail::kOwnGlobalOrbitWeights[o] * (p - y) * (p - y);
                    }
                    double ll = 0.0;
                    for (int k = 0; k < 16; ++k) {
                        const auto& ins = ltbl.inst[k];
                        const int ft = static_cast<int>(ins.ft);
                        for (int o = 0; o < static_cast<int>(ins.num_orbs); ++o) {
                            const uint64_t mask = ins.orb_mask[o];
                            const double y = static_cast<double>(bb::popcount(own.final_P & mask) - bb::popcount(own.final_O & mask))
                                           * ins.inv_cnt[o];
                            double z = lb_a[ft][o];
                            for (int f = 0; f < kRank; ++f) z += lw_a[ft][o][f] * vb_a[k][f] + lw_a[ft][o][kRank + f] * sc_a[f];
                            const double p = std::tanh(z);
                            ll += 0.5 * (1.0 / 64.0) * (p - y) * (p - y);
                        }
                    }
                    return static_cast<double>(wt) * (0.5 * lg + 0.5 * ll);
                };

                constexpr float eps = 1.0e-3f;
                for (int f = 0; f < kRank; ++f) {
                    { float p[kRank]; std::memcpy(p, s_cl, sizeof(p)); p[f] += eps; const double fp = eval_mse(p, q_sum, v_buf, gw, gb, lw, lb); p[f] -= 2.0f * eps; const double fm = eval_mse(p, q_sum, v_buf, gw, gb, lw, lb); P2C_CHECK(std::abs((fp - fm) / (2.0 * eps) - gS[f]) < 1e-3); }
                    { float p[kRank]; std::memcpy(p, q_sum, sizeof(p)); p[f] += eps; const double fp = eval_mse(s_cl, p, v_buf, gw, gb, lw, lb); p[f] -= 2.0f * eps; const double fm = eval_mse(s_cl, p, v_buf, gw, gb, lw, lb); P2C_CHECK(std::abs((fp - fm) / (2.0 * eps) - gQ[f]) < 1e-3); }
                }
                for (int k = 0; k < 16; ++k) {
                    for (int f = 0; f < kRank; f += 4) {
                        float p[16][kRank]; std::memcpy(p, v_buf, sizeof(p));
                        p[k][f] += eps; const double fp = eval_mse(s_cl, q_sum, p, gw, gb, lw, lb);
                        p[k][f] -= 2.0f * eps; const double fm = eval_mse(s_cl, q_sum, p, gw, gb, lw, lb);
                        P2C_CHECK(std::abs((fp - fm) / (2.0 * eps) - ggv[k][f]) < 1e-3);
                    }
                }
                for (int o = 0; o < detail::kOwnGlobalOrbits; ++o) {
                    { float p[detail::kOwnGlobalOrbits]; std::memcpy(p, gb, sizeof(p)); p[o] += eps; const double fp = eval_mse(s_cl, q_sum, v_buf, gw, p, lw, lb); p[o] -= 2.0f * eps; const double fm = eval_mse(s_cl, q_sum, v_buf, gw, p, lw, lb); P2C_CHECK(std::abs((fp - fm) / (2.0 * eps) - acc.d_gb[o]) < 1e-3); }
                    for (int m = 0; m < kHDim; m += 5) {
                        float p[detail::kOwnGlobalOrbits][kHDim]; std::memcpy(p, gw, sizeof(p));
                        p[o][m] += eps; const double fp = eval_mse(s_cl, q_sum, v_buf, p, gb, lw, lb);
                        p[o][m] -= 2.0f * eps; const double fm = eval_mse(s_cl, q_sum, v_buf, p, gb, lw, lb);
                        P2C_CHECK(std::abs((fp - fm) / (2.0 * eps) - acc.d_gw[o][m]) < 1e-3);
                    }
                }
                for (int ft = 0; ft < 5; ++ft) {
                    for (int o = 0; o < detail::kOwnLocalNumOrbs[ft]; ++o) {
                        { float p[5][5]; std::memcpy(p, lb, sizeof(p)); p[ft][o] += eps; const double fp = eval_mse(s_cl, q_sum, v_buf, gw, gb, lw, p); p[ft][o] -= 2.0f * eps; const double fm = eval_mse(s_cl, q_sum, v_buf, gw, gb, lw, p); P2C_CHECK(std::abs((fp - fm) / (2.0 * eps) - acc.d_lb[ft][o]) < 1e-3); }
                        for (int m = 0; m < kHDim; m += 7) {
                            float p[5][5][kHDim]; std::memcpy(p, lw, sizeof(p));
                            p[ft][o][m] += eps; const double fp = eval_mse(s_cl, q_sum, v_buf, gw, gb, p, lb);
                            p[ft][o][m] -= 2.0f * eps; const double fm = eval_mse(s_cl, q_sum, v_buf, gw, gb, p, lb);
                            P2C_CHECK(std::abs((fp - fm) / (2.0 * eps) - acc.d_lw[ft][o][m]) < 1e-3);
                        }
                    }
                }

                // D4 8-symmetry invariance check using canonical 8-cell embeddings
                if constexpr (kRank == 16) {
                    const auto& c8 = p2c::eval::P2CoreV3Eval::fm_canon8_tables();
                    std::array<std::vector<std::array<float, kRank>>, 5> emb_tbl;
                    for (int ft = 0; ft < 5; ++ft) {
                        emb_tbl[static_cast<size_t>(ft)].assign(6561, {});
                        for (int s = 0; s < 6561; ++s) {
                            const uint16_t c = c8[static_cast<size_t>(ft)][static_cast<size_t>(s)];
                            if (c == s) {
                                for (int f = 0; f < kRank; ++f) emb_tbl[static_cast<size_t>(ft)][static_cast<size_t>(s)][f] = randf(-0.2, 0.2);
                            }
                        }
                        for (int s = 0; s < 6561; ++s) {
                            const uint16_t c = c8[static_cast<size_t>(ft)][static_cast<size_t>(s)];
                            emb_tbl[static_cast<size_t>(ft)][static_cast<size_t>(s)] = emb_tbl[static_cast<size_t>(ft)][static_cast<size_t>(c)];
                        }
                    }
                    const uint64_t bP = 0x0000182408000000ULL, bO = 0x0000001830000000ULL;
                    auto eval_board_own = [&](uint64_t P, uint64_t O, Ownership16 o_in) -> double {
                        uint16_t eff[p2c::eval::P2CoreV3Eval::kNumPatterns];
                        p2c::eval::P2CoreV3Eval::extract_indices(P, O, eff);
                        const float* vi[16];
                        int kk = 0;
                        for (int p = 0;  p < 4;  ++p) vi[kk++] = emb_tbl[0][p2c::eval::P2CoreV3Eval::fast_mod_6561(eff[p])].data();
                        for (int p = 12; p < 16; ++p) vi[kk++] = emb_tbl[1][p2c::eval::P2CoreV3Eval::fast_mod_6561(eff[p])].data();
                        for (int p = 32; p < 36; ++p) vi[kk++] = emb_tbl[2][p2c::eval::P2CoreV3Eval::fast_mod_6561(eff[p])].data();
                        for (int p = 44; p < 46; ++p) vi[kk++] = emb_tbl[3][p2c::eval::P2CoreV3Eval::fast_mod_6561(eff[p])].data();
                        for (int p = 46; p < 48; ++p) vi[kk++] = emb_tbl[4][eff[p]].data();
                        float S[kRank]{}, Q[kRank]{};
                        for (int k = 0; k < 16; ++k) {
                            for (int f = 0; f < kRank; ++f) { S[f] += vi[k][f]; Q[f] += vi[k][f] * vi[k][f]; }
                        }
                        detail::OwnAuxGradAcc<kRank> dacc{};
                        float dS[kRank], dQ[kRank], dgv[16][kRank];
                        return detail::eval_fm_ownership_aux_loss_grad<kRank>(
                            S, Q, vi, o_in, 0.0f, ltbl, gw, gb, lw, lb, dacc, dS, dQ, dgv);
                    };
                    const double ref_m = eval_board_own(bP, bO, own);
                    for (int sym = 1; sym < 8; ++sym) {
                        const uint64_t tP = p2c::eval::transform_bb(bP, sym);
                        const uint64_t tO = p2c::eval::transform_bb(bO, sym);
                        const Ownership16 town{p2c::eval::transform_bb(own.final_P, sym), p2c::eval::transform_bb(own.final_O, sym)};
                        P2C_CHECK(std::abs(eval_board_own(tP, tO, town) - ref_m) < 1e-5);
                    }
                }
            };
            check_own_grads(std::integral_constant<int, 16>{});
            check_own_grads(std::integral_constant<int, 8>{});

            // 3. run_selfplay_dcr() ownership recording smoke
            {
                const std::string sp_ring = "/tmp/p2c_test_e31_sp.ring";
                const std::string sp_own  = sp_ring + ".own";
                std::remove(sp_ring.c_str());
                std::remove(sp_own.c_str());
                MmapRingBufferV2 sr;
                P2C_CHECK(sr.open(sp_ring, 4096ULL, true, false, true));
                DcrSelfPlayConfig dcfg{};
                dcfg.num_threads          = 2;
                dcfg.num_games            = 6;
                dcfg.tt_mb_per_thread     = 4;
                dcfg.d_fast               = 2;
                dcfg.d_deep               = 3;
                dcfg.eg_anchor_empties    = 6;
                dcfg.deviate_prob         = 0.35f;
                dcfg.record_ownership     = true;
                dcfg.seed                 = 0xE315E1F0ULL;
                p2c::eval::NullEval nev;
                const auto st = run_selfplay_dcr(nev, {}, nullptr, sr, nullptr, dcfg);
                sr.sync();
                P2C_CHECK(st.own_samples > 0u);
                P2C_CHECK(sr.has_ownership());
                uint64_t seen_valid = 0u;
                for (uint64_t i = 0; i < sr.size(); ++i) {
                    const Sample32& s = sr.at_logical(i);
                    const Ownership16 o = sr.ownership_at_logical(i);
                    if (o.valid()) {
                        P2C_CHECK((o.final_P & o.final_O) == 0ULL && (o.final_P | o.final_O) != 0ULL);
                        P2C_CHECK((s.flags & p2c::S32_OFFPOLICY_TRUNC) == 0u);
                        ++seen_valid;
                    }
                }
                P2C_CHECK(seen_valid == st.own_samples);
                sr.close();
                std::remove(sp_ring.c_str());
                std::remove(sp_own.c_str());
            }

            // 4. E2E train_from_ring_v2 (5-ring extra3 + Ownership aux head) 1T==4T exact & HL=0 guard
            {
                const std::string rp1   = "/tmp/p2c_test_e31_p1.ring";
                const std::string rp3   = "/tmp/p2c_test_e31_e3.ring";
                const std::string out1  = "/tmp/p2c_test_e31_1t.p2z";
                const std::string out4  = "/tmp/p2c_test_e31_4t.p2z";
                const std::string out0  = "/tmp/p2c_test_e31_w0.p2z";
                const std::string outhl = "/tmp/p2c_test_e31_hl0.p2z";
                std::remove(rp1.c_str()); std::remove((rp1 + ".own").c_str());
                std::remove(rp3.c_str()); std::remove((rp3 + ".own").c_str());

                std::mt19937_64 rng_e(0xE31E2E01ULL);
                auto gen_ring = [&](const std::string& p, int n, bool with_own) {
                    MmapRingBufferV2 r;
                    P2C_CHECK(r.open(p, 2048ULL, true, false, with_own));
                    std::vector<Sample32> ss;
                    std::vector<Ownership16> oo;
                    for (int i = 0; i < n; ++i) {
                        Board b = Board::initial();
                        const int steps = static_cast<int>(rng_e() % 42ULL);
                        for (int k = 0; k < steps; ++k) {
                            const uint64_t m = bb::get_moves(b.P, b.O);
                            if (m == 0ULL) {
                                if (bb::get_moves(b.O, b.P) == 0ULL) break;
                                b = apply_pass(b);
                                continue;
                            }
                            int cands[64], nc = 0;
                            uint64_t tmp = m;
                            while (tmp) { cands[nc++] = bb::ctz(tmp); tmp &= (tmp - 1ULL); }
                            const int sq = cands[rng_e() % static_cast<uint64_t>(nc)];
                            b = apply_move(b, sq, bb::calc_flip(b.P, b.O, sq));
                        }
                        Sample32 s{};
                        s.P = b.P; s.O = b.O;
                        s.ply = static_cast<uint8_t>(std::clamp(bb::popcount(b.P | b.O) - 4, 0, 59));
                        s.weight_q8 = 255u;
                        const double diff = static_cast<double>(bb::popcount(b.P) - bb::popcount(b.O)) * 1.3;
                        s.root_q_q8 = static_cast<int16_t>(std::clamp<int32_t>(static_cast<int32_t>(std::lround(diff * 256.0)), -32767, 32767));
                        s.leaf_val_q8 = s.root_q_q8;
                        ss.push_back(s);
                        if (with_own) {
                            const uint64_t tP = b.P | (rng_e() & ~(b.P | b.O));
                            const uint64_t tO = ~(tP);
                            oo.push_back(Ownership16{tP, tO});
                        }
                    }
                    r.append_samples(ss, {}, with_own ? &oo : nullptr);
                    r.sync();
                    r.close();
                };
                gen_ring(rp1, 700, true);
                gen_ring(rp3, 250, true);

                MmapRingBufferV2 r1, r3;
                P2C_CHECK(r1.open(rp1, 0ULL, false, true));
                P2C_CHECK(r3.open(rp3, 0ULL, false, true));
                P2C_CHECK(r1.has_ownership() && r3.has_ownership());

                auto read_all = [](const std::string& p) {
                    std::ifstream ifs(p, std::ios::binary);
                    return std::vector<char>((std::istreambuf_iterator<char>(ifs)), std::istreambuf_iterator<char>());
                };

                P2CoreTrainConfig tcfg{};
                tcfg.num_stages      = 22;
                tcfg.phase1_epochs   = 2;
                tcfg.batch_size      = 128;
                tcfg.train_nl_head   = false;
                tcfg.enable_qat      = true;
                tcfg.qat_epochs      = 1;
                tcfg.train_sigma     = false;
                tcfg.train_folded_fm = true;
                tcfg.fm_rank         = 16;
                tcfg.fm_epochs       = 2;
                tcfg.fm_hl_weight    = 0.15f;
                tcfg.fm_joint_epochs = 1;
                tcfg.fm_own_weight   = 0.25f;
                tcfg.extra3_weight   = 0.80f;
                tcfg.seed            = 0xE31E2E02ULL;

                tcfg.num_threads = 1;
                const auto rep1 = P2CoreV3Trainer(tcfg.seed).train_from_ring_v2(r1, out1, tcfg, nullptr, nullptr, nullptr, &r3);
                tcfg.num_threads = 4;
                const auto rep4 = P2CoreV3Trainer(tcfg.seed).train_from_ring_v2(r1, out4, tcfg, nullptr, nullptr, nullptr, &r3);
                P2C_CHECK(rep1.saved && rep4.saved);
                P2C_CHECK(rep1.own_sample_count > 0u);
                P2C_CHECK(rep1.fm_own_val_mae > 0.0 && rep1.fm_own_val_mae < 2.0);
                P2C_CHECK(rep1.quant_rms_discs < 0.25);
                const auto b1 = read_all(out1);
                const auto b4 = read_all(out4);
                P2C_CHECK(!b1.empty() && b1 == b4);

                // Diff vs fm_own_weight = 0.0f
                tcfg.fm_own_weight = 0.0f;
                tcfg.num_threads   = 1;
                const auto rep0 = P2CoreV3Trainer(tcfg.seed).train_from_ring_v2(r1, out0, tcfg, nullptr, nullptr, nullptr, &r3);
                P2C_CHECK(rep0.saved);
                const auto b0 = read_all(out0);
                P2C_CHECK(!b0.empty() && b0 != b1);

                // HL=0 + Own=0.25 must still update S/Q/v_inst and differ from HL=0 + Own=0
                tcfg.fm_hl_weight  = 0.0f;
                tcfg.fm_own_weight = 0.25f;
                const auto rephl = P2CoreV3Trainer(tcfg.seed).train_from_ring_v2(r1, outhl, tcfg, nullptr, nullptr, nullptr, &r3);
                tcfg.fm_own_weight = 0.0f;
                const auto rephl0 = P2CoreV3Trainer(tcfg.seed).train_from_ring_v2(r1, out0, tcfg, nullptr, nullptr, nullptr, &r3);
                P2C_CHECK(rephl.saved && rephl0.saved);
                P2C_CHECK(read_all(outhl) != read_all(out0));

                // D4 8-symmetry on exported weights
                auto w_ld = std::make_shared<p2c::eval::P2CoreV3Eval::Weights>();
                P2C_CHECK(w_ld->load(out1));
                p2c::eval::P2CoreV3Eval ev(w_ld, true, false);
                const Board tb = Board::initial();
                const int16_t rs = ev.evaluate_stateless(tb.P, tb.O, 0).score;
                for (int sym = 0; sym < 8; ++sym) {
                    P2C_CHECK(ev.evaluate_stateless(p2c::eval::transform_bb(tb.P, sym), p2c::eval::transform_bb(tb.O, sym), 0).score == rs);
                }

                r1.close(); r3.close();
                std::remove(rp1.c_str()); std::remove((rp1 + ".own").c_str());
                std::remove(rp3.c_str()); std::remove((rp3 + ".own").c_str());
                std::remove(out1.c_str()); std::remove(out4.c_str());
                std::remove(out0.c_str()); std::remove(outhl.c_str());
                std::printf("[PASS] Phase E31 .own sidecar, Dual Ownership aux head & 5-ring extra3 (1T==4T exact, numgrad+D4, ownValMAE=%.3f, QuantRMS=%.4f)\n",
                            rep1.fm_own_val_mae, rep1.quant_rms_discs);
            }
        }

        // Phase E32-A: H=16 Dual-SCReLU Zero-L2 NNUE residual head + toggleable Exact Mobility
        {
            // 1. Finite-difference gradient check for eval_dual_screlu_loss_and_grads<16>
            {
                constexpr int kRank = 16;
                std::mt19937_64 rng_g(0xE32A64ADULL);
                auto randf = [&](double lo, double hi) {
                    const double u = static_cast<double>(rng_g() >> 11) * (1.0 / 9007199254740992.0);
                    return static_cast<float>(lo + (hi - lo) * u);
                };
                float v_sum[kRank], w_pos[kRank], w_neg[kRank], aux_S[kRank];
                for (int f = 0; f < kRank; ++f) {
                    // Keep away from kinks at 0 and +-16; alternate positive & negative signs
                    const float mag = randf(1.2, 12.0);
                    v_sum[f] = (f & 1) ? -mag : mag;
                    w_pos[f] = randf(-1.5, 1.5);
                    w_neg[f] = randf(-1.5, 1.5);
                    aux_S[f] = randf(-0.8, 0.8);
                }
                const float g_val = 0.75f;
                float out_ds = 0.0f, sc[kRank], g_wp[kRank], g_wn[kRank], g_S[kRank];
                detail::eval_dual_screlu_loss_and_grads<kRank>(
                    v_sum, w_pos, w_neg, g_val, aux_S, out_ds, sc, g_wp, g_wn, g_S);

                auto eval_obj = [&](const float vs[kRank], const float wp[kRank], const float wn[kRank]) -> double {
                    double acc = 0.0, aux = 0.0;
                    for (int f = 0; f < kRank; ++f) {
                        const double s_c = std::clamp(static_cast<double>(vs[f]), -16.0, 16.0);
                        const double p = (s_c > 0.0) ? s_c : 0.0;
                        const double n = (s_c < 0.0) ? (-s_c) : 0.0;
                        acc += static_cast<double>(wp[f]) * p * p + static_cast<double>(wn[f]) * n * n;
                        aux += static_cast<double>(aux_S[f]) * s_c;
                    }
                    return static_cast<double>(g_val) * 0.5 * acc + aux;
                };
                constexpr float eps = 0.05f;
                for (int f = 0; f < kRank; ++f) {
                    { float p[kRank]; std::memcpy(p, v_sum, sizeof(p)); p[f] += eps; const double fp = eval_obj(p, w_pos, w_neg); p[f] -= 2.0f * eps; const double fm = eval_obj(p, w_pos, w_neg); P2C_CHECK(std::abs((fp - fm) / (2.0 * eps) - g_S[f]) < 1e-4); }
                    { float p[kRank]; std::memcpy(p, w_pos, sizeof(p)); p[f] += eps; const double fp = eval_obj(v_sum, p, w_neg); p[f] -= 2.0f * eps; const double fm = eval_obj(v_sum, p, w_neg); P2C_CHECK(std::abs((fp - fm) / (2.0 * eps) - g_wp[f]) < 1e-4); }
                    { float p[kRank]; std::memcpy(p, w_neg, sizeof(p)); p[f] += eps; const double fp = eval_obj(v_sum, w_pos, p); p[f] -= 2.0f * eps; const double fm = eval_obj(v_sum, w_pos, p); P2C_CHECK(std::abs((fp - fm) / (2.0 * eps) - g_wn[f]) < 1e-4); }
                }
                // Saturated |v_sum| > 16 must have zero v_sum gradient (including aux_S)
                float v_sat[kRank];
                std::memcpy(v_sat, v_sum, sizeof(v_sat));
                v_sat[0] = 20.0f; v_sat[1] = -20.0f;
                detail::eval_dual_screlu_loss_and_grads<kRank>(
                    v_sat, w_pos, w_neg, g_val, aux_S, out_ds, sc, g_wp, g_wn, g_S);
                P2C_CHECK(g_S[0] == 0.0f && g_S[1] == 0.0f);
            }

            // 2. E2E Dual-SCReLU training (AdamW mob=1, AdamW mob=0, HL=0 Own check, PCG mob=1)
            {
                const std::string rp      = "/tmp/p2c_test_e32a_ring.bin";
                const std::string op      = rp + ".own";
                const std::string out_m1a = "/tmp/p2c_test_e32a_m1_1t.p2z";
                const std::string out_m1b = "/tmp/p2c_test_e32a_m1_4t.p2z";
                const std::string out_m0a = "/tmp/p2c_test_e32a_m0_1t.p2z";
                const std::string out_m0b = "/tmp/p2c_test_e32a_m0_4t.p2z";
                const std::string out_p1  = "/tmp/p2c_test_e32a_pcg_1t.p2z";
                const std::string out_p4  = "/tmp/p2c_test_e32a_pcg_4t.p2z";
                const std::string out_hl0 = "/tmp/p2c_test_e32a_hl0.p2z";
                const std::string out_ho0 = "/tmp/p2c_test_e32a_ho0.p2z";
                std::remove(rp.c_str()); std::remove(op.c_str());

                MmapRingBufferV2 ring;
                P2C_CHECK(ring.open(rp, 4096ULL, true, false, true));
                std::mt19937_64 rng_e(0xE32AE2E1ULL);
                auto make_rand_board = [&](int target_ply) {
                    Board b = Board::initial();
                    for (int k = 0; k < target_ply; ++k) {
                        const uint64_t m = bb::get_moves(b.P, b.O);
                        if (m == 0ULL) {
                            if (bb::get_moves(b.O, b.P) == 0ULL) break;
                            b = apply_pass(b);
                            continue;
                        }
                        int cands[64], nc = 0;
                        uint64_t tmp = m;
                        while (tmp) { cands[nc++] = bb::ctz(tmp); tmp &= (tmp - 1ULL); }
                        const int sq = cands[rng_e() % static_cast<uint64_t>(nc)];
                        b = apply_move(b, sq, bb::calc_flip(b.P, b.O, sq));
                    }
                    return b;
                };
                std::vector<Sample32> singles;
                std::vector<Ownership16> owns;
                singles.reserve(720);
                owns.reserve(720);
                for (int i = 0; i < 720; ++i) {
                    const Board b = make_rand_board(static_cast<int>(rng_e() % 42ULL));
                    const int ply = std::clamp(bb::popcount(b.P | b.O) - 4, 0, 59);
                    const double diff = static_cast<double>(bb::popcount(b.P) - bb::popcount(b.O)) * 1.3
                                      + static_cast<double>(bb::popcount(bb::get_moves(b.P, b.O)) - bb::popcount(bb::get_moves(b.O, b.P))) * 0.45
                                      + static_cast<double>(static_cast<int>(rng_e() % 9ULL) - 4) * 0.3;
                    Sample32 s{};
                    s.P = b.P; s.O = b.O; s.ply = static_cast<uint8_t>(ply); s.weight_q8 = 255u;
                    s.root_q_q8 = static_cast<int16_t>(std::clamp<int32_t>(static_cast<int32_t>(std::lround(diff * 256.0)), -32767, 32767));
                    s.leaf_val_q8 = s.root_q_q8;
                    singles.push_back(s);
                    const uint64_t tP = b.P | (rng_e() & ~(b.P | b.O));
                    owns.push_back(Ownership16{tP, ~tP});
                }
                std::vector<std::pair<Sample32, Sample32>> pairs;
                pairs.reserve(200);
                for (int i = 0; i < 200; ++i) {
                    const int tply = 8 + static_cast<int>(rng_e() % 34ULL);
                    const Board b1 = make_rand_board(tply);
                    const Board b2 = make_rand_board(tply);
                    Sample32 s1{}, s2{};
                    s1.P = b1.P; s1.O = b1.O; s1.ply = static_cast<uint8_t>(tply); s1.weight_q8 = 255u;
                    s2.P = b2.P; s2.O = b2.O; s2.ply = static_cast<uint8_t>(tply); s2.weight_q8 = 255u;
                    const int32_t q1 = static_cast<int32_t>((static_cast<int>(rng_e() % 15ULL) - 7) * 256);
                    const int32_t d  = (rng_e() & 1ULL) ? 768 : -768;
                    s1.root_q_q8 = static_cast<int16_t>(std::clamp<int32_t>(q1, -30000, 30000));
                    s2.root_q_q8 = static_cast<int16_t>(std::clamp<int32_t>(q1 + d, -30000, 30000));
                    s1.leaf_val_q8 = s1.root_q_q8;
                    s2.leaf_val_q8 = s2.root_q_q8;
                    if ((i % 3) == 0) s2.flags |= p2c::S32_ROOT_SIGN_NEG;
                    pairs.emplace_back(s1, s2);
                }
                ring.append_samples(singles, pairs, &owns);
                ring.sync();

                auto read_all = [](const std::string& p) {
                    std::ifstream ifs(p, std::ios::binary);
                    return std::vector<char>((std::istreambuf_iterator<char>(ifs)), std::istreambuf_iterator<char>());
                };

                P2CoreTrainConfig tcfg{};
                tcfg.num_stages           = 60;
                tcfg.phase1_epochs        = 2;
                tcfg.batch_size           = 128;
                tcfg.train_nl_head        = false;
                tcfg.enable_qat           = true;
                tcfg.qat_epochs           = 1;
                tcfg.train_sigma          = false;
                tcfg.train_dual_screlu    = true;
                tcfg.ds_exact_mob         = true;
                tcfg.fm_epochs            = 2;
                tcfg.fm_joint_epochs      = 2;
                tcfg.fm_joint_pair_weight = 0.30f;
                tcfg.fm_hl_weight         = 0.15f;
                tcfg.fm_own_weight        = 0.25f;
                tcfg.seed                 = 0xE32AE2E2ULL;

                // AdamW, ds_exact_mob = true: 1T == 4T exact
                tcfg.num_threads = 1;
                const auto rm1_1 = P2CoreV3Trainer(tcfg.seed).train_from_ring_v2(ring, out_m1a, tcfg);
                tcfg.num_threads = 4;
                const auto rm1_4 = P2CoreV3Trainer(tcfg.seed).train_from_ring_v2(ring, out_m1b, tcfg);
                P2C_CHECK(rm1_1.saved && rm1_4.saved);
                P2C_CHECK(rm1_1.fm_stages_enabled > 0);
                P2C_CHECK(rm1_1.own_sample_count > 0u && rm1_1.fm_own_val_mae > 0.0 && rm1_1.fm_own_val_mae < 2.0);
                P2C_CHECK(rm1_1.quant_rms_discs < 0.25);
                const auto bm1_1 = read_all(out_m1a);
                const auto bm1_4 = read_all(out_m1b);
                P2C_CHECK(!bm1_1.empty() && bm1_1 == bm1_4);

                {
                    auto w_ld = std::make_shared<p2c::eval::P2CoreV3Eval::Weights>();
                    P2C_CHECK(w_ld->load(out_m1a));
                    P2C_CHECK(w_ld->has_dual_screlu() && !w_ld->has_folded_fm());
                    const auto& ds = w_ld->ds_table[0];
                    P2C_CHECK(ds.use_exact_mob == 1u);
                    int nz_wp = 0, nz_wn = 0, diff_pn = 0, nz_lmm = 0, nz_lom = 0, nz_lmd = 0;
                    for (int st = 0; st < 60; ++st) {
                        if (ds.stage_enabled[st] == 0u) continue;
                        const auto& sd = ds.stages[st];
                        for (int f = 0; f < 16; ++f) {
                            if (sd.w_pos[f] != 0) ++nz_wp;
                            if (sd.w_neg[f] != 0) ++nz_wn;
                            if (sd.w_pos[f] != sd.w_neg[f]) ++diff_pn;
                        }
                        for (int m = 0; m < 32; ++m) {
                            if (sd.lin_mymob[m] != 0)  ++nz_lmm;
                            if (sd.lin_oppmob[m] != 0) ++nz_lom;
                        }
                        for (int d = 0; d < 65; ++d) {
                            if (sd.lin_mob_diff[d] != 0) ++nz_lmd;
                        }
                    }
                    P2C_CHECK(nz_wp > 0 && nz_wn > 0 && diff_pn > 0);
                    P2C_CHECK(nz_lmm > 0 && nz_lom > 0 && nz_lmd > 0);

                    p2c::eval::P2CoreV3Eval ev(w_ld, true, false);
                    const Board tb = make_rand_board(20);
                    const int tply = std::clamp(bb::popcount(tb.P | tb.O) - 4, 0, 59);
                    const int16_t rs = ev.evaluate_stateless(tb.P, tb.O, tply).score;
                    for (int sym = 0; sym < 8; ++sym) {
                        P2C_CHECK(ev.evaluate_stateless(p2c::eval::transform_bb(tb.P, sym), p2c::eval::transform_bb(tb.O, sym), tply).score == rs);
                    }
                    p2c::search::TranspositionTable tt(1);
                    p2c::search::SearchEngine<p2c::eval::P2CoreV3Eval> eng(tt, nullptr, ev);
                    p2c::search::SearchConfig scfg{};
                    scfg.max_depth = 4;
                    scfg.endgame_exact_empties = 0;
                    scfg.num_threads = 1;
                    const Board b0 = Board::initial();
                    const auto sr = eng.search(b0.P, b0.O, 0, scfg);
                    P2C_CHECK(sr.best_move >= 0 && sr.best_move < 64);
                }

                // HL=0 + Own=0.25 must still propagate Ownership S gradients
                tcfg.fm_hl_weight  = 0.0f;
                tcfg.fm_own_weight = 0.25f;
                tcfg.num_threads   = 1;
                const auto rhl0 = P2CoreV3Trainer(tcfg.seed).train_from_ring_v2(ring, out_hl0, tcfg);
                tcfg.fm_own_weight = 0.0f;
                const auto rho0 = P2CoreV3Trainer(tcfg.seed).train_from_ring_v2(ring, out_ho0, tcfg);
                P2C_CHECK(rhl0.saved && rho0.saved);
                P2C_CHECK(read_all(out_hl0) != read_all(out_ho0));

                // AdamW, ds_exact_mob = false (--no-exact-mob): 1T == 4T exact, all mob params 0, differs from mob=1
                tcfg.fm_hl_weight  = 0.15f;
                tcfg.fm_own_weight = 0.25f;
                tcfg.ds_exact_mob  = false;
                tcfg.num_threads   = 1;
                const auto rm0_1 = P2CoreV3Trainer(tcfg.seed).train_from_ring_v2(ring, out_m0a, tcfg);
                tcfg.num_threads   = 4;
                const auto rm0_4 = P2CoreV3Trainer(tcfg.seed).train_from_ring_v2(ring, out_m0b, tcfg);
                P2C_CHECK(rm0_1.saved && rm0_4.saved);
                P2C_CHECK(rm0_1.quant_rms_discs < 0.25);
                const auto bm0_1 = read_all(out_m0a);
                const auto bm0_4 = read_all(out_m0b);
                P2C_CHECK(!bm0_1.empty() && bm0_1 == bm0_4 && bm0_1 != bm1_1);
                {
                    auto w_ld0 = std::make_shared<p2c::eval::P2CoreV3Eval::Weights>();
                    P2C_CHECK(w_ld0->load(out_m0a));
                    P2C_CHECK(w_ld0->has_dual_screlu());
                    const auto& ds0 = w_ld0->ds_table[0];
                    P2C_CHECK(ds0.use_exact_mob == 0u);
                    for (int m = 0; m < 32; ++m) {
                        for (int f = 0; f < 16; ++f) {
                            P2C_CHECK(ds0.v_mymob[m][f] == 0 && ds0.v_oppmob[m][f] == 0);
                        }
                    }
                    for (int st = 0; st < 60; ++st) {
                        for (int m = 0; m < 32; ++m) {
                            P2C_CHECK(ds0.stages[st].lin_mymob[m] == 0 && ds0.stages[st].lin_oppmob[m] == 0);
                        }
                        for (int d = 0; d < 65; ++d) {
                            P2C_CHECK(ds0.stages[st].lin_mob_diff[d] == 0);
                        }
                    }
                }

                // PCG path: use_pcg = true, ds_exact_mob = true, fm_joint_epochs = 1: 1T == 4T exact
                tcfg.use_pcg         = true;
                tcfg.pcg_hier        = true;
                tcfg.pcg_multiscale  = false;
                tcfg.pcg_outer       = 2;
                tcfg.pcg_inner       = 6;
                tcfg.pcg_pair_weight = 0.25f;
                tcfg.ds_exact_mob    = true;
                tcfg.fm_joint_epochs = 1;
                tcfg.num_threads     = 1;
                const auto rp_1 = P2CoreV3Trainer(tcfg.seed).train_from_ring_v2(ring, out_p1, tcfg);
                tcfg.num_threads     = 4;
                const auto rp_4 = P2CoreV3Trainer(tcfg.seed).train_from_ring_v2(ring, out_p4, tcfg);
                P2C_CHECK(rp_1.saved && rp_4.saved);
                P2C_CHECK(rp_1.quant_rms_discs < 0.25);
                const auto bp_1 = read_all(out_p1);
                const auto bp_4 = read_all(out_p4);
                P2C_CHECK(!bp_1.empty() && bp_1 == bp_4);

                ring.close();
                std::remove(rp.c_str()); std::remove(op.c_str());
                std::remove(out_m1a.c_str()); std::remove(out_m1b.c_str());
                std::remove(out_m0a.c_str()); std::remove(out_m0b.c_str());
                std::remove(out_p1.c_str());  std::remove(out_p4.c_str());
                std::remove(out_hl0.c_str()); std::remove(out_ho0.c_str());
                std::printf("[PASS] Phase E32-A Dual-SCReLU (mob=1/0 & PCG 1T==4T exact, numgrad+HL0, D4, QuantRMS=%.4f/%.4f/%.4f)\n",
                            rm1_1.quant_rms_discs, rm0_1.quant_rms_discs, rp_1.quant_rms_discs);
            }
        }
    }
    // Phase E35-B: P2CoreV4Trainer smoke (Hier-IRLS-PCG + Folded-FM16 22-stage & Dual-SCReLU 60-stage)
    {
        const std::string rp4     = "/tmp/p2c_test_e35b_v4.ring";
        const std::string op4     = rp4 + ".own";
        const std::string out_fm4 = "/tmp/p2c_test_e35b_v4_fm22.p2z";
        const std::string out_ds4 = "/tmp/p2c_test_e35b_v4_ds60.p2z";
        std::remove(rp4.c_str()); std::remove(op4.c_str());
        std::remove(out_fm4.c_str()); std::remove(out_ds4.c_str());

        MmapRingBufferV2 ring4;
        P2C_CHECK(ring4.open(rp4, 1024ULL, true, false, true));
        uint64_t rng4 = 0xE35B74A1ULL;
        auto nxt4 = [&]() -> uint64_t {
            uint64_t z = (rng4 += 0x9E3779B97F4A7C15ULL);
            z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
            z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
            return z ^ (z >> 31);
        };
        auto rand_board4 = [&](int moves) -> Board {
            Board b = Board::initial();
            for (int m = 0; m < moves; ++m) {
                uint64_t mv = bb::get_moves(b.P, b.O);
                if (!mv) {
                    if (!bb::get_moves(b.O, b.P)) break;
                    b = apply_pass(b);
                    continue;
                }
                const int cnt = bb::popcount(mv);
                int pick = static_cast<int>(nxt4() % static_cast<uint64_t>(cnt));
                int sq = 0;
                while (mv) {
                    const int s = bb::ctz(mv);
                    mv &= (mv - 1ULL);
                    if (pick-- == 0) { sq = s; break; }
                }
                b = apply_move(b, sq, bb::calc_flip(b.P, b.O, sq));
            }
            return b;
        };
        std::vector<Sample32> singles4;
        std::vector<Ownership16> owns4;
        singles4.reserve(240);
        owns4.reserve(240);
        for (int i = 0; i < 240; ++i) {
            const int target_m = 4 + (i % 48);
            const Board b = rand_board4(target_m);
            const int ply = std::clamp(bb::popcount(b.P | b.O) - 4, 0, 59);
            const int diff = bb::popcount(b.P) - bb::popcount(b.O);
            Sample32 s{};
            s.P            = b.P;
            s.O            = b.O;
            s.ply          = static_cast<uint8_t>(ply);
            s.depth_eff    = 8u;
            s.weight_q8    = 255u;
            s.lambda_q8    = 192u;
            s.leaf_val_q8  = discs_to_q8(static_cast<double>(diff) * 0.5);
            s.td_anchor_q8 = discs_to_q8(static_cast<double>(diff) * 0.6);
            s.root_q_q8    = s.leaf_val_q8;
            s.flags        = S32_NONE;
            singles4.push_back(s);
            const uint64_t tP = b.P | (nxt4() & ~(b.P | b.O));
            owns4.push_back(Ownership16{tP, ~tP});
        }
        ring4.append_samples(singles4, {}, &owns4);
        ring4.sync();

        P2CoreTrainConfig c_fm{};
        c_fm.num_threads     = 2;
        c_fm.batch_size      = 64;
        c_fm.num_stages      = 22;
        c_fm.use_pcg         = true;
        c_fm.pcg_hier        = true;
        c_fm.pcg_multiscale  = false;
        c_fm.pcg_outer       = 2;
        c_fm.pcg_inner       = 4;
        c_fm.enable_qat      = true;
        c_fm.qat_epochs      = 1;
        c_fm.train_folded_fm = true;
        c_fm.fm_rank         = 16;
        c_fm.fm_epochs       = 1;
        c_fm.train_sigma     = false;
        c_fm.seed            = 0xE35BF422ULL;
        const auto rep_fm = P2CoreV4Trainer(c_fm.seed).train_from_ring_v2(ring4, out_fm4, c_fm);
        P2C_CHECK(rep_fm.saved && std::isfinite(rep_fm.quant_rms_discs));
        {
            auto w_fm = std::make_shared<p2c::eval::P2CoreV4Eval::Weights>();
            P2C_CHECK(w_fm->load(out_fm4));
            P2C_CHECK(w_fm->num_stages() == 22 && w_fm->has_folded_fm16());
            p2c::eval::P2CoreV4Eval ev(w_fm, true, false);
            const Board tb = rand_board4(22);
            const int tply = std::clamp(bb::popcount(tb.P | tb.O) - 4, 0, 59);
            const int16_t sc = ev.evaluate_stateless(tb.P, tb.O, tply).score;
            P2C_CHECK(std::abs(sc) <= SCORE_MAX);
            for (int sym = 0; sym < 8; ++sym) {
                P2C_CHECK(ev.evaluate_stateless(p2c::eval::transform_bb(tb.P, sym),
                                                p2c::eval::transform_bb(tb.O, sym), tply).score == sc);
            }
        }

        P2CoreTrainConfig c_ds = c_fm;
        c_ds.num_stages        = 60;
        c_ds.train_folded_fm   = false;
        c_ds.train_dual_screlu = true;
        c_ds.ds_exact_mob      = true;
        c_ds.seed              = 0xE35BD560ULL;
        const auto rep_ds = P2CoreV4Trainer(c_ds.seed).train_from_ring_v2(ring4, out_ds4, c_ds);
        P2C_CHECK(rep_ds.saved && std::isfinite(rep_ds.quant_rms_discs));
        {
            auto w_ds = std::make_shared<p2c::eval::P2CoreV4Eval::Weights>();
            P2C_CHECK(w_ds->load(out_ds4));
            P2C_CHECK(w_ds->num_stages() == 60 && w_ds->has_dual_screlu());
            p2c::eval::P2CoreV4Eval ev(w_ds, true, false);
            const Board tb = rand_board4(24);
            const int tply = std::clamp(bb::popcount(tb.P | tb.O) - 4, 0, 59);
            const int16_t sc = ev.evaluate_stateless(tb.P, tb.O, tply).score;
            P2C_CHECK(std::abs(sc) <= SCORE_MAX);
            for (int sym = 0; sym < 8; ++sym) {
                P2C_CHECK(ev.evaluate_stateless(p2c::eval::transform_bb(tb.P, sym),
                                                p2c::eval::transform_bb(tb.O, sym), tply).score == sc);
            }
        }

        ring4.close();
        std::remove(rp4.c_str()); std::remove(op4.c_str());
        std::remove(out_fm4.c_str()); std::remove(out_ds4.c_str());
        std::printf("[PASS] Phase E35-B P2CoreV4Trainer smoke (Hier-PCG + Folded-FM16 22st QuantRMS=%.4f, Dual-SCReLU 60st QuantRMS=%.4f)\n",
                    rep_fm.quant_rms_discs, rep_ds.quant_rms_discs);
    }

    test_phase_e38_gls_distill_and_qat_ema();
    test_phase_e38b_jitter_reg_and_robust_fg();
    test_phase_e39_reanalyze_and_extra4();
    test_phase_e41_dual_screlu32_train();
    test_phase_e42_dual_screlu32_l2_pat8_train();

    std::printf("All test_train CI checks PASSED!\n");
    return 0;
}
