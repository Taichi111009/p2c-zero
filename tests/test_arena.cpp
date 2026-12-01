#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <memory>
#include <string>
#include <vector>

#include "arena/arena.hpp"
#include "arena/edax_driver.hpp"
#include "arena/sprt.hpp"
#include "arena/xot.hpp"
#include "core/bitboard_simd.hpp"
#include "core/board.hpp"
#include "core/types.hpp"
#include "eval/eval_baseline.hpp"
#include "eval/eval_l2_hybrid.hpp"
#include "search/mpc.hpp"
#include "train/mpc_calibrator.hpp"
#include "train/quantize.hpp"
#include "train/ring_buffer.hpp"
#include "train/selfplay.hpp"
#include "train/trainer.hpp"

using namespace p2c;
using namespace p2c::arena;
using namespace p2c::eval;
using namespace p2c::search;
using namespace p2c::train;

#define CHECK(cond)                                                                                \
    do {                                                                                           \
        if (!(cond)) {                                                                             \
            std::fprintf(stderr, "CHECK FAILED (%s:%d): %s\n", __FILE__, __LINE__, #cond);         \
            std::exit(1);                                                                          \
        }                                                                                          \
    } while (0)

static void test_pentanomial_sprt() {
    // 1. Strong distribution -> ACCEPT (including zero-variance all-WW case via MLE LLR)
    {
        PentanomialSprt s(SprtConfig{0.0, 15.0, 0.05, 0.05, 600});
        for (int i = 0; i < 150; ++i) {
            s.record_pair(+20, +20); // WW
            if (s.state() == SprtState::ACCEPT) break;
        }
        CHECK(s.state() == SprtState::ACCEPT);
        CHECK(s.llr() >= s.upper_bound());
        CHECK(s.elo() > 0.0);
        std::printf("[PASS] PentanomialSprt ACCEPT (all-WW): games=%d LLR=%.3f Elo=%.1f\n",
                    s.total_games(), s.llr(), s.elo());
    }

    // 2. Weak/losing & equal distributions -> REJECT
    {
        PentanomialSprt s_weak(SprtConfig{0.0, 15.0, 0.05, 0.05, 600});
        for (int i = 0; i < 150; ++i) {
            s_weak.record_pair(-10, -10); // LL
            if (s_weak.state() == SprtState::REJECT) break;
        }
        CHECK(s_weak.state() == SprtState::REJECT);
        CHECK(s_weak.llr() <= s_weak.lower_bound());

        PentanomialSprt s_eq(SprtConfig{0.0, 15.0, 0.05, 0.05, 6000});
        for (int i = 0; i < 2000; ++i) {
            s_eq.record_pair(+4, -4); // WL (score 0.5)
            s_eq.record_pair(+4, +4); // WW
            s_eq.record_pair(-4, -4); // LL
            if (s_eq.state() == SprtState::REJECT) break;
        }
        CHECK(s_eq.state() == SprtState::REJECT);
        std::printf("[PASS] PentanomialSprt REJECT: weak_games=%d (LLR=%.3f), eq_games=%d (LLR=%.3f)\n",
                    s_weak.total_games(), s_weak.llr(), s_eq.total_games(), s_eq.llr());
    }

    // 3. Small max_games with balanced/inconclusive results -> INCONCLUSIVE
    {
        PentanomialSprt s_inc(SprtConfig{0.0, 15.0, 0.05, 0.05, 20});
        for (int i = 0; i < 10; ++i) {
            if ((i & 1) == 0) s_inc.record_pair(+4, -4); // WL/DD bucket
            else              s_inc.record_pair(0, 0);   // DD
        }
        CHECK(s_inc.total_games() == 20);
        CHECK(s_inc.state() == SprtState::INCONCLUSIVE);
        std::printf("[PASS] PentanomialSprt INCONCLUSIVE: games=%d Elo=%.1f +/-%.1f\n",
                    s_inc.total_games(), s_inc.elo(), s_inc.elo_ci95());
    }
}

static std::vector<XotOpening> test_xot_openings() {
    auto openings = load_xot_openings("data/xot_openings.txt");
    CHECK(openings.size() == 300);

    for (const auto& op : openings) {
        CHECK(op.ply == 8);
        CHECK(op.moves.size() == 8);
        XotOpening rep{};
        CHECK(replay_opening_line(op.line, rep));
        CHECK(rep.ply == 8);
        CHECK(rep.board.P == op.board.P);
        CHECK(rep.board.O == op.board.O);
    }
    std::printf("[PASS] XOT opening suite: %zu openings verified (8-ply legal replay exact)\n",
                openings.size());
    return openings;
}

static void test_mpc_calibrator(const std::vector<XotOpening>& openings) {
    const std::string csv_path = "/tmp/p2c_test_mpc_cal.csv";
    std::remove(csv_path.c_str());

    // Roll out deterministic midgame pool across ply buckets from XOT openings
    std::vector<TrainingSample> pool;
    pool.reserve(4096);
    for (size_t i = 0; i < openings.size() && pool.size() < 4000; ++i) {
        Board b = openings[i].board;
        int ply = openings[i].ply;
        uint64_t rng_st = 0x12345ULL + static_cast<uint64_t>(i) * 97ULL;
        for (int step = 0; step < 44; ++step) {
            const uint64_t m = bb::get_moves(b.P, b.O);
            if (!m) {
                if (!bb::get_moves(b.O, b.P)) break;
                b = apply_pass(b);
                continue;
            }
            TrainingSample s{};
            s.P   = b.P;
            s.O   = b.O;
            s.ply = static_cast<uint8_t>(ply);
            pool.push_back(s);

            rng_st = rng_st * 6364136223846793005ULL + 1ULL;
            const int cnt = bb::popcount(m);
            const int pick = static_cast<int>((rng_st >> 32) % static_cast<uint64_t>(cnt));
            uint64_t mm = m;
            for (int k = 0; k < pick; ++k) mm &= (mm - 1);
            const int sq = bb::ctz(mm);
            b = apply_move(b, sq, bb::calc_flip(b.P, b.O, sq));
            ++ply;
        }
    }

    MpcCalibConfig mcfg{};
    mcfg.max_depth          = 6;
    mcfg.samples_per_bucket = 24;
    mcfg.num_threads        = 4;
    mcfg.tt_mb_per_thread   = 8;

    MpcTable tbl_mem;
    const auto cr = calibrate_mpc(MobilityEval{}, pool, csv_path, mcfg, &tbl_mem);
    CHECK(cr.saved);
    CHECK(cr.pairs_fitted > 0);

    MpcTable tbl_disk;
    CHECK(load_calibrated_mpc(csv_path, tbl_disk));
    for (int pb = 0; pb < MpcTable::kNumBuckets; ++pb) {
        const int test_ply = pb * 10 + 4;
        for (int d = 3; d <= 6; ++d) {
            MpcEntry e{};
            CHECK(tbl_disk.get_entry(test_ply, d, e));
            CHECK(e.a > 0.1f);
            CHECK(e.sigma >= 64.0f);
        }
        CHECK(tbl_disk.mean_leaf_sigma(pb) >= 64.0f);
    }
    std::remove(csv_path.c_str());

    std::printf("[PASS] MPC Calibrator roundtrip (d=3..6): pairs_fitted=%d nodes=%llu (%.2fs)\n",
                cr.pairs_fitted, static_cast<unsigned long long>(cr.nodes), cr.elapsed_sec);
}

static void test_e2e_gen0_to_gen1_vs_null(const std::vector<XotOpening>& openings) {
    const std::string ring_path = "/tmp/p2c_test_e2e.ring";
    const std::string p2z_path  = "/tmp/p2c_test_e2e.p2z";
    std::remove(ring_path.c_str());
    std::remove(p2z_path.c_str());

    // 1. Gen 0 self-play (1200 games, 4 threads)
    MmapRingBuffer ring;
    CHECK(ring.open(ring_path, 100000, true));

    SelfPlayConfig sp_cfg{};
    sp_cfg.num_threads          = 4;
    sp_cfg.num_games            = 1200;
    sp_cfg.tt_mb_per_thread     = 8;
    sp_cfg.gen0_bootstrap       = true;
    sp_cfg.endgame_empties      = 10;
    sp_cfg.opening_random_plies = 8;
    sp_cfg.gen_id               = 0;
    sp_cfg.seed                 = 0xE2E00001ULL;

    const auto sp_st = run_selfplay(NullEval{}, nullptr, ring, sp_cfg);
    CHECK(sp_st.games_completed == 1200);
    CHECK(ring.size() > 30000);

    // 2. Train Cand B(32->8) for 160 steps (120 FP32 + 40 QAT)
    L2HybridTrainer<8> trainer(0xB2E2E001ULL);
    TrainConfig tcfg{};
    tcfg.batch_size     = 256;
    tcfg.num_threads    = 4;
    tcfg.lr             = 0.5f;
    tcfg.lambda         = 0.0f;
    tcfg.bellman_weight = 0.0f;

    BatchMetrics last_m{};
    for (int s = 0; s < 160; ++s) {
        tcfg.qat_enabled = (s >= 120);
        auto batch = p2c::train::detail::sample_batch_from_ring(
            ring, static_cast<size_t>(tcfg.batch_size), 0x7000ULL + static_cast<uint64_t>(s) * 131ULL
        );
        last_m = trainer.train_step(batch, tcfg);
    }

    // 3. Export & verify INT8 Quantization Gate
    auto val_items = p2c::train::detail::sample_batch_from_ring(ring, 1500, 0x91919ULL);
    std::vector<TrainingSample> val_samples;
    val_samples.reserve(val_items.size());
    for (const auto& it : val_items) val_samples.push_back(it.sample);

    const auto qrep = verify_quantization_gate_cand_b(trainer, val_samples, p2z_path, 0.75, 4.00);
    std::printf("[INFO] QuantGate CandB-8: n=%zu FP32_RMS=%.4f Max=%.4f | QAT_RMS=%.4f Max=%.4f | RMSE=%.2f\n",
                qrep.num_positions, qrep.rms_err_discs, qrep.max_err_discs,
                qrep.qat_rms_discs, qrep.qat_max_discs, last_m.rmse_discs);
    CHECK(qrep.passed);

    // 4. Play 20-pair (40-game) XOT Arena: Gen 1 Cand B(32->8) vs NullEval at d=3
    auto gen1_w = std::make_shared<L2HybridEval<8>::Weights>();
    CHECK(gen1_w->load_p2z(p2z_path));
    L2HybridEval<8> gen1_eval(gen1_w);

    ArenaConfig acfg{};
    acfg.depth           = 3;
    acfg.endgame_empties = 10;
    acfg.num_threads     = 4;
    acfg.tt_mb           = 8;
    acfg.smp             = false;
    acfg.sprt.max_games  = 40; // 20 pairs

    const auto ar = run_xot_arena(gen1_eval, nullptr, NullEval{}, nullptr, openings, acfg);
    std::printf("[PASS] Tabula-rasa E2E (Gen0->Train160->Gen1 vs NullEval d=3): RMSE=%.2f QAT_RMS=%.4f | %s\n",
                last_m.rmse_discs, qrep.qat_rms_discs, ar.sprt.format_summary().c_str());

    CHECK(ar.sprt.total_games() > 0);
    CHECK(ar.sprt.mean_score() >= 0.60);
    CHECK(ar.sprt.avg_disc_diff() > 5.0);

    ring.close();
    std::remove(ring_path.c_str());
    std::remove(p2z_path.c_str());
}

static void test_edax_protocol_smoke(const std::vector<XotOpening>& openings) {
    const std::string edax_bin = "/home/ubuntu/edax-reversi/bin/lEdax-armv8.2-a";
    if (!EdaxProcess::is_available(edax_bin)) {
        std::printf("[SKIP] Edax 4.7 binary not present at %s\n", edax_bin.c_str());
        return;
    }

    EdaxBenchConfig cfg{};
    cfg.edax_bin        = edax_bin;
    cfg.edax_level      = 1;
    cfg.num_pairs       = 12; // 24 games covering pass-sync & endgame
    cfg.engine_depth    = 2;
    cfg.endgame_empties = 8;
    cfg.num_threads     = 4;
    cfg.tt_mb           = 8;

    const auto res = run_edax_benchmark(MobilityEval{}, nullptr, openings, cfg);
    CHECK(res.available);
    CHECK(res.games == 24);
    CHECK(res.protocol_errors == 0);
    CHECK(res.pass_syncs > 0);
    std::printf("[PASS] Edax 4.7 GTP smoke (-l 1, book=off): Games=%d W=%d D=%d L=%d | WR=%.1f%% AvgDiff=%+.2f pass_syncs=%d (%.2fs)\n",
                res.games, res.wins, res.draws, res.losses,
                res.win_rate * 100.0, res.avg_disc_diff, res.pass_syncs, res.elapsed_sec);
}

int main() {
    test_pentanomial_sprt();
    const auto openings = test_xot_openings();
    test_mpc_calibrator(openings);
    test_e2e_gen0_to_gen1_vs_null(openings);
    test_edax_protocol_smoke(openings);
    std::printf("ALL ARENA / E2E TESTS PASSED.\n");
    return 0;
}
