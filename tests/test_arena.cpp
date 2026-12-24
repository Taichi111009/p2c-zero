#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <memory>
#include <sstream>
#include <string>
#include <vector>

#include "arena/arena.hpp"
#include "arena/edax_driver.hpp"
#include "arena/spsa.hpp"
#include "arena/sprt.hpp"
#include "arena/xot.hpp"
#include "core/bitboard_simd.hpp"
#include "core/board.hpp"
#include "core/types.hpp"
#include "eval/endgame_mo.hpp"
#include "eval/eval_baseline.hpp"
#include "eval/eval_eofm.hpp"
#include "eval/eval_l2_hybrid.hpp"
#include "eval/eval_p2core.hpp"
#include "search/mpc.hpp"
#include "train/fastgate_calibrator.hpp"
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

    // 4. All-draw small sample CI regularization & LLR sign/monotonicity
    {
        PentanomialSprt s_dd(SprtConfig{0.0, 15.0, 0.05, 0.05, 100});
        for (int i = 0; i < 5; ++i) s_dd.record_pair(0, 0); // DD -> {0,0,5,0,0}
        CHECK(s_dd.elo_ci95() > 10.0);

        PentanomialSprt s_ww5(SprtConfig{0.0, 15.0, 0.05, 0.05, 200});
        for (int i = 0; i < 5; ++i) s_ww5.record_pair(+10, +10); // WW
        const double l_ww5 = s_ww5.llr();
        CHECK(l_ww5 > 0.0);
        for (int i = 0; i < 5; ++i) s_ww5.record_pair(+10, +10);
        CHECK(s_ww5.llr() > l_ww5);

        PentanomialSprt s_ll5(SprtConfig{0.0, 15.0, 0.05, 0.05, 200});
        for (int i = 0; i < 5; ++i) s_ll5.record_pair(-10, -10); // LL
        CHECK(s_ll5.llr() < 0.0);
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

    // 1. Gen 0 self-play (2000 games, 4 threads)
    MmapRingBuffer ring;
    CHECK(ring.open(ring_path, 150000, true));

    SelfPlayConfig sp_cfg{};
    sp_cfg.num_threads          = 4;
    sp_cfg.num_games            = 2000;
    sp_cfg.tt_mb_per_thread     = 8;
    sp_cfg.gen0_bootstrap       = true;
    sp_cfg.endgame_empties      = 10;
    sp_cfg.opening_random_plies = 8;
    sp_cfg.gen_id               = 0;
    sp_cfg.seed                 = 0xE2E00001ULL;

    const auto sp_st = run_selfplay(NullEval{}, nullptr, ring, sp_cfg);
    CHECK(sp_st.games_completed == 2000);
    CHECK(ring.size() > 50000);

    // 2. Train Cand B(32->8) for 200 steps (150 FP32 + 50 QAT)
    L2HybridTrainer<8> trainer(0xB2E2E001ULL);
    TrainConfig tcfg{};
    tcfg.batch_size     = 256;
    tcfg.num_threads    = 4;
    tcfg.lr             = 0.5f;
    tcfg.lambda         = 0.0f;
    tcfg.bellman_weight = 0.0f;

    BatchMetrics last_m{};
    for (int s = 0; s < 200; ++s) {
        tcfg.qat_enabled = (s >= 150);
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

    const auto qrep = verify_quantization_gate_cand_b(trainer, val_samples, p2z_path);
    std::printf("[INFO] QuantGate CandB-8: n=%zu FP32_RMS=%.4f Max=%.4f | QAT_RMS=%.4f Max=%.4f | RMSE=%.2f\n",
                qrep.num_positions, qrep.rms_err_discs, qrep.max_err_discs,
                qrep.qat_rms_discs, qrep.qat_max_discs, last_m.rmse_discs);
    CHECK(qrep.passed);

    // 4. Play 30-pair (60-game) XOT Arena: Gen 1 Cand B(32->8) vs NullEval at d=3
    auto gen1_w = std::make_shared<L2HybridEval<8>::Weights>();
    CHECK(gen1_w->load_p2z(p2z_path));
    L2HybridEval<8> gen1_eval(gen1_w);

    ArenaConfig acfg{};
    acfg.depth           = 3;
    acfg.endgame_empties = 10;
    acfg.num_threads     = 4;
    acfg.tt_mb           = 8;
    acfg.smp             = false;
    acfg.sprt.max_games  = 60; // 30 pairs

    const auto ar = run_xot_arena(gen1_eval, nullptr, NullEval{}, nullptr, openings, acfg);
    std::printf("[PASS] Tabula-rasa E2E (Gen0->Train200->Gen1 vs NullEval d=3): RMSE=%.2f QAT_RMS=%.4f | %s\n",
                last_m.rmse_discs, qrep.qat_rms_discs, ar.sprt.format_summary().c_str());

    CHECK(ar.sprt.total_games() == 60);
    CHECK(ar.sprt.mean_score() >= 0.55);
    CHECK(ar.sprt.avg_disc_diff() > 0.0);

    ring.close();
    std::remove(ring_path.c_str());
    std::remove(p2z_path.c_str());
}

static void test_cand_a_phase2_e2e_promotion(const std::vector<XotOpening>& openings) {
    const std::string ring_path = "/tmp/p2c_test_ca_p2.ring";
    const std::string p2z_path  = "/tmp/p2c_test_ca_p2.p2z";
    std::remove(ring_path.c_str());
    std::remove(p2z_path.c_str());

    MmapRingBuffer ring;
    CHECK(ring.open(ring_path, 60000, true));

    // Gen 0 bootstrap (500 games) -> Phase 1 linear fit (30 steps)
    SelfPlayConfig sp0{};
    sp0.num_threads          = 4;
    sp0.num_games            = 500;
    sp0.tt_mb_per_thread     = 8;
    sp0.gen0_bootstrap       = true;
    sp0.endgame_empties      = 10;
    sp0.opening_random_plies = 8;
    sp0.seed                 = 0xCA400001ULL;
    const auto st0 = run_selfplay(NullEval{}, nullptr, ring, sp0);
    CHECK(st0.games_completed == 500);

    FusedNTupleTrainer trainer(false);
    trainer.init_phase0_zero();

    TrainConfig tcfg{};
    tcfg.batch_size        = 256;
    tcfg.num_threads       = 4;
    tcfg.ply_smooth_lambda = 0.01f;

    for (int s = 0; s < 30; ++s) {
        tcfg.qat_enabled = (s >= 22);
        tcfg.lr          = tcfg.qat_enabled ? 0.20f : 0.40f;
        auto batch = p2c::train::detail::sample_batch_from_ring(
            ring, static_cast<size_t>(tcfg.batch_size), 0x8000ULL + static_cast<uint64_t>(s) * 97ULL
        );
        trainer.train_step(batch, tcfg);
    }
    auto p1_w = export_weights_cand_a(trainer);
    CHECK(p1_w->save_p2z(p2z_path, false));

    auto p1_reload = std::make_shared<FusedNTupleEval::Weights>();
    {
        bool nl_check = true;
        CHECK(p1_reload->load_p2z(p2z_path, &nl_check) && nl_check == false);
        FusedNTupleEval p1_ev(p1_reload, false);

        SelfPlayConfig sp1{};
        sp1.num_threads          = 4;
        sp1.num_games            = 300;
        sp1.tt_mb_per_thread     = 8;
        sp1.gen0_bootstrap       = false;
        sp1.search_depth         = 2;
        sp1.endgame_empties      = 10;
        sp1.opening_random_plies = 8;
        sp1.gen_id               = 1;
        sp1.seed                 = 0xCA400002ULL;
        const auto st1 = run_selfplay(p1_ev, nullptr, ring, sp1);
        CHECK(st1.games_completed == 300);
    }

    // Merge Phase 2 (preserving linear weights) + train nonlinear SDOT on recent 18k window
    trainer.init_phase2_nonlinear(0x94A5E2ULL, false);
    trainer.set_use_nonlinear(true);
    tcfg.batch_size     = 256;
    tcfg.lambda         = 0.55f;
    tcfg.bellman_weight = 0.05f;
    BatchMetrics last_m{};
    for (int s = 0; s < 50; ++s) {
        tcfg.qat_enabled = (s >= 38);
        tcfg.lr          = tcfg.qat_enabled ? 0.10f : 0.20f;
        auto batch = p2c::train::detail::sample_batch_from_ring(
            ring, static_cast<size_t>(tcfg.batch_size), 0x9000ULL + static_cast<uint64_t>(s) * 97ULL, 18000
        );
        last_m = trainer.train_step(batch, tcfg);
    }

    auto val_items = p2c::train::detail::sample_batch_from_ring(ring, 1500, 0xCAFEULL, 18000);
    std::vector<TrainingSample> val_samples;
    val_samples.reserve(val_items.size());
    for (const auto& it : val_items) val_samples.push_back(it.sample);

    const auto qrep = verify_quantization_gate_cand_a(trainer, val_samples, p2z_path);
    CHECK(qrep.passed);
    CHECK(qrep.qat_rms_discs <= 0.02);
    CHECK(qrep.qat_max_discs <= 0.05);

    auto w = std::make_shared<FusedNTupleEval::Weights>();
    bool file_nonlin = false;
    CHECK(w->load_p2z(p2z_path, &file_nonlin));
    CHECK(file_nonlin == true);
    FusedNTupleEval ev(w, file_nonlin);
    FusedNTupleEval p1_ev(p1_reload, false);

    ArenaConfig acfg{};
    acfg.depth           = 3;
    acfg.endgame_empties = 10;
    acfg.num_threads     = 4;
    acfg.tt_mb           = 8;
    acfg.sprt.max_games  = 20; // 10 pairs Phase 2 (nonlin=1) vs Phase 1 (nonlin=0)

    const auto ar = run_xot_arena(ev, nullptr, p1_ev, nullptr, openings, acfg);
    CHECK(ar.sprt.total_games() == 20);
    std::printf("[PASS] CandA Phase2 E2E (Linear+Merge+QAT Gate PASS, nonlin=1): RMSE=%.2f FP32_RMS=%.4f QAT_RMS=%.4f | %s\n",
                last_m.rmse_discs, qrep.rms_err_discs, qrep.qat_rms_discs, ar.sprt.format_summary().c_str());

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

static void test_nonreg_gate_and_phase4_schedule() {
    GateMode gm = GateMode::Strict;
    CHECK(parse_gate_mode("strict", gm) && gm == GateMode::Strict);
    CHECK(parse_gate_mode("nonreg", gm) && gm == GateMode::NonReg);
    CHECK(parse_gate_mode("continuous", gm) && gm == GateMode::Continuous);
    CHECK(std::string(gate_mode_name(GateMode::Continuous)) == "continuous");
    CHECK(!parse_gate_mode("unknown", gm));
    CHECK(should_promote(GateMode::Continuous, 4, SprtState::REJECT, -50.0));

    const auto sc_s3 = sprt_config_for_evolve(GateMode::Strict, 3, 600);
    CHECK(sc_s3.elo0 == 0.0 && sc_s3.elo1 == 15.0 && sc_s3.max_games == 1000);

    const auto sc_n1 = sprt_config_for_evolve(GateMode::NonReg, 1, 600);
    CHECK(sc_n1.elo0 == 0.0 && sc_n1.elo1 == 15.0 && sc_n1.max_games == 600);

    const auto sc_n2 = sprt_config_for_evolve(GateMode::NonReg, 2, 600);
    CHECK(sc_n2.elo0 == -10.0 && sc_n2.elo1 == 5.0 && sc_n2.max_games == 400);

    const auto sc_n4 = sprt_config_for_evolve(GateMode::NonReg, 4, 600);
    CHECK(sc_n4.elo0 == -10.0 && sc_n4.elo1 == 5.0 && sc_n4.max_games == 400);

    // Strict promotion rules
    CHECK(should_promote(GateMode::Strict, 2, SprtState::ACCEPT, +10.0));
    CHECK(!should_promote(GateMode::Strict, 2, SprtState::INCONCLUSIVE, +10.0));
    CHECK(!should_promote(GateMode::Strict, 2, SprtState::REJECT, -15.0));

    // Non-regression promotion rules (default nonreg_min_elo = 5.0; ACCEPT unconditional)
    CHECK(should_promote(GateMode::NonReg, 2, SprtState::ACCEPT, +10.0));
    CHECK(should_promote(GateMode::NonReg, 2, SprtState::ACCEPT, -0.5));
    CHECK(should_promote(GateMode::NonReg, 2, SprtState::INCONCLUSIVE, +10.0));
    CHECK(should_promote(GateMode::NonReg, 4, SprtState::INCONCLUSIVE, +5.0));
    CHECK(!should_promote(GateMode::NonReg, 4, SprtState::INCONCLUSIVE, +4.9));
    CHECK(!should_promote(GateMode::NonReg, 2, SprtState::INCONCLUSIVE, 0.0));
    CHECK(!should_promote(GateMode::NonReg, 2, SprtState::INCONCLUSIVE, -0.5));
    CHECK(!should_promote(GateMode::NonReg, 2, SprtState::REJECT, -15.0));
    CHECK(should_promote(GateMode::NonReg, 2, SprtState::INCONCLUSIVE, +2.5, 2.0));

    // Verify all 8 Phase E10-B (d=3..10) eg_d2 shallow pairs: (1,3),(2,4),(3,5),(2,6),(3,7),(4,8),(5,9),(4,10)
    constexpr int expected_ds[8] = {1, 2, 3, 2, 3, 4, 5, 4};
    for (int d = 3; d <= 10; ++d) {
        CHECK(eg_d2_shallow_depth(d) == expected_ds[d - 3]);
    }
    std::printf("[PASS] NonReg/Continuous gate & Phase 4 (d=3..10 eg_d2) verification\n");
}

static void test_continuous_and_init_fp_cli_smoke() {
    namespace fs = std::filesystem;
    const std::string src_fp  = "/tmp/p2c_test_init_src.p2zfp";
    const std::string workdir = "/tmp/p2c_test_init_wd";
    fs::remove(src_fp);
    fs::remove_all(workdir);

    CHECK(fs::exists("./build/p2c_zero"));

    // Save an untrained/tiny CandB-8 FP32 checkpoint and launch evolve with --init-fp & continuous mode
    {
        L2HybridTrainer<8> tr(0x114514ULL);
        CHECK(save_checkpoint_cand_b(tr, src_fp));
    }

    const std::string cmd =
        "./build/p2c_zero evolve --model cand_b8 --workdir " + workdir +
        " --init-fp " + src_fp +
        " --gate-mode continuous --treestrap --treestrap-min-depth 2 --treestrap-max-game 80"
        " --opening-min 4 --opening-max 14 --p4-gen 0 --p4-depth 3 --p4-endgame 8"
        " --games-per-gen 12 --train-steps 4 --batch 64 --ring-cap 20000 --max-gens 2 --threads 4"
        " > /dev/null";
    const int rc = std::system(cmd.c_str());
    CHECK(rc == 0);
    CHECK(fs::exists(workdir + "/champion.p2z"));
    CHECK(fs::exists(workdir + "/champion.p2zfp"));
    CHECK(fs::exists(workdir + "/state.txt"));
    CHECK(fs::exists(workdir + "/evolution_log.csv"));

    std::ifstream ifs(workdir + "/evolution_log.csv");
    std::string all_log((std::istreambuf_iterator<char>(ifs)), std::istreambuf_iterator<char>());
    CHECK(all_log.find("CONTINUOUS_UPDATE") != std::string::npos);

    fs::remove(src_fp);
    fs::remove_all(workdir);
    std::printf("[PASS] --init-fp + --gate-mode continuous + --treestrap CLI E2E smoke\n");
}

static void test_mpc_calib_excludes_treestrap(const std::vector<XotOpening>& openings) {
    namespace fs = std::filesystem;
    const std::string ring_path = "/tmp/p2c_test_mpc_ts.ring";
    const std::string csv_path  = "/tmp/p2c_test_mpc_ts.csv";
    fs::remove(ring_path);
    fs::remove(csv_path);

    MmapRingBuffer ring;
    CHECK(ring.open(ring_path, 4096ULL, true));

    // Populate 100 playable root midgame boards + 500 TreeStrap internal-node entries
    std::vector<TrainingSample> root_vec;
    std::vector<TrainingSample> ts_vec;
    for (size_t i = 0; i < 100; ++i) {
        Board b = openings[i % openings.size()].board;
        int ply = openings[i % openings.size()].ply;
        uint64_t m = bb::get_moves(b.P, b.O);
        for (int k = 0; k < 6 && m != 0ULL; ++k) {
            int sq = bb::ctz(m);
            b = apply_move(b, sq, bb::calc_flip(b.P, b.O, sq));
            ++ply;
            m = bb::get_moves(b.P, b.O);
        }
        TrainingSample rs{};
        rs.P = b.P;
        rs.O = b.O;
        rs.ply = static_cast<uint8_t>(ply);
        rs.flags = 0u;
        root_vec.push_back(rs);

        for (int j = 0; j < 5; ++j) {
            TrainingSample ts = rs;
            ts.flags = static_cast<uint8_t>(FLAG_TREESTRAP_NODE | FLAG_BOUND_LOWER);
            ts_vec.push_back(ts);
        }
    }
    ring.append_game(root_vec, -1);
    ring.append_treestrap_samples(ts_vec);

    auto pool = collect_calib_pool(ring, 200, 0xCAFE1234ULL);
    CHECK(pool.size() == 200);
    for (const auto& s : pool) {
        CHECK((s.flags & FLAG_TREESTRAP_NODE) == 0u);
    }

    // Also verify calibrate_mpc directly skips FLAG_TREESTRAP_NODE
    MpcCalibConfig mcfg{};
    mcfg.max_depth = 6;
    mcfg.samples_per_bucket = 16;
    mcfg.num_threads = 2;
    const auto cr = calibrate_mpc(MobilityEval{}, ts_vec, csv_path, mcfg, nullptr);
    CHECK(!cr.saved);
    CHECK(cr.pairs_fitted == 0);

    ring.close();
    fs::remove(ring_path);
    fs::remove(csv_path);
    std::printf("[PASS] MPC Calibrator excludes FLAG_TREESTRAP_NODE from collect_calib_pool & calibrate_mpc\n");
}

static void test_mpc_calib_v2_excludes_ts_and_fork(const std::vector<XotOpening>& openings) {
    namespace fs = std::filesystem;
    const std::string ring_path = "/tmp/p2c_test_mpc_v2_ts_fork.ring";
    fs::remove(ring_path);

    MmapRingBufferV2 ring;
    CHECK(ring.open(ring_path, 512ULL, true));

    std::vector<Sample32> samples;
    for (int i = 0; i < 60; ++i) {
        const Board& b = openings[static_cast<size_t>(i) % openings.size()].board;
        Sample32 s{};
        s.P         = b.P;
        s.O         = b.O;
        s.weight_q8 = 256u;
        s.depth_eff = 6u;
        s.pair_salt = 0u;
        if (i < 12) {
            s.flags = S32_NONE;
            s.lambda_q8 = 128u;
            s.ply = 14u;
        } else if (i < 24) {
            s.flags = S32_OFFPOLICY_TRUNC;
            s.lambda_q8 = S32_LAM_TS_LOWER;
            s.ply = 21u;
        } else if (i < 36) {
            s.flags = S32_OFFPOLICY_TRUNC;
            s.lambda_q8 = S32_LAM_TS_UPPER;
            s.ply = 22u;
        } else if (i < 48) {
            s.flags = S32_OFFPOLICY_TRUNC;
            s.lambda_q8 = S32_LAM_TS_EXACT;
            s.ply = 23u;
        } else {
            s.flags = S32_IS_FORK;
            s.lambda_q8 = 128u;
            s.ply = 24u;
        }
        samples.push_back(s);
    }
    ring.append_samples(samples, {});

    const auto pool = collect_calib_pool_v2(ring, 100, 0xE2801234ULL, 512ULL);
    CHECK(!pool.empty());
    for (const auto& ts : pool) {
        CHECK(ts.ply == 14);
    }

    ring.close();
    fs::remove(ring_path);
    std::printf("[PASS] collect_calib_pool_v2 excludes TreeStrap (LOWER/UPPER/EXACT) & S32_IS_FORK\n");
}

static void test_mpc_d16_and_eg_csv_roundtrip(const std::vector<XotOpening>& openings) {
    namespace fs = std::filesystem;
    for (int e = MpcTable::kEgMpcMinEmpties; e <= MpcTable::kEgMpcMaxEmpties; ++e) {
        const int ds = eg_mpc_shallow_depth(e);
        CHECK(ds >= 1 && ds < e);
        CHECK(((e - ds) & 1) == 0);
    }
    CHECK(MpcTable::kEgMpcMinEmpties == 13);
    CHECK(MpcTable::kEgMpcMaxEmpties == 30);
    CHECK(eg_mpc_shallow_depth(13) == 1);
    CHECK(eg_mpc_shallow_depth(14) == 2);
    CHECK(eg_mpc_shallow_depth(15) == 3);
    CHECK(eg_mpc_shallow_depth(16) == 2);
    CHECK(eg_mpc_shallow_depth(18) == 4);
    CHECK(eg_mpc_shallow_depth(19) == 3);
    CHECK(eg_mpc_shallow_depth(20) == 4);
    CHECK(eg_mpc_shallow_depth(21) == 5);
    CHECK(eg_mpc_shallow_depth(22) == 4);
    CHECK(eg_mpc_shallow_depth(24) == 6);
    CHECK(eg_mpc_shallow_depth(27) == 5);
    CHECK(eg_mpc_shallow_depth(29) == 7);
    CHECK(eg_mpc_shallow_depth(30) == 6);

    std::vector<TrainingSample> pool;
    uint64_t rng = 0xD16E6001ULL;
    auto next_u64 = [&]() -> uint64_t {
        uint64_t z = (rng += 0x9E3779B97F4A7C15ULL);
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
        return z ^ (z >> 31);
    };
    for (size_t i = 0; i < 192 && !openings.empty(); ++i) {
        Board b = openings[i % openings.size()].board;
        int ply = openings[i % openings.size()].ply;
        while (b.empties() >= 14) {
            uint64_t m = bb::get_moves(b.P, b.O);
            if (!m) {
                if (!bb::get_moves(b.O, b.P)) break;
                b = apply_pass(b);
                continue;
            }
            if (b.empties() <= 52) {
                TrainingSample s{};
                s.P = b.P;
                s.O = b.O;
                s.ply = static_cast<uint8_t>(ply);
                pool.push_back(s);
            }
            const int n = bb::popcount(m);
            int pick = static_cast<int>(next_u64() % static_cast<uint64_t>(n));
            int sq = MOVE_NONE;
            while (m) {
                const int s = bb::ctz(m);
                m &= (m - 1);
                if (pick-- == 0) { sq = s; break; }
            }
            b = apply_move(b, sq, bb::calc_flip(b.P, b.O, sq));
            ++ply;
        }
    }

    const std::string csv_path = "/tmp/p2c_test_phase_d_mpc.csv";
    fs::remove(csv_path);

    MpcCalibConfig mcfg{};
    mcfg.max_depth            = 6;
    mcfg.samples_per_bucket   = 16;
    mcfg.num_threads          = 2;
    mcfg.calibrate_endgame    = true;
    mcfg.eg_max_empties       = 16;
    mcfg.eg_samples_per_empty = 64;

    MpcTable cal_mpc;
    const auto cr = calibrate_mpc(MobilityEval{}, pool, csv_path, mcfg, &cal_mpc);
    CHECK(cr.saved);
    CHECK(cr.pairs_fitted > 0);
    CHECK(cr.eg_pairs_fitted > 0);

    MpcTable reloaded;
    CHECK(load_calibrated_mpc(csv_path, reloaded));
    CHECK(reloaded.has_eg_entries());
    for (int pb = 0; pb < MpcTable::kNumBuckets; ++pb) {
        for (int d = 3; d <= MpcTable::kMaxDepth; ++d) {
            MpcEntry me{};
            CHECK(reloaded.get_entry(pb * 10, d, me));
            CHECK(me.valid && me.a > 0.1f && me.sigma > 0.0f);
        }
    }
    for (int e = MpcTable::kEgMpcMinEmpties; e <= MpcTable::kEgMpcMaxEmpties; ++e) {
        MpcEntry ee{};
        CHECK(reloaded.get_eg_entry(e, ee));
        CHECK(ee.valid && ee.a >= 0.849f && ee.a <= 1.151f && std::abs(ee.b) <= 128.1f && ee.sigma > 0.0f);
    }

    // Legacy CSV backward compatibility (no # eg_mpc: rows, only d=3..10 midgame rows)
    MpcTable legacy;
    CHECK(legacy.load_csv("data/mpc_default.csv"));
    CHECK(legacy.has_eg_entries());
    for (int d = 11; d <= MpcTable::kMaxDepth; ++d) {
        MpcEntry me{};
        CHECK(legacy.get_entry(20, d, me));
        CHECK(me.valid && me.sigma > 0.0f);
    }
    for (int e = MpcTable::kEgMpcMinEmpties; e <= MpcTable::kEgMpcMaxEmpties; ++e) {
        MpcEntry ee{};
        CHECK(legacy.get_eg_entry(e, ee));
        CHECK(ee.valid && ee.a > 0.1f && ee.sigma > 0.0f);
    }

    fs::remove(csv_path);
    std::printf("[PASS] MPC d=3..16 & eg_mpc=15..30 CSV roundtrip + legacy compat\n");
}

static Board find_rollout_board(const std::vector<XotOpening>& openings, size_t start_idx, int target_empties, int& out_ply);

static void test_mpc_two_stage_d12_and_d15_recursive_probe(const std::vector<XotOpening>& openings) {
    namespace fs = std::filesystem;
    std::vector<TrainingSample> pool;
    uint64_t rng = 0x2016D120ULL;
    auto next_u64 = [&]() -> uint64_t {
        uint64_t z = (rng += 0x9E3779B97F4A7C15ULL);
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
        return z ^ (z >> 31);
    };
    for (size_t i = 0; i < 160 && !openings.empty(); ++i) {
        Board b = openings[i % openings.size()].board;
        int ply = openings[i % openings.size()].ply;
        while (b.empties() >= 14) {
            uint64_t m = bb::get_moves(b.P, b.O);
            if (!m) {
                if (!bb::get_moves(b.O, b.P)) break;
                b = apply_pass(b);
                continue;
            }
            if (b.empties() <= 52) {
                TrainingSample s{};
                s.P = b.P;
                s.O = b.O;
                s.ply = static_cast<uint8_t>(ply);
                pool.push_back(s);
            }
            const int n = bb::popcount(m);
            int pick = static_cast<int>(next_u64() % static_cast<uint64_t>(n));
            int sq = MOVE_NONE;
            while (m) {
                const int s = bb::ctz(m);
                m &= (m - 1);
                if (pick-- == 0) { sq = s; break; }
            }
            b = apply_move(b, sq, bb::calc_flip(b.P, b.O, sq));
            ++ply;
        }
    }

    const std::string csv_path = "/tmp/p2c_test_two_stage_d12.csv";
    fs::remove(csv_path);

    MpcCalibConfig mcfg{};
    mcfg.max_depth            = 12;
    mcfg.samples_per_bucket   = 16;
    mcfg.high_depth_samples   = 12;
    mcfg.num_threads          = 4;
    mcfg.calibrate_endgame    = true;
    mcfg.eg_max_empties       = 16;
    mcfg.eg_samples_per_empty = 48;

    MpcTable cal_mpc;
    const auto cr = calibrate_mpc(MobilityEval{}, pool, csv_path, mcfg, &cal_mpc);
    CHECK(cr.saved);
    CHECK(cr.pairs_fitted > 0);
    CHECK(cr.eg_pairs_fitted > 0);

    MpcTable reloaded;
    CHECK(load_calibrated_mpc(csv_path, reloaded));
    CHECK(reloaded.has_eg_entries());
    CHECK(reloaded.has_param_mid());
    CHECK(reloaded.has_param_eg());
    for (int pb = 0; pb < MpcTable::kNumBuckets; ++pb) {
        for (int d = 3; d <= MpcTable::kMaxDepth; ++d) {
            MpcEntry me{};
            CHECK(reloaded.get_entry(pb * 10, d, me));
            CHECK(me.valid && me.a == 1.0f && me.b == 0.0f && me.sigma > 0.0f);
        }
    }
    for (int e = MpcTable::kEgMpcMinEmpties; e <= MpcTable::kEgMpcMaxEmpties; ++e) {
        MpcEntry ee{};
        CHECK(reloaded.get_eg_entry(e, ee));
        CHECK(ee.valid && ee.a == 1.0f && ee.b == 0.0f && ee.sigma > 0.0f);
        if (e >= MpcTable::kEgMpcMinEmpties + 2 &&
            eg_mpc_shallow_depth(e) == eg_mpc_shallow_depth(e - 2)) {
            MpcEntry ee_prev{};
            CHECK(reloaded.get_eg_entry(e - 2, ee_prev));
            CHECK(ee.sigma >= ee_prev.sigma);
        }
    }
    CHECK(reloaded.eg_sigma_units(30, 6) > reloaded.eg_sigma_units(16, 2));

    // Verify recursive midgame probe (d=15 -> ds=7 -> ds'=3) terminates cleanly & returns legal move
    TranspositionTable tt(8);
    SearchEngine<MobilityEval> engine(tt, &reloaded, MobilityEval{});

    int ply40 = 0;
    const Board b40 = find_rollout_board(openings, 2, 40, ply40);
    SearchConfig sc15{};
    sc15.max_depth             = 15;
    sc15.endgame_exact_empties = 0;
    sc15.endgame_mpc_empties   = 0;
    sc15.mpc_enabled           = true;
    sc15.mpc_t_base            = 1.55f;
    sc15.time_limit_ms         = 50;
    sc15.num_threads           = 4;
    const auto r15 = engine.search(b40.P, b40.O, ply40, sc15);
    CHECK(std::abs(r15.score) < SCORE_ABORT);
    CHECK(r15.best_move >= 0 && r15.best_move < 64);
    CHECK(((bb::get_moves(b40.P, b40.O) >> r15.best_move) & 1ULL) != 0ULL);

    // Verify 30-empty selective endgame search at empties=29
    int ply29 = 0;
    const Board b29 = find_rollout_board(openings, 4, 29, ply29);
    SearchConfig sc29{};
    sc29.max_depth             = 12;
    sc29.endgame_exact_empties = 20;
    sc29.endgame_mpc_empties   = 30;
    sc29.mpc_enabled           = true;
    sc29.mpc_t_base            = 1.55f;
    sc29.endgame_mpc_t         = 1.85f;
    sc29.time_limit_ms         = 50;
    sc29.num_threads           = 4;
    const auto r29 = engine.search(b29.P, b29.O, ply29, sc29);
    CHECK(!r29.exact_endgame);
    CHECK(std::abs(r29.score) < SCORE_ABORT);
    CHECK(r29.best_move >= 0 && r29.best_move < 64);
    CHECK(((bb::get_moves(b29.P, b29.O) >> r29.best_move) & 1ULL) != 0ULL);

    fs::remove(csv_path);
    std::printf("[PASS] Two-stage d=12 MPC calibration, recursive d=15 probe & 30-empty sel_eg\n");
}

static Board find_rollout_board(const std::vector<XotOpening>& openings, size_t start_idx, int target_empties, int& out_ply) {
    uint64_t rng = 0x5177A001ULL + static_cast<uint64_t>(start_idx) * 131ULL;
    for (size_t off = 0; off < openings.size(); ++off) {
        Board b = openings[(start_idx + off) % openings.size()].board;
        int ply = openings[(start_idx + off) % openings.size()].ply;
        while (b.empties() > target_empties) {
            uint64_t m = bb::get_moves(b.P, b.O);
            if (!m) {
                if (!bb::get_moves(b.O, b.P)) break;
                b = apply_pass(b);
                continue;
            }
            const int n = bb::popcount(m);
            rng = (rng ^ (rng >> 30)) * 0xBF58476D1CE4E5B9ULL + 17ULL;
            int pick = static_cast<int>(rng % static_cast<uint64_t>(n));
            int sq = MOVE_NONE;
            while (m) {
                const int s = bb::ctz(m);
                m &= (m - 1);
                if (pick-- == 0) { sq = s; break; }
            }
            b = apply_move(b, sq, bb::calc_flip(b.P, b.O, sq));
            ++ply;
        }
        if (b.empties() == target_empties && bb::get_moves(b.P, b.O) != 0ULL) {
            out_ply = ply;
            return b;
        }
    }
    out_ply = 60 - target_empties;
    return Board::initial();
}

static void test_endgame_mpc_tt_nonpollution_and_abort(const std::vector<XotOpening>& openings) {
    MpcTable mpc;
    CHECK(mpc.load_csv("data/mpc_default.csv"));

    int ply22 = 0, ply16 = 0, ply25 = 0;
    const Board b22 = find_rollout_board(openings, 0, 22, ply22);
    const Board b16 = find_rollout_board(openings, 5, 16, ply16);
    const Board b25 = find_rollout_board(openings, 11, 25, ply25);

    TranspositionTable shared_tt(8);
    SearchEngine<MobilityEval> engine(shared_tt, &mpc, MobilityEval{});

    // 1. Selective endgame at empties=22 via 4T Lazy SMP
    SearchConfig sc_sel{};
    sc_sel.max_depth             = 10;
    sc_sel.endgame_exact_empties = 14;
    sc_sel.endgame_mpc_empties   = 26;
    sc_sel.endgame_mpc_t         = 1.85f;
    sc_sel.num_threads           = 4;
    sc_sel.mpc_enabled           = true;

    const auto r22 = engine.search(b22.P, b22.O, ply22, sc_sel);
    CHECK(!r22.exact_endgame);
    CHECK(r22.completed_depth == 22);
    CHECK(r22.best_move >= 0 && r22.best_move < 64);
    CHECK(((bb::get_moves(b22.P, b22.O) >> r22.best_move) & 1ULL) != 0ULL);

    // 2. Exact endgame on same TT (and also directly on a subtree child of b22) must remain 100% exact
    SearchConfig sc_ex{};
    sc_ex.max_depth             = 10;
    sc_ex.endgame_exact_empties = 16;
    sc_ex.endgame_mpc_empties   = 0;
    sc_ex.num_threads           = 4;
    sc_ex.mpc_enabled           = true;

    const auto r16 = engine.search(b16.P, b16.O, ply16, sc_ex);
    CHECK(r16.exact_endgame);

    TranspositionTable fresh_tt(8);
    int ref_mv = MOVE_NONE;
    uint64_t ref_nodes = 0;
    const int exact_disc = solve_endgame_nws(b16.P, b16.O, fresh_tt, 1, ref_mv, ref_nodes, 0);
    CHECK(r16.score == exact_disc * SCORE_UNIT);

    // 3. 1ms deadline abort safety on 4T Lazy SMP selective endgame
    SearchConfig sc_abort = sc_sel;
    sc_abort.endgame_mpc_empties = 28;
    sc_abort.time_limit_ms = 1;
    for (int k = 0; k < 5; ++k) {
        const auto ra = engine.search(b25.P, b25.O, ply25, sc_abort);
        CHECK(std::abs(ra.score) < SCORE_ABORT);
        CHECK(ra.best_move >= 0 && ra.best_move < 64);
        CHECK(((bb::get_moves(b25.P, b25.O) >> ra.best_move) & 1ULL) != 0ULL);
    }

    std::printf("[PASS] Endgame MPC 4T SMP, TT exact non-pollution & 1ms abort safety\n");
}

static void test_endgame_mpc_node_reduction(const std::vector<XotOpening>& /*openings*/) {
    MpcTable mpc;
    CHECK(mpc.load_csv("data/mpc_default.csv"));

    TranspositionTable tt(16);
    SearchEngine<MobilityEval> engine(tt, &mpc, MobilityEval{});

    SearchConfig sc_sel{};
    sc_sel.max_depth             = 10;
    sc_sel.endgame_exact_empties = 18;
    sc_sel.endgame_mpc_empties   = 26;
    sc_sel.endgame_mpc_t         = 1.85f;
    sc_sel.num_threads           = 1;
    sc_sel.mpc_enabled           = true;

    SearchConfig sc_exact{};
    sc_exact.max_depth             = 10;
    sc_exact.endgame_exact_empties = 24;
    sc_exact.endgame_mpc_empties   = 0;
    sc_exact.num_threads           = 1;
    sc_exact.mpc_enabled           = true;

    const auto det_openings = generate_xot_openings(64);
    uint64_t sel_nodes = 0;
    uint64_t exact_nodes = 0;
    for (int i = 0; i < 4; ++i) {
        int ply = 0;
        const int target_e = 22 + (i % 3); // 22, 23, 24, 22
        const Board b = find_rollout_board(det_openings, static_cast<size_t>(i * 7 + 3), target_e, ply);

        tt.clear();
        const auto rs = engine.search(b.P, b.O, ply, sc_sel);
        CHECK(!rs.exact_endgame);
        CHECK(rs.completed_depth == target_e);
        CHECK(((bb::get_moves(b.P, b.O) >> rs.best_move) & 1ULL) != 0ULL);
        sel_nodes += rs.nodes;

        tt.clear();
        const auto re = engine.search(b.P, b.O, ply, sc_exact);
        CHECK(re.exact_endgame);
        exact_nodes += re.nodes;
    }

    std::printf("  Endgame MPC node reduction (4 boards, emp 22..24): sel=%llu vs exact=%llu (%.2fx)\n",
                static_cast<unsigned long long>(sel_nodes),
                static_cast<unsigned long long>(exact_nodes),
                static_cast<double>(exact_nodes) / static_cast<double>(std::max<uint64_t>(1, sel_nodes)));
    CHECK(sel_nodes < exact_nodes);
    std::printf("[PASS] Endgame MPC significantly reduces nodes vs exact solver\n");
}

static void test_phase_e2_local_tt_and_egmo() {
    // 1. EndgameMoEval extract_from_ntuple + D4 symmetry invariance + .egmo save/load & corruption rejection
    auto w = std::make_shared<FusedNTupleEval::Weights>();
    w->randomize(0xE22B1234ULL);
    auto mo = EndgameMoEval::extract_from_ntuple(*w);
    CHECK(mo != nullptr && mo->loaded);

    Board test_b = board_from_string(
        "----------------"
        "--OOOO--X-OOOO--"
        "-XXXOXXOXOOOOX--"
        "OOXXXXXOXXXXXXXX"
        "OOOOX--OXXXXXXXX", 'X');
    (void)test_b;
    {
        std::ifstream ifs("data/ffo40_59.pos");
        CHECK(static_cast<bool>(ifs));
        std::string line;
        int checked = 0;
        TranspositionTable tt(32);
        while (std::getline(ifs, line) && checked < 8) {
            if (line.empty() || line[0] == '#') continue;
            std::istringstream iss(line);
            int id = 0, exp_sc = 0;
            std::string b64, exp_mv;
            char side = 'X';
            if (!(iss >> id >> b64 >> side >> exp_sc >> exp_mv)) continue;
            Board fb = board_from_string(b64, side);
            const int emp = fb.empties();
            const int32_t ref_mo = mo->evaluate(fb.P, fb.O, emp);
            for (int sym = 0; sym < 8; ++sym) {
                const uint64_t tP = transform_bb(fb.P, sym);
                const uint64_t tO = transform_bb(fb.O, sym);
                CHECK(mo->evaluate(tP, tO, emp) == ref_mo);
            }

            tt.clear();
            int mv = MOVE_NONE;
            uint64_t nodes = 0;
            const int sc = solve_endgame_nws_smp(fb.P, fb.O, tt, 1, 4, mv, nodes, 0, mo.get(), true);
            CHECK(sc == exp_sc);
            CHECK(mv >= 0 && mv < 64);
            CHECK(((bb::get_moves(fb.P, fb.O) >> mv) & 1ULL) != 0ULL);
            ++checked;
        }
        CHECK(checked == 8);
    }

    const std::string egmo_p = "/tmp/p2c_test_e2.egmo";
    CHECK(mo->save(egmo_p));
    EndgameMoEval mo_reloaded;
    CHECK(mo_reloaded.load(egmo_p) && mo_reloaded.loaded);
    CHECK(mo_reloaded.bias[0] == mo->bias[0] && mo_reloaded.bias[1] == mo->bias[1]);
    CHECK(mo_reloaded.weights[0][123] == mo->weights[0][123]);
    CHECK(mo_reloaded.weights[1][50000] == mo->weights[1][50000]);

    // Corrupt a payload byte and check FNV-1a64 rejection
    {
        std::fstream fs(egmo_p, std::ios::in | std::ios::out | std::ios::binary);
        CHECK(static_cast<bool>(fs));
        fs.seekg(64);
        char c = 0;
        fs.read(&c, 1);
        c ^= 0x5A;
        fs.seekp(64);
        fs.write(&c, 1);
        fs.flush();
    }
    EndgameMoEval mo_bad;
    CHECK(!mo_bad.load(egmo_p));
    std::remove(egmo_p.c_str());
    std::printf("[PASS] Phase E2 LocalEndgameTT + EndgameMoEval FFO #40-47 (4T 8/8 exact) & .egmo checksum\n");
}

static void test_phase_e2_wld_first_proof(const std::vector<XotOpening>& openings) {
    TranspositionTable ex_tt(16);
    Board win_b{}, draw_b{}, loss_b{};
    int win_ply = 0, draw_ply = 0, loss_ply = 0;
    bool got_win = false, got_draw = false, got_loss = false;

    for (size_t idx = 0; idx < 240 && !(got_win && got_draw && got_loss); ++idx) {
        int ply = 0;
        const int target_e = 18 + static_cast<int>(idx % 3); // 18..20 empties
        Board b = find_rollout_board(openings, idx, target_e, ply);
        ex_tt.clear();
        int mv = MOVE_NONE;
        uint64_t n = 0;
        const int sc = solve_endgame_nws(b.P, b.O, ex_tt, 1, mv, n, 0);
        if (!got_win && sc > 0) {
            win_b = b; win_ply = ply; got_win = true;
        } else if (!got_draw && sc == 0) {
            draw_b = b; draw_ply = ply; got_draw = true;
        } else if (!got_loss && sc < 0) {
            loss_b = b; loss_ply = ply; got_loss = true;
        }
    }
    CHECK(got_win && got_draw && got_loss);

    TranspositionTable tt(16);
    SearchEngine<MobilityEval> eng(tt, nullptr, MobilityEval{});
    SearchConfig sc{};
    sc.max_depth             = 8;
    sc.endgame_exact_empties = 12;
    sc.endgame_wld_empties   = 22;
    sc.num_threads           = 4;
    sc.mpc_enabled           = false;

    // 1. WIN position -> WLD proof (exact_endgame=false, completed_depth==empties), score > 0, winning move
    tt.clear();
    const auto rw = eng.search(win_b.P, win_b.O, win_ply, sc);
    CHECK(!rw.exact_endgame);
    CHECK(rw.completed_depth == win_b.empties());
    CHECK(rw.score > 0);
    CHECK(rw.best_move >= 0 && rw.best_move < 64 && ((bb::get_moves(win_b.P, win_b.O) >> rw.best_move) & 1ULL));
    {
        const uint64_t fl = bb::calc_flip(win_b.P, win_b.O, rw.best_move);
        ex_tt.clear();
        int cmv = MOVE_NONE;
        uint64_t cn = 0;
        const int child_sc = solve_endgame_nws(win_b.O ^ fl, win_b.P ^ fl ^ (1ULL << rw.best_move),
                                               ex_tt, 1, cmv, cn, 0);
        CHECK(-child_sc > 0);
    }

    // 2. DRAW position -> WLD proof (exact_endgame=false, completed_depth==empties), score == 0, non-losing move
    tt.clear();
    const auto rd = eng.search(draw_b.P, draw_b.O, draw_ply, sc);
    CHECK(!rd.exact_endgame);
    CHECK(rd.completed_depth == draw_b.empties());
    CHECK(rd.score == 0);
    CHECK(rd.best_move >= 0 && rd.best_move < 64 && ((bb::get_moves(draw_b.P, draw_b.O) >> rd.best_move) & 1ULL));
    {
        const uint64_t fl = bb::calc_flip(draw_b.P, draw_b.O, rd.best_move);
        ex_tt.clear();
        int cmv = MOVE_NONE;
        uint64_t cn = 0;
        const int child_sc = solve_endgame_nws(draw_b.O ^ fl, draw_b.P ^ fl ^ (1ULL << rd.best_move),
                                               ex_tt, 1, cmv, cn, 0);
        CHECK(-child_sc >= 0);
    }

    // 3. LOSS position -> no false win/draw claim, negative upper bound, valid fallback move
    tt.clear();
    const auto rl = eng.search(loss_b.P, loss_b.O, loss_ply, sc);
    CHECK(!rl.exact_endgame);
    CHECK(rl.score < 0);
    CHECK(rl.best_move >= 0 && rl.best_move < 64 && ((bb::get_moves(loss_b.P, loss_b.O) >> rl.best_move) & 1ULL));

    // 4. 4T 1ms deadline abort safety in WLD range
    int p22 = 0;
    const Board b22 = find_rollout_board(openings, 5, 22, p22);
    SearchConfig sc_abort = sc;
    sc_abort.time_limit_ms = 1;
    for (int k = 0; k < 4; ++k) {
        const auto ra = eng.search(b22.P, b22.O, p22, sc_abort);
        CHECK(std::abs(ra.score) < SCORE_ABORT);
        CHECK(ra.best_move >= 0 && ra.best_move < 64 && ((bb::get_moves(b22.P, b22.O) >> ra.best_move) & 1ULL));
    }
    std::printf("[PASS] Phase E2 WLD-first proof (Win=%+d/exact, Draw=0/exact, Loss fallback, 4T 1ms abort safe)\n",
                rw.score / SCORE_UNIT);
}

static void test_phase_e2_multi_mpc_and_static_probcut(const std::vector<XotOpening>& openings) {
    // 1. 3-bit mpc_level priority protection in shared TT
    {
        TranspositionTable tt(4);
        const uint64_t key = 0x123456789ABCDEF0ULL;
        tt.store(key, 10, false, 2, 100, 200, 12, 1);
        tt.store(key, 10, false, 4, 300, 400, 15, 1); // weaker confidence (4 > 2): must NOT overwrite
        TTData td{};
        CHECK(tt.probe(key, td));
        CHECK(td.mpc_level == 2);
        CHECK(td.score_lo == 100 && td.score_hi == 200);

        tt.store(key, 10, false, 1, 150, 250, 16, 1); // higher confidence (1 < 2): MUST overwrite
        CHECK(tt.probe(key, td));
        CHECK(td.mpc_level == 1);
        CHECK(td.score_lo == 150 && td.score_hi == 250);
    }

    // 2. MpcTable d=2->0 CSV roundtrip + legacy d=4 fallback synthesis
    {
        const std::string csv_p = "/tmp/p2c_test_static_mpc.csv";
        {
            std::ofstream ofs(csv_p);
            ofs << "ply_bucket,depth,d_shallow,a,b,sigma\n";
            for (int pb = 0; pb < 6; ++pb) {
                ofs << pb << ",2,0,0.95000,1.000,340.000\n";
                ofs << pb << ",4,2,0.98000,0.500,300.000\n";
            }
            ofs << "# eg_mpc: 16,4,1.00000,0.0,320.0\n";
        }
        MpcTable tbl;
        CHECK(tbl.load_csv(csv_p));
        MpcEntry e2{};
        CHECK(tbl.get_entry(25, 2, e2) && e2.valid);
        CHECK(std::abs(e2.a - 0.95f) < 1e-4f && std::abs(e2.sigma - 340.0f) < 1e-3f);
        std::remove(csv_p.c_str());

        CHECK(std::abs(MpcTable::selectivity_t(0) - 0.0f) < 1e-6f);
        CHECK(std::abs(MpcTable::selectivity_t(1) - 3.30f) < 1e-6f);
        CHECK(std::abs(MpcTable::selectivity_t(2) - 2.60f) < 1e-6f);
        CHECK(std::abs(MpcTable::selectivity_t(3) - 2.00f) < 1e-6f);
        CHECK(std::abs(MpcTable::selectivity_t(4) - 1.50f) < 1e-6f);
        CHECK(std::abs(MpcTable::selectivity_t(5) - 1.10f) < 1e-6f);
    }

    // Legacy fallback: load_csv("data/mpc_default.csv") synthesizes d=2 from d=4
    MpcTable mpc_def;
    CHECK(mpc_def.load_csv("data/mpc_default.csv"));
    MpcEntry e2_fb{};
    CHECK(mpc_def.get_entry(20, 2, e2_fb) && e2_fb.valid);

    // 3. 4T SearchEngine smoke with multi_stage_mpc + static_mpc enabled
    TranspositionTable tt(16);
    SearchEngine<MobilityEval> eng(tt, &mpc_def, MobilityEval{});
    int p20 = 0;
    const Board b20 = find_rollout_board(openings, 2, 20, p20);
    SearchConfig sc{};
    sc.max_depth             = 8;
    sc.endgame_exact_empties = 14;
    sc.endgame_mpc_empties   = 28;
    sc.num_threads           = 4;
    sc.mpc_enabled           = true;
    sc.multi_stage_mpc       = true;
    sc.static_mpc            = true;
    const auto r = eng.search(b20.P, b20.O, p20, sc);
    CHECK(!r.exact_endgame && r.completed_depth == 20);
    CHECK(std::abs(r.score) <= SCORE_MAX);
    CHECK(r.best_move >= 0 && r.best_move < 64 && ((bb::get_moves(b20.P, b20.O) >> r.best_move) & 1ULL));

    // Also test 26-empty multi-stage (lvl 4 -> lvl 3) with 200ms deadline
    int p26 = 0;
    const Board b26 = find_rollout_board(openings, 2, 26, p26);
    SearchConfig sc26 = sc;
    sc26.time_limit_ms = 200;
    const auto r26 = eng.search(b26.P, b26.O, p26, sc26);
    CHECK(std::abs(r26.score) <= SCORE_MAX);
    CHECK(r26.best_move >= 0 && r26.best_move < 64 && ((bb::get_moves(b26.P, b26.O) >> r26.best_move) & 1ULL));
    std::printf("[PASS] Phase E2 3-bit mpc_level TT protection, d=2->0 Static ProbCut, & multi_stage_mpc smoke\n");
}

static void test_phase_e3_dynamic_time_and_forced_move(const std::vector<XotOpening>& openings) {
    // 1. Verify compute_move_time_budget bounds and phase weighting
    int soft_mid = 0, hard_mid = 0;
    int soft_crit = 0, hard_crit = 0;
    int soft_end = 0, hard_end = 0;
    compute_move_time_budget(3000, 36, soft_mid, hard_mid);
    compute_move_time_budget(3000, 24, soft_crit, hard_crit);
    compute_move_time_budget(3000, 10, soft_end, hard_end);
    CHECK(soft_mid >= 5 && hard_mid >= soft_mid);
    CHECK(soft_crit >= 5 && hard_crit >= soft_crit);
    CHECK(soft_crit > soft_mid); // empties=24 critical zone has fewer remaining moves & higher weight 1.50
    CHECK(soft_end >= 5 && hard_end >= soft_end);

    int tiny_soft = 0, tiny_hard = 0;
    compute_move_time_budget(12, 24, tiny_soft, tiny_hard);
    CHECK(tiny_soft >= 5 && tiny_hard >= tiny_soft);

    // 2. Forced 1-legal-move immediate fast-path when timed
    Board forced_b{};
    forced_b.P = (1ULL << 0);
    forced_b.O = (1ULL << 1);
    const uint64_t fm = bb::get_moves(forced_b.P, forced_b.O);
    CHECK(bb::popcount(fm) == 1);
    const int expected_mv = bb::ctz(fm);

    TranspositionTable tt(8);
    SearchEngine<MobilityEval> eng(tt, nullptr, MobilityEval{});
    SearchConfig fcfg{};
    fcfg.max_depth          = 60;
    fcfg.soft_time_limit_ms = 50;
    fcfg.time_limit_ms      = 100;
    fcfg.num_threads        = 4;
    const auto fr = eng.search(forced_b.P, forced_b.O, 57, fcfg);
    CHECK(fr.best_move == expected_mv);
    CHECK(fr.nodes == 1ULL);

    // 3. Paired arena with game_time_ms = 2000 finishes within time budget
    ArenaConfig acfg{};
    acfg.depth                 = 60;
    acfg.game_time_ms          = 2000;
    acfg.endgame_empties       = 14;
    acfg.num_threads           = 1;
    acfg.tt_mb                 = 8;
    acfg.sprt.max_games        = 2;
    const auto ar = run_xot_arena(MobilityEval{}, nullptr, MobilityEval{}, nullptr, openings, acfg);
    CHECK(ar.sprt.total_games() == 2);
    CHECK(ar.elapsed_sec < 9.5);
    std::printf("[PASS] Phase E3 dynamic time management (soft=%dms crit=%dms), forced 1-move skip, & Arena clock (%.2fs)\n",
                soft_mid, soft_crit, ar.elapsed_sec);
}

static void test_phase_e3_edax_equal_time_smoke(const std::vector<XotOpening>& openings) {
    const std::string edax_bin = "/home/ubuntu/edax-reversi/bin/lEdax-armv8.2-a";
    if (!EdaxProcess::is_available(edax_bin)) {
        std::printf("[SKIP] Edax 4.7 binary not present at %s\n", edax_bin.c_str());
        return;
    }

    // 1. Equal game-time benchmark (2000ms/game vs -l 60, 2 pairs = 4 games)
    EdaxBenchConfig cfg{};
    cfg.edax_bin            = edax_bin;
    cfg.edax_level          = 60;
    cfg.edax_game_time_ms   = 2000;
    cfg.engine_game_time_ms = 2000;
    cfg.engine_depth        = 60;
    cfg.num_pairs           = 2;
    cfg.endgame_empties     = 14;
    cfg.num_threads         = 2;
    cfg.tt_mb               = 8;

    const auto res = run_edax_benchmark(MobilityEval{}, nullptr, openings, cfg);
    CHECK(res.available);
    CHECK(res.games == 4);
    CHECK(res.protocol_errors == 0);
    CHECK(res.p2c_total_sec > 0.0 && res.edax_total_sec > 0.0);
    CHECK(res.p2c_moves > 0 && res.edax_moves > 0);
    CHECK(res.p2c_avg_depth > 0.0);
    CHECK((res.p2c_total_sec / 4.0) <= 3.5);

    // 2. Direct move-time 1000ms smoke with -l 60
    EdaxProcess ep;
    CHECK(ep.start(edax_bin, 60, 1, "", 1000, 0));
    CHECK(ep.clear_board());
    CHECK(ep.play_move(true, 37));  // f5
    CHECK(ep.play_move(false, 45)); // f6
    const int mv = ep.genmove(true);
    CHECK(mv >= 0 && mv < 64);
    ep.close();

    std::printf("[PASS] Phase E3 Edax equal-time (2000ms/g, -l 60): P2C=%.2fs/g (avg_d=%.1f) vs Edax=%.2fs/g, errs=%d\n",
                res.p2c_total_sec / 4.0, res.p2c_avg_depth, res.edax_total_sec / 4.0, res.protocol_errors);
}

static void test_phase_e4_safety_fast_gate_and_lmr(const std::vector<XotOpening>& openings) {
    // 1. # fast_gate_sigma: CSV round-trip & legacy CSV fallback (640.0f)
    const std::string csv_p = "/tmp/p2c_test_e4_fg_mpc.csv";
    {
        std::ofstream ofs(csv_p);
        ofs << "# mean_leaf_sigma: 500.00 510.00 520.00 530.00 540.00 550.00\n"
            << "# fast_gate_sigma: 320.50 280.25 250.00 220.75 190.50 160.00\n"
            << "ply_bucket,depth,d_shallow,a,b,sigma\n"
            << "4,4,2,0.99000,0.000,200.000\n"
            << "# eg_mpc: 22,6,1.000000,0.000,320.000\n";
    }
    MpcTable tab;
    CHECK(load_calibrated_mpc(csv_p, tab));
    std::remove(csv_p.c_str());
    CHECK(std::abs(tab.mean_leaf_sigma(2) - 520.0f) < 0.1f);
    CHECK(std::abs(tab.fast_gate_sigma(0) - 320.50f) < 0.1f);
    CHECK(std::abs(tab.fast_gate_sigma(5) - 160.00f) < 0.1f);

    const std::string leg_p = "/tmp/p2c_test_e4_legacy.csv";
    {
        std::ofstream ofs(leg_p);
        ofs << "# mean_leaf_sigma: 480.00 480.00 480.00 480.00 480.00 480.00\n"
            << "ply_bucket,depth,d_shallow,a,b,sigma\n"
            << "4,4,2,1.00000,0.000,200.000\n";
    }
    MpcTable tab_leg;
    CHECK(load_calibrated_mpc(leg_p, tab_leg));
    std::remove(leg_p.c_str());
    CHECK(std::abs(tab_leg.fast_gate_sigma(0) - 640.0f) < 0.1f);

    // 2. Endgame abort safety pass (pre-sel_eg at eg=22) + low-remaining-time guard + E4 search flags
    Board b22 = Board::initial();
    {
        uint64_t rng = 0xE45AFE01ULL;
        const auto& op = openings[3];
        b22 = op.board;
        while (b22.empties() > 22) {
            uint64_t m = bb::get_moves(b22.P, b22.O);
            if (!m) { b22 = apply_pass(b22); continue; }
            int cnt = bb::popcount(m), pick = static_cast<int>((rng = rng * 6364136223846793005ULL + 1ULL) % cnt);
            int sq = bb::ctz(m);
            while (m) { int s = bb::ctz(m); m &= (m - 1); if (pick-- == 0) { sq = s; break; } }
            b22 = apply_move(b22, sq, bb::calc_flip(b22.P, b22.O, sq));
        }
    }
    CHECK(b22.empties() == 22);
    auto wf = std::make_shared<eval::FusedNTupleEval::Weights>();
    wf->randomize(0xE47E5701ULL, false);
    eval::FusedNTupleEval f_ev(wf, true);

    TranspositionTable tt(8);
    SearchEngine<eval::FusedNTupleEval> eng(tt, &tab, f_ev);
    SearchConfig scfg{};
    scfg.max_depth             = 60;
    scfg.endgame_exact_empties = 22;
    scfg.endgame_wld_empties   = 24;
    scfg.endgame_mpc_empties   = 26;
    scfg.soft_time_limit_ms    = 40;
    scfg.time_limit_ms         = 120;
    scfg.mpc_enabled           = true;
    scfg.multi_stage_mpc       = true;
    scfg.static_mpc            = true;
    scfg.fast_gate             = true;
    scfg.fast_gate_mult        = 2.5f;
    scfg.fast_move_order       = true;
    scfg.midgame_lmr_v2        = true;
    scfg.num_threads           = 2;

    const auto r_safe = eng.search(b22.P, b22.O, 60 - b22.empties(), scfg);
    const uint64_t legal22 = bb::get_moves(b22.P, b22.O);
    CHECK(r_safe.best_move >= 0 && r_safe.best_move < 64 && ((legal22 >> r_safe.best_move) & 1ULL));
    CHECK(r_safe.completed_depth == b22.empties() || r_safe.completed_depth >= 6);

    // Low-remaining-time guard (< 100ms) skips full exact=22, keeps midgame/sel_eg fast & legal
    scfg.soft_time_limit_ms = 25;
    scfg.time_limit_ms      = 60;
    tt.clear();
    const auto r_low = eng.search(b22.P, b22.O, 60 - b22.empties(), scfg);
    CHECK(r_low.best_move >= 0 && r_low.best_move < 64 && ((legal22 >> r_low.best_move) & 1ULL));

    // Midgame Fast Gate + Fast MO + mid_lmr smoke
    tt.clear();
    scfg.soft_time_limit_ms = 0;
    scfg.time_limit_ms      = 0;
    scfg.max_depth          = 7;
    const auto r_mid = eng.search(openings[0].board.P, openings[0].board.O, openings[0].ply, scfg);
    CHECK(r_mid.best_move >= 0 && r_mid.best_move < 64 &&
          ((bb::get_moves(openings[0].board.P, openings[0].board.O) >> r_mid.best_move) & 1ULL));

    std::printf("[PASS] Phase E4 fast_gate_sigma CSV, endgame safety pass (cd=%d), low-rem guard, & FastGate+FastMO+MidLMR\n",
                r_safe.completed_depth);
}

static void test_phase_e5a_d1_nws_and_etc(const std::vector<XotOpening>& openings) {
    auto w = std::make_shared<FusedNTupleEval::Weights>();
    w->randomize(0xE5A5E5A5ULL, false);
    FusedNTupleEval ev(w, true);
    TranspositionTable tt(8);
    SearchEngine<FusedNTupleEval> eng(tt, nullptr, ev);

    // 1. Midgame d=1..6 search exercises pvs_depth1_nws, depth==2 TT guard, 2-pass ETC, Key-14 MO
    SearchConfig cfg{};
    cfg.max_depth             = 6;
    cfg.endgame_exact_empties = 14;
    cfg.num_threads           = 1;
    cfg.mpc_enabled           = false;
    for (int i = 0; i < 4 && i < static_cast<int>(openings.size()); ++i) {
        const Board& b = openings[static_cast<size_t>(i)].board;
        const int ply  = openings[static_cast<size_t>(i)].ply;
        const auto r = eng.search(b.P, b.O, ply, cfg);
        const uint64_t leg = bb::get_moves(b.P, b.O);
        CHECK(r.best_move >= 0 && r.best_move < 64 && ((leg >> r.best_move) & 1ULL));
        CHECK(std::abs(r.score) <= SCORE_MAX);
        CHECK(r.completed_depth == 6);
    }

    // 2. Pass position & wipeout/terminal soundness at shallow depth (d=2 triggering d=1 NWS)
    Board wipe_b{};
    wipe_b.P = (1ULL << 0);
    wipe_b.O = (1ULL << 1); // playing sq=2 flips sq=1 -> opponent has 0 discs (wipeout!)
    SearchConfig wcfg{};
    wcfg.max_depth             = 2;
    wcfg.endgame_exact_empties = 0;
    wcfg.num_threads           = 1;
    const auto wr = eng.search(wipe_b.P, wipe_b.O, 57, wcfg);
    CHECK(wr.best_move == 2);
    CHECK(wr.score == SCORE_MAX);

    // 3. Double-pass terminal position
    Board dp_b{};
    dp_b.P = (1ULL << 0);
    dp_b.O = (1ULL << 63);
    const auto dpr = eng.search(dp_b.P, dp_b.O, 58, wcfg);
    CHECK(dpr.best_move == MOVE_NONE);
    CHECK(dpr.score == 0);

    std::printf("[PASS] Phase E5-A pvs_depth1_nws (pass/wipeout/beta-cut), depth==2 TT guard, & 2-pass ETC\n");
}

static void test_phase_e5b_predictive_tm_and_eg_ladder(const std::vector<XotOpening>& openings) {
    MpcTable mpc;
    CHECK(mpc.load_csv("data/mpc_default.csv"));
    CHECK(mpc.has_eg_entries());
    // Verify Edax 6-stage selectivity_t ordering
    CHECK(MpcTable::selectivity_t(0) == 0.0f);
    CHECK(MpcTable::selectivity_t(1) > MpcTable::selectivity_t(2));
    CHECK(MpcTable::selectivity_t(2) > MpcTable::selectivity_t(3));
    CHECK(MpcTable::selectivity_t(3) > MpcTable::selectivity_t(4));
    CHECK(MpcTable::selectivity_t(4) > MpcTable::selectivity_t(5));

    // 1. Predictive ID stopping finishes naturally before hard deadline with completed_depth >= 4
    {
        TranspositionTable tt(8);
        SearchEngine<MobilityEval> eng(tt, &mpc, MobilityEval{});
        const Board& b = openings[0].board;
        const int ply  = openings[0].ply;
        SearchConfig cfg{};
        cfg.max_depth          = 60;
        cfg.endgame_exact_empties = 14;
        cfg.soft_time_limit_ms = 60;
        cfg.time_limit_ms      = 300;
        cfg.remaining_game_ms  = 3000;
        cfg.num_threads        = 1;
        cfg.mpc_enabled        = true;
        cfg.static_mpc         = true;
        const auto t0 = std::chrono::steady_clock::now();
        const auto r = eng.search(b.P, b.O, ply, cfg);
        const double elapsed = std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - t0).count();
        const uint64_t leg = bb::get_moves(b.P, b.O);
        CHECK(r.best_move >= 0 && r.best_move < 64 && ((leg >> r.best_move) & 1ULL));
        CHECK(r.completed_depth >= 4);
        CHECK(elapsed < 250.0); // Stopped predictively rather than hitting hard abort
    }

    // 2. Endgame 6-stage selectivity ladder at empties = 18, 22, 26
    auto make_pos_at_empties = [&](int target_emp, uint64_t seed) -> Board {
        uint64_t st = seed;
        for (int attempt = 0; attempt < 200; ++attempt) {
            Board b = openings[static_cast<size_t>(attempt) % openings.size()].board;
            while (b.empties() > target_emp) {
                uint64_t m = bb::get_moves(b.P, b.O);
                if (!m) {
                    if (!bb::get_moves(b.O, b.P)) break;
                    b = apply_pass(b);
                    continue;
                }
                st = st * 6364136223846793005ULL + 1ULL;
                int pick = static_cast<int>((st >> 32) % static_cast<uint64_t>(bb::popcount(m)));
                for (int k = 0; k < pick; ++k) m &= (m - 1);
                int sq = bb::ctz(m);
                b = apply_move(b, sq, bb::calc_flip(b.P, b.O, sq));
            }
            if (b.empties() == target_emp && bb::get_moves(b.P, b.O) != 0ULL) return b;
        }
        return openings[0].board;
    };

    {
        TranspositionTable tt(16);
        SearchEngine<MobilityEval> eng(tt, &mpc, MobilityEval{});

        // empties == 18 with ample budget -> promotes all the way to exact_endgame == true
        Board b18 = make_pos_at_empties(18, 0xE5B18ULL);
        CHECK(b18.empties() == 18);
        SearchConfig cfg18{};
        cfg18.max_depth          = 60;
        cfg18.endgame_ladder     = true;
        cfg18.mpc_enabled        = true;
        cfg18.static_mpc         = true;
        cfg18.soft_time_limit_ms = 2000;
        cfg18.time_limit_ms      = 4000;
        cfg18.remaining_game_ms  = 3000;
        cfg18.num_threads        = 1;
        const auto r18 = eng.search(b18.P, b18.O, 60 - 18, cfg18);
        CHECK(r18.best_move >= 0 && r18.best_move < 64 && ((bb::get_moves(b18.P, b18.O) >> r18.best_move) & 1ULL));
        CHECK(std::abs(r18.score) <= SCORE_MAX);
        CHECK(r18.exact_endgame);

        // empties == 22 & 26 under tight timed budget -> safe legal move & valid score
        for (int emp : {22, 26}) {
            Board be = make_pos_at_empties(emp, 0xE5B00ULL + static_cast<uint64_t>(emp));
            CHECK(be.empties() == emp);
            SearchConfig cfge{};
            cfge.max_depth          = 60;
            cfge.endgame_ladder     = true;
            cfge.mpc_enabled        = true;
            cfge.static_mpc         = true;
            cfge.soft_time_limit_ms = 80;
            cfge.time_limit_ms      = 220;
            cfge.remaining_game_ms  = 2500;
            cfge.num_threads        = 1;
            const auto re = eng.search(be.P, be.O, 60 - emp, cfge);
            CHECK(re.best_move >= 0 && re.best_move < 64 && ((bb::get_moves(be.P, be.O) >> re.best_move) & 1ULL));
            CHECK(std::abs(re.score) <= SCORE_MAX);
        }

        // 3. --no-lmr and --mpc-no-rec audit flags smoke
        SearchConfig acfg{};
        acfg.max_depth             = 7;
        acfg.endgame_exact_empties = 14;
        acfg.mpc_enabled           = true;
        acfg.disable_lmr           = true;
        acfg.mpc_no_recursive      = true;
        acfg.num_threads           = 1;
        const Board& ba = openings[1].board;
        const auto ra = eng.search(ba.P, ba.O, openings[1].ply, acfg);
        CHECK(ra.best_move >= 0 && ra.best_move < 64 && ((bb::get_moves(ba.P, ba.O) >> ra.best_move) & 1ULL));
        CHECK(std::abs(ra.score) <= SCORE_MAX);
        CHECK(ra.completed_depth == 7);
    }

    std::printf("[PASS] Phase E5-B predictive TM, 6-stage endgame ladder (emp=18 exact, 22/26 safe), & --no-lmr/--mpc-no-rec\n");
}

static void test_phase_e5c_mpc_and_local_tt_smoke(const std::vector<XotOpening>& openings) {
    CHECK(!openings.empty());
    SearchConfig default_cfg{};
    CHECK(default_cfg.use_local_tt);

    MpcTable mpc;
    CHECK(mpc.load_csv("data/mpc_default.csv"));
    TranspositionTable tt(16);
    SearchEngine<eval::MobilityEval> eng(tt, &mpc, eval::MobilityEval{});

    // Multi-stage + static MPC + endgame_ladder smoke with E5-C Part 1 (d>=6 static precheck + 1-lvl ds>=7 recursion + LMR-free probe)
    SearchConfig cfg{};
    cfg.max_depth       = 10;
    cfg.mpc_enabled     = true;
    cfg.multi_stage_mpc = true;
    cfg.static_mpc      = true;
    cfg.endgame_ladder  = true;
    cfg.mpc_t_base      = 1.45f;
    cfg.num_threads     = 4;
    const Board& b0 = openings[0].board;
    const auto r = eng.search(b0.P, b0.O, openings[0].ply, cfg);
    CHECK(r.best_move >= 0 && r.best_move < 64 && ((bb::get_moves(b0.P, b0.O) >> r.best_move) & 1ULL));
    CHECK(std::abs(r.score) <= SCORE_MAX);

    std::printf("[PASS] Phase E5-C Part 1 surgical MPC + use_local_tt=true default smoke\n");
}

static void test_phase_e6a_eofm_search_smoke(const std::vector<XotOpening>& openings) {
    CHECK(!openings.empty());
    auto w = std::make_shared<eval::EoFmEval::Weights>();
    w->randomize(0xE6A5EAC4ULL, false);
    eval::EoFmEval ev(w);

    const Board& b0 = openings[0].board;
    const uint64_t leg = bb::get_moves(b0.P, b0.O);

    // 1. Fixed d=6 search with FastGate OFF vs mpc_lvl=0 guard (must match identically!)
    SearchResult r_off{};
    {
        TranspositionTable tt(16);
        SearchEngine<eval::EoFmEval> eng(tt, nullptr, ev);
        SearchConfig cfg{};
        cfg.max_depth = 6;
        cfg.num_threads = 1;
        cfg.fast_gate = false;
        cfg.mpc_enabled = false;
        r_off = eng.search(b0.P, b0.O, openings[0].ply, cfg);
        CHECK(r_off.best_move >= 0 && r_off.best_move < 64 && ((leg >> r_off.best_move) & 1ULL));
        CHECK(std::abs(r_off.score) <= SCORE_MAX);
        CHECK(r_off.completed_depth == 6);
    }

    {
        // Guard test: even if cfg.fast_gate = true, mpc_lvl == 0 (mpc_enabled=false) must NOT trigger FastGate
        TranspositionTable tt(16);
        SearchEngine<eval::EoFmEval> eng(tt, nullptr, ev);
        SearchConfig cfg{};
        cfg.max_depth = 6;
        cfg.num_threads = 1;
        cfg.fast_gate = true;
        cfg.mpc_enabled = false;
        const auto r_guard = eng.search(b0.P, b0.O, openings[0].ply, cfg);
        CHECK(r_guard.best_move == r_off.best_move);
        CHECK(r_guard.score == r_off.score);
        CHECK(r_guard.nodes == r_off.nodes);
    }

    // 2. Fixed d=6 search with FastGate ON (empty MpcTable + # eofm_fg override, mpc_enabled=true, mpc_level=1)
    {
        const std::string fg_mpc_csv = "/tmp/p2c_test_eofm_mpc_override.csv";
        {
            std::ofstream ofs(fg_mpc_csv);
            CHECK(ofs.good());
            ofs << "# eofm_fg: 1,0,384,384,256,256\n";
            ofs << "# eofm_fg: 1,1,640,640,512,512\n";
        }
        MpcTable mpc_fg;
        CHECK(mpc_fg.load_csv(fg_mpc_csv));
        CHECK(mpc_fg.has_eofm_fg());
        std::remove(fg_mpc_csv.c_str());

        TranspositionTable tt(16);
        SearchEngine<eval::EoFmEval> eng(tt, &mpc_fg, ev);
        SearchConfig cfg{};
        cfg.max_depth = 6;
        cfg.num_threads = 1;
        cfg.fast_gate = true;
        cfg.fast_move_order = true;
        cfg.mpc_enabled = true;
        cfg.mpc_level = 1;
        const auto r_fg = eng.search(b0.P, b0.O, openings[0].ply, cfg);
        CHECK(r_fg.best_move >= 0 && r_fg.best_move < 64 && ((leg >> r_fg.best_move) & 1ULL));
        CHECK(std::abs(r_fg.score) <= SCORE_MAX);
        CHECK(r_fg.completed_depth == 6);
    }

    // 3. 1ms timeout safety + 4T SMP d=6 search smoke
    {
        TranspositionTable tt(16);
        SearchEngine<eval::EoFmEval> eng(tt, nullptr, ev);

        SearchConfig cfg_to{};
        cfg_to.max_depth = 20;
        cfg_to.time_limit_ms = 1;
        cfg_to.num_threads = 1;
        const auto r_to = eng.search(b0.P, b0.O, openings[0].ply, cfg_to);
        CHECK(r_to.best_move >= 0 && r_to.best_move < 64 && ((leg >> r_to.best_move) & 1ULL));
        CHECK(std::abs(r_to.score) <= SCORE_MAX);
        CHECK(r_to.nodes > 0);

        tt.clear();
        SearchConfig cfg_smp{};
        cfg_smp.max_depth = 6;
        cfg_smp.num_threads = 4;
        cfg_smp.fast_gate = true;
        MpcTable empty_mpc;
        eng.set_mpc(&empty_mpc);
        cfg_smp.mpc_enabled = true;
        cfg_smp.mpc_level = 1;
        const auto r_smp = eng.search(b0.P, b0.O, openings[0].ply, cfg_smp);
        CHECK(r_smp.best_move >= 0 && r_smp.best_move < 64 && ((leg >> r_smp.best_move) & 1ULL));
        CHECK(std::abs(r_smp.score) <= SCORE_MAX);
    }

    std::printf("[PASS] Phase E6-A SearchEngine<EoFmEval> d=6 (Full, mpc_lvl=0 guard, Cascade FastGate ON, 1ms timeout, 4T SMP)\n");
}

static void test_phase_e6b_calibrate_fastgate_smoke(const std::vector<XotOpening>& openings) {
    auto w = std::make_shared<eval::EoFmEval::Weights>();
    w->randomize(0xE6B0F601ULL, false);
    for (int st = 0; st < eval::EoFmEval::kNumStages; ++st) {
        auto& tab = w->stages[static_cast<size_t>(st)];
        for (int i = 0; i < eval::EoFmEval::kS1States; ++i) {
            tab.s1[i].var = static_cast<uint16_t>(tab.s1[i].var % 64u);
        }
    }
    w->symmetrize();
    eval::EoFmEval ev(w);

    const std::string mpc_path = "/tmp/p2c_test_e6b_mpc.csv";
    const std::string fg_path  = "/tmp/p2c_test_e6b_fg.csv";
    {
        std::ofstream ofs(mpc_path);
        CHECK(ofs.good());
        ofs << "ply_bucket,depth,d_shallow,a,b,sigma\n";
        for (int pb = 0; pb < 6; ++pb) {
            ofs << pb << ",4,2,1.0,0.0,320.0\n";
            ofs << pb << ",6,4,1.0,0.0,320.0\n";
        }
    }
    MpcTable mpc;
    CHECK(mpc.load_csv(mpc_path));

    FastGateCalibConfig fcfg{};
    fcfg.depth          = 5;
    fcfg.target_samples = 4000;
    fcfg.num_threads    = 4;
    // P1-4: empty openings must return safely without crashing
    {
        const auto empty_res = calibrate_fastgate(ev, &mpc, std::vector<XotOpening>{}, fg_path, mpc_path, fcfg);
        CHECK(empty_res.total_collected == 0u);
        CHECK(!empty_res.saved);
    }
    const auto res = calibrate_fastgate(ev, &mpc, openings, fg_path, mpc_path, fcfg);
    CHECK(res.saved);
    CHECK(res.merged);
    CHECK(res.total_collected >= 2000);

    MpcTable mpc_merged;
    CHECK(mpc_merged.load_csv(mpc_path));
    CHECK(mpc_merged.has_eofm_fg());
    CHECK(mpc_merged.eofm_fg_rows().size() == 44u);

    // Verify explicit --fg-csv priority over # eofm_fg: in MpcTable
    eval::EoFmEval::FastGateParams custom_fg;
    custom_fg.params[0][0] = eval::EoFmEval::StageGateParams{777, 123, 666, 99};
    CHECK(custom_fg.save_csv(fg_path));
    eval::EoFmEval ev_pri(w);
    CHECK(ev_pri.load_fast_gate_csv(fg_path));
    CHECK(ev_pri.has_explicit_fg_params());
    search::detail::apply_mpc_fg_overrides(ev_pri, &mpc_merged);
    CHECK(ev_pri.fast_gate_params().params[0][0].c1_q8 == 777);

    std::remove(mpc_path.c_str());
    std::remove(fg_path.c_str());
    std::printf("[PASS] Phase E6-B calibrate_fastgate smoke (collected=%llu, merged=44 rows, --fg-csv override OK)\n",
                static_cast<unsigned long long>(res.total_collected));
}

static void test_phase_e6c_mpc_level_tag_regression(const std::vector<XotOpening>& openings) {
    CHECK(MpcTable::midgame_mpc_level_for_t(0.0f)  == 0u);
    CHECK(MpcTable::midgame_mpc_level_for_t(3.30f) == 1u);
    CHECK(MpcTable::midgame_mpc_level_for_t(2.60f) == 2u);
    CHECK(MpcTable::midgame_mpc_level_for_t(1.95f) == 3u);
    CHECK(MpcTable::midgame_mpc_level_for_t(1.45f) == 4u);
    CHECK(MpcTable::midgame_mpc_level_for_t(1.15f) == 5u);

    MpcTable mpc;
    CHECK(mpc.load_csv("data/mpc_default.csv"));
    TranspositionTable tt(4);
    SearchEngine<eval::MobilityEval> eng(tt, &mpc, eval::MobilityEval{});

    const Board& b = openings[0].board;
    const int ply  = openings[0].ply;
    const uint64_t root_key = hash_board(b.P, b.O);

    // 1. Loose midgame search (t=1.45, default mpc_level=1): MUST tag TT with mpc_level == 4 (not 1).
    SearchConfig sc_loose{};
    sc_loose.max_depth             = 6;
    sc_loose.endgame_exact_empties = 0;
    sc_loose.endgame_mpc_empties   = 0;
    sc_loose.mpc_enabled           = true;
    sc_loose.mpc_t_base            = 1.45f;
    sc_loose.num_threads           = 1;
    (void)eng.search(b.P, b.O, ply, sc_loose);

    TTData td{};
    CHECK(tt.probe(root_key, td));
    CHECK(td.mpc_level == 4u);

    // 2. Stricter midgame/probe search (t=2.60 -> mpc_level=2) MUST NOT be satisfied by lvl 4:
    // poison root_key at lvl 4 with bogus +30000 score; sc_strict (t=2.60 -> lvl 2) must reject it & store lvl 2.
    tt.store(root_key, 6, false, 4, 30000, 30000, td.best_move, eng.generation());
    SearchConfig sc_strict = sc_loose;
    sc_strict.mpc_t_base = 2.60f;
    const auto r_strict = eng.search(b.P, b.O, ply, sc_strict);
    CHECK(std::abs(r_strict.score) < 30000);
    CHECK(tt.probe(root_key, td));
    CHECK(td.mpc_level == 2u);

    // 3. t=3.30 (mpc_level=1) must store lvl 1, and a same-generation prove_move_ge at t=1.45 (lvl 4)
    // must NOT downgrade child's lvl 1 tag.
    SearchConfig sc_lvl1 = sc_loose;
    sc_lvl1.mpc_t_base = 3.30f;
    (void)eng.search(b.P, b.O, ply, sc_lvl1);
    CHECK(tt.probe(root_key, td));
    CHECK(td.mpc_level == 1u);

    const uint64_t m = bb::get_moves(b.P, b.O);
    const int sq0 = bb::ctz(m);
    const uint64_t fl0 = bb::calc_flip(b.P, b.O, sq0);
    const uint64_t cP0 = b.O ^ fl0;
    const uint64_t cO0 = b.P ^ fl0 ^ (1ULL << sq0);
    const uint64_t ck0 = hash_board(cP0, cO0);
    tt.store(ck0, 5, false, 1, -2000, 2000, MOVE_NONE, eng.generation());
    uint64_t pnodes = 0;
    (void)eng.prove_move_ge(b.P, b.O, sq0, 6, ply, 0, sc_loose, pnodes);
    CHECK(tt.probe(ck0, td));
    CHECK(td.mpc_level == 1u);

    std::printf("[PASS] Phase E6-C mpc_level false-tag regression (t=1.45->lvl4, t=2.60->lvl2, t=3.30->lvl1 TT isolation OK)\n");
}

static void test_phase_e7a_eofm_selfplay_dcr_smoke() {
    auto w = std::make_shared<eval::EoFmEval::Weights>();
    w->randomize(0xE7AD0C21ULL, false);
    eval::EoFmEval ev(w);

    MpcTable mpc;
    CHECK(mpc.load_csv("data/mpc_default.csv"));

    const std::string ring_p = "/tmp/p2c_test_e7a_dcr.ring";
    std::remove(ring_p.c_str());

    train::DcrSelfPlayConfig dcfg{};
    dcfg.num_threads       = 4;
    dcfg.num_games         = 20;
    dcfg.tt_mb_per_thread  = 8;
    dcfg.d_fast            = 3;
    dcfg.d_deep            = 5;
    dcfg.d_deep_mpc        = true;
    dcfg.d_deep_mpc_t      = 2.2f;
    dcfg.p_deep            = 0.35f;
    dcfg.eg_anchor_empties = 12;
    dcfg.fast_gate         = true;
    dcfg.gen_id            = 7u;
    dcfg.seed              = 0xE7AD0C22ULL;

    train::DcrSelfPlayStats st{};
    {
        train::MmapRingBufferV2 rv2;
        CHECK(rv2.open(ring_p, 65536ULL, true, false));
        train::ForkQueue fq;
        std::vector<eval::EoFmEval> empty_pool;
        st = train::run_selfplay_dcr(ev, empty_pool, &mpc, rv2, &fq, dcfg);
        rv2.sync();
        rv2.close();
    }

    CHECK(st.games_completed == 20u);
    CHECK(st.samples_written > 0u);
    CHECK(st.pair_count >= 1u);

    {
        train::MmapRingBufferV2 rv2_ro;
        CHECK(rv2_ro.open(ring_p, 0ULL, false, true));
        const uint64_t n = rv2_ro.size();
        CHECK(n == st.samples_written);
        bool saw_single = false;
        bool saw_pair = false;
        for (uint64_t i = 0; i < n; ++i) {
            const train::Sample32& s = rv2_ro.at(i);
            if (s.weight_q8 > 0u) saw_single = true;
            if ((i & 1ULL) == 0ULL && i + 1ULL < n && (s.flags & S32_PAIR_FIRST) != 0u) {
                const train::Sample32& s2 = rv2_ro.at(i + 1ULL);
                if ((s2.flags & S32_PAIR_SECOND) != 0u && s.pair_salt != 0u && s.pair_salt == s2.pair_salt) {
                    saw_pair = true;
                }
            }
        }
        CHECK(saw_single && saw_pair);
        rv2_ro.close();
    }
    std::remove(ring_p.c_str());
    std::printf("[PASS] Phase E7-A selfplay-dcr eofm_50 smoke (games=%llu, samples=%llu, pairs=%llu, FastGate=ON)\n",
                static_cast<unsigned long long>(st.games_completed),
                static_cast<unsigned long long>(st.samples_written),
                static_cast<unsigned long long>(st.pair_count));
}

static void test_phase_e7c_skip_ladder_and_partial_proof(const std::vector<XotOpening>& openings) {
    // 1. E18-A white-symmetric endgame ladder schedule + WLD stage verification
    CHECK((build_eg_ladder_stages(16, true) == std::vector<uint8_t>{kLadderStageExact}));
    CHECK((build_eg_ladder_stages(17, true) == std::vector<uint8_t>{kLadderStageExact}));
    CHECK((build_eg_ladder_stages(18, true) == std::vector<uint8_t>{5, kLadderStageExact}));
    CHECK((build_eg_ladder_stages(19, true) == std::vector<uint8_t>{5, kLadderStageExact}));
    CHECK((build_eg_ladder_stages(20, true, 150) == std::vector<uint8_t>{5, kLadderStageExact}));
    CHECK((build_eg_ladder_stages(20, true, 149) == std::vector<uint8_t>{5, 3, kLadderStageExact}));
    CHECK((build_eg_ladder_stages(21, true, 220) == std::vector<uint8_t>{5, 3, kLadderStageExact}));
    CHECK((build_eg_ladder_stages(21, true, 219) == std::vector<uint8_t>{5, 3, kLadderStageWld}));
    CHECK((build_eg_ladder_stages(22, true, 520) == std::vector<uint8_t>{5, 3, kLadderStageWld, kLadderStageExact}));
    CHECK((build_eg_ladder_stages(22, true, 519) == std::vector<uint8_t>{5, 3, 2, kLadderStageWld}));
    CHECK((build_eg_ladder_stages(23, true) == std::vector<uint8_t>{5, 3, 2, kLadderStageWld}));
    CHECK((build_eg_ladder_stages(24, true) == std::vector<uint8_t>{5, 3, 2, kLadderStageWld}));
    CHECK((build_eg_ladder_stages(25, true) == std::vector<uint8_t>{5, 4, 3}));
    CHECK((build_eg_ladder_stages(26, true) == std::vector<uint8_t>{5, 4, 3}));
    CHECK((build_eg_ladder_stages(27, true) == std::vector<uint8_t>{5, 4}));
    CHECK((build_eg_ladder_stages(28, true) == std::vector<uint8_t>{5, 4}));
    CHECK((build_eg_ladder_stages(29, true) == std::vector<uint8_t>{5, 4}));
    CHECK((build_eg_ladder_stages(30, true) == std::vector<uint8_t>{5, 4}));
    CHECK((build_eg_ladder_stages(22, false) == std::vector<uint8_t>{kLadderStageExact}));

    // 2. Calibrated estimate_solvable_depth & budget concentration
    const int sd3000 = estimate_solvable_depth(3000);
    const int sd1000 = estimate_solvable_depth(1000);
    const int sd500  = estimate_solvable_depth(500);
    CHECK(sd3000 == 22);
    CHECK(sd1000 == 20);
    CHECK(sd500  == 19);
    int s48 = 0, h48 = 0, s20 = 0, h20 = 0;
    compute_move_time_budget(3000, 48, s48, h48);
    compute_move_time_budget(1500, 20, s20, h20);
    CHECK(s20 > s48 * 3);
    int s52 = 0, h52 = 0, s51 = 0, h51 = 0;
    compute_move_time_budget(3000, 52, s52, h52);
    compute_move_time_budget(3000, 51, s51, h51);
    CHECK(s51 >= s52 && (s51 - s52) <= 25); // E18-B: White unused endgame clock reflowed to midgame

    // 2b. E21-C: Recalibrated can_borrow_exact & MpcTable::kMaxDepth==24 regression assertions
    CHECK(can_borrow_exact(17, 1));
    CHECK(!can_borrow_exact(18, 24));
    CHECK(can_borrow_exact(18, 25));
    CHECK(!can_borrow_exact(19, 119));
    CHECK(can_borrow_exact(19, 120));
    CHECK(!can_borrow_exact(20, 149));
    CHECK(can_borrow_exact(20, 150));
    CHECK(!can_borrow_exact(21, 219));
    CHECK(can_borrow_exact(21, 220));
    CHECK(!can_borrow_exact(22, 519));
    CHECK(can_borrow_exact(22, 520));
    CHECK(!can_borrow_exact(23, 5000));

    // 3. Skip-level ladder + 50% time borrowing + zero overrun + exact TT partial proof commit
    MpcTable mpc;
    CHECK(mpc.load_csv("data/mpc_default.csv"));
    static_assert(MpcTable::kMaxDepth == 24, "MpcTable::kMaxDepth must be 24");
    for (int d = 17; d <= 24; ++d) {
        MpcEntry me{};
        CHECK(mpc.get_entry(30, d, me) && me.valid && me.sigma > 0.0f);
    }
    TranspositionTable tt(8);
    SearchEngine<eval::MobilityEval> eng(tt, &mpc, eval::MobilityEval{});

    // Construct a 20-empty position by playing from openings[0]
    Board b = openings[0].board;
    int ply = openings[0].ply;
    while (b.empties() > 20) {
        uint64_t m = bb::get_moves(b.P, b.O);
        if (m == 0ULL) {
            if (bb::get_moves(b.O, b.P) == 0ULL) break;
            b = apply_pass(b);
            continue;
        }
        int sq = bb::ctz(m);
        b = apply_move(b, sq, bb::calc_flip(b.P, b.O, sq));
        ++ply;
    }
    if (b.empties() == 20 && bb::get_moves(b.P, b.O) != 0ULL) {
        const uint64_t leg = bb::get_moves(b.P, b.O);
        SearchConfig sc{};
        sc.max_depth          = 60;
        sc.num_threads        = 4;
        sc.mpc_enabled        = true;
        sc.multi_stage_mpc    = true;
        sc.static_mpc         = true;
        sc.endgame_ladder     = true;
        sc.remaining_game_ms  = 600;
        compute_move_time_budget(sc.remaining_game_ms, 20, sc.soft_time_limit_ms, sc.time_limit_ms);

        const auto t0 = std::chrono::steady_clock::now();
        const auto res = eng.search(b.P, b.O, ply, sc);
        const double el_ms = std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - t0).count();
        CHECK(res.best_move >= 0 && res.best_move < 64 && ((leg >> res.best_move) & 1ULL));
        CHECK(el_ms < static_cast<double>(sc.remaining_game_ms)); // zero game-clock overrun

        // Exact TT hit at root with lo==hi must return in 1 node without re-running selective ladder
        const int leg_sq = bb::ctz(leg);
        tt.store(hash_board(b.P, b.O), 20, true, 0, 4, 4, static_cast<uint8_t>(leg_sq), eng.generation());
        const auto r_hit = eng.search(b.P, b.O, ply, sc);
        CHECK(r_hit.exact_endgame && r_hit.nodes == 1u && r_hit.best_move == leg_sq && r_hit.score == 4 * SCORE_UNIT);
    }

    std::printf("[PASS] Phase E7-C skip-level ladder, 50%% time borrowing, partial proof & zero overrun (sd3000=%d sd1000=%d)\n",
                sd3000, sd1000);
}

static void test_phase_e16c_sel_eg_nws_and_budget(const std::vector<XotOpening>& openings) {
    // 1. Endgame neural_scale clamp [0.90, 1.25] in calc_eg_margin & override_param_eg_c0
    MpcTable mpc;
    mpc.set_mean_leaf_sigma(4, 640.0f);
    mpc.override_param_eg_c0(3.50f, 1.0f);
    CHECK(mpc.has_param_eg());
    CHECK(std::abs(mpc.param_eg().c0 - 3.50f) < 1e-4f);
    CHECK(std::abs(mpc.param_eg().k_eg - 1.00f) < 1e-4f);
    for (int e = MpcTable::kEgMpcMinEmpties; e <= MpcTable::kEgMpcMaxEmpties; ++e) {
        MpcEntry ee{};
        CHECK(mpc.get_eg_entry(e, ee));
        CHECK(ee.valid && ee.sigma > 0.0f);
    }
    const MpcEntry unit_e{1.0f, 0.0f, 1000.0f, true};
    const int m_low  = mpc.calc_eg_margin(unit_e, 1.0f, 40, 100u);   // clamped to 0.90 -> 900
    const int m_mid  = mpc.calc_eg_margin(unit_e, 1.0f, 40, 640u);   // 1.00 -> 1000
    const int m_high = mpc.calc_eg_margin(unit_e, 1.0f, 40, 5000u);  // clamped to 1.25 -> 1250
    CHECK(m_low == 900);
    CHECK(m_mid == 1000);
    CHECK(m_high == 1250);

    // 2. Iterative even-disc NWS selective endgame convergence (20..22e strict, 23..24e timed ladder safety)
    mpc.set_param_mid(MpcTable::ParamMid{});
    TranspositionTable tt(8);
    SearchEngine<eval::MobilityEval> eng(tt, &mpc, eval::MobilityEval{});
    int tested_emp = 0;
    int converged_nws = 0;
    for (int target_e = 20; target_e <= 24; ++target_e) {
        int ply = 0;
        const Board b = find_rollout_board(openings, static_cast<size_t>(target_e - 18), target_e, ply);
        if (b.empties() != target_e || bb::get_moves(b.P, b.O) == 0ULL) continue;
        const uint64_t leg = bb::get_moves(b.P, b.O);
        SearchConfig sc{};
        sc.max_depth              = 60;
        sc.endgame_exact_empties  = 12;
        sc.endgame_mpc_empties    = 24;
        sc.endgame_mpc_leaf_exact = 12;
        sc.num_threads            = 2;
        sc.mpc_enabled            = true;
        sc.multi_stage_mpc        = true;
        sc.static_mpc             = true;
        sc.endgame_ladder         = true;
        sc.remaining_game_ms      = 4000;
        sc.soft_time_limit_ms     = (target_e <= 22) ? 400 : 300;
        sc.time_limit_ms          = (target_e <= 22) ? 2500 : 900;
        tt.clear();
        const auto res = eng.search(b.P, b.O, ply, sc);
        CHECK(res.best_move >= 0 && res.best_move < 64 && ((leg >> res.best_move) & 1ULL));
        CHECK(res.score >= -SCORE_MAX && res.score <= SCORE_MAX);
        CHECK(res.completed_depth >= 1);
        if (target_e <= 22) {
            CHECK(res.completed_depth == target_e);
        }
        if (res.completed_depth == target_e && !res.exact_endgame) {
            CHECK((res.score % (2 * SCORE_UNIT)) == 0);
            ++converged_nws;
        }
        ++tested_emp;
    }
    CHECK(tested_emp == 5);
    CHECK(converged_nws >= 2);

    // 3. E18-B White unused clock reflow to midgame (51e, 43e, 29e: sw >= sb, bounded diff) & 24..21e concentration
    const int mid_evens[] = {52, 44, 30};
    for (int e : mid_evens) {
        int sb = 0, hb = 0, sw = 0, hw = 0;
        compute_move_time_budget(3000, e, sb, hb);
        compute_move_time_budget(3000, e - 1, sw, hw);
        CHECK(sw >= sb && sw * 100 <= sb * 120);
        CHECK(hw >= hb && hw * 100 <= hb * 120);
    }
    int s48 = 0, h48 = 0, s30 = 0, h30 = 0, s24 = 0, h24 = 0, s22 = 0, h22 = 0, s20 = 0, h20 = 0;
    compute_move_time_budget(3000, 48, s48, h48);
    compute_move_time_budget(3000, 30, s30, h30);
    compute_move_time_budget(3000, 24, s24, h24);
    compute_move_time_budget(3000, 22, s22, h22);
    compute_move_time_budget(3000, 20, s20, h20);
    CHECK(s24 > s30);
    CHECK(s22 > s24);
    CHECK(s20 > 3 * s48);
    CHECK(h24 > s24 && h22 > s22);

    // 4. Phase E16-C2 regression: partial-bound exact TT hit (score_lo != score_hi, MOVE_NONE) must NEVER return d=0
    {
        int ply20 = 0;
        const Board b20 = find_rollout_board(openings, 2, 20, ply20);
        CHECK(b20.empties() == 20);
        const uint64_t leg20 = bb::get_moves(b20.P, b20.O);
        CHECK(leg20 != 0ULL);
        tt.clear();
        tt.store(hash_board(b20.P, b20.O), 20, true, 0,
                 static_cast<int16_t>(-SCORE_INF), static_cast<int16_t>(0),
                 MOVE_NONE, 0, 1);
        SearchConfig sc20{};
        sc20.max_depth              = 60;
        sc20.endgame_exact_empties  = 12;
        sc20.endgame_mpc_empties    = 24;
        sc20.endgame_mpc_leaf_exact = 12;
        sc20.num_threads            = 2;
        sc20.mpc_enabled            = true;
        sc20.multi_stage_mpc        = true;
        sc20.static_mpc             = true;
        sc20.endgame_ladder         = true;
        sc20.remaining_game_ms      = 500;
        sc20.soft_time_limit_ms     = 40;
        sc20.time_limit_ms          = 60;
        const auto res20 = eng.search(b20.P, b20.O, ply20, sc20);
        CHECK(res20.completed_depth >= 1);
        CHECK(res20.best_move >= 0 && res20.best_move < 64 && ((leg20 >> res20.best_move) & 1ULL));
    }

    std::printf("[PASS] Phase E16-C/C2 EG-MPC [0.90,1.25] scale, override_param_eg_c0, sel_eg NWS (20..24e), partial-TT non-d0 & symmetric budget\n");
}

static void test_phase_e18a_d2_static_mpc_and_parity_lock(const std::vector<XotOpening>& openings) {
    // 1. eg_mpc_shallow_depth(21) == 5 and # mean_leaf_sigma: CSV parsing
    CHECK(eg_mpc_shallow_depth(20) == 4);
    CHECK(eg_mpc_shallow_depth(21) == 5);
    CHECK(eg_mpc_shallow_depth(22) == 4);
    {
        const std::string csv_p = "/tmp/p2c_test_e18a_mls.csv";
        {
            std::ofstream ofs(csv_p);
            ofs << "# mean_leaf_sigma: 410.0 420.0 430.0 440.0 450.0 460.0\n"
                << "ply_bucket,depth,d_shallow,a,b,sigma\n"
                << "0,4,2,1.0,0.0,300.0\n";
        }
        MpcTable mt;
        CHECK(mt.load_csv(csv_p));
        std::remove(csv_p.c_str());
        CHECK(std::abs(mt.mean_leaf_sigma(0) - 410.0f) < 0.1f);
        CHECK(std::abs(mt.mean_leaf_sigma(5) - 460.0f) < 0.1f);
    }

    // 2. d==2 static_mpc node reduction & midgame even-depth parity lock (no +1 odd tail)
    MpcTable mpc;
    CHECK(mpc.load_csv("data/mpc_default.csv"));
    auto w2 = std::make_shared<eval::P2CoreV2Eval::Weights>(eval::P2CoreV2Eval::kMaxStages);
    uint64_t seed = 0xE18A1234ULL;
    auto next_u64 = [&]() noexcept -> uint64_t {
        seed += 0x9E3779B97F4A7C15ULL;
        uint64_t z = seed;
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
        return z ^ (z >> 31);
    };
    for (int st = 0; st < eval::P2CoreV2Eval::kMaxStages; ++st) {
        auto& tab = w2->stages[static_cast<size_t>(st)];
        tab.linear_bias = static_cast<int32_t>((st - 30) * 11);
        for (int dp = 0; dp < eval::P2CoreV2Eval::kSurplusStates; ++dp) {
            tab.surplus[dp] = static_cast<int16_t>((dp - 32) * 23);
        }
        for (int k = 0; k < 256; ++k) {
            const uint32_t idx = static_cast<uint32_t>(next_u64() % eval::P2CoreV2Eval::kTotalStates);
            tab.w[idx] = static_cast<int16_t>(static_cast<int64_t>(next_u64() % 1025ULL) - 512);
        }
        tab.nl_enabled = 1u;
    }
    w2->symmetrize();
    eval::P2CoreV2Eval ev(w2, true, false);

    int ply_mid = 0;
    const Board b_mid = find_rollout_board(openings, 0, 36, ply_mid);
    CHECK(b_mid.empties() == 36);
    const uint64_t leg = bb::get_moves(b_mid.P, b_mid.O);
    CHECK(leg != 0ULL);

    TranspositionTable tt(8);
    SearchEngine<eval::P2CoreV2Eval> eng(tt, &mpc, ev);

    SearchConfig sc_off{};
    sc_off.max_depth = 6;
    sc_off.endgame_exact_empties = 12;
    sc_off.num_threads = 1;
    sc_off.mpc_enabled = true;
    sc_off.static_mpc = false;
    sc_off.d1_skip_moves_empties = 20;
    sc_off.d2_tt_probe = true;
    sc_off.static_mpc_d2_t_offset = 0.35f;
    tt.clear();
    eng.clear_aux_tt();
    const auto r_off = eng.search(b_mid.P, b_mid.O, ply_mid, sc_off);
    CHECK(r_off.best_move >= 0 && r_off.best_move < 64 && ((leg >> r_off.best_move) & 1ULL));

    SearchConfig sc_on = sc_off;
    sc_on.static_mpc = true;
    tt.clear();
    eng.clear_aux_tt();
    const auto r_on = eng.search(b_mid.P, b_mid.O, ply_mid, sc_on);
    CHECK(r_on.best_move >= 0 && r_on.best_move < 64 && ((leg >> r_on.best_move) & 1ULL));
    CHECK(r_on.nodes <= r_off.nodes);

    // Timed midgame search with soft_time_limit_ms > 0 must stay strictly even depth (parity lock)
    SearchConfig sc_timed = sc_on;
    sc_timed.max_depth = 60;
    sc_timed.soft_time_limit_ms = 25;
    sc_timed.time_limit_ms = 80;
    sc_timed.remaining_game_ms = 1000;
    tt.clear();
    eng.clear_aux_tt();
    const auto r_timed = eng.search(b_mid.P, b_mid.O, ply_mid, sc_timed);
    CHECK(r_timed.best_move >= 0 && r_timed.best_move < 64 && ((leg >> r_timed.best_move) & 1ULL));
    CHECK(r_timed.completed_depth >= 2 && (r_timed.completed_depth & 1) == 0);

    std::printf("[PASS] Phase E18-A d==2 static_mpc (nodes %llu -> %llu), mean_leaf_sigma CSV & even-parity lock (d=%d)\n",
                static_cast<unsigned long long>(r_off.nodes),
                static_cast<unsigned long long>(r_on.nodes),
                r_timed.completed_depth);
}


static void test_phase_e18b_mid_mo_and_mpc_d3(const std::vector<XotOpening>& openings) {
    MpcTable mpc;
    CHECK(mpc.load_csv("data/mpc_default.csv"));

    // Build synthetic 60-stage P2CoreV2Eval
    auto w2 = std::make_shared<eval::P2CoreV2Eval::Weights>(eval::P2CoreV2Eval::kMaxStages);
    uint64_t seed = 0xE18B5678ULL;
    auto next_u64 = [&]() noexcept -> uint64_t {
        seed += 0x9E3779B97F4A7C15ULL;
        uint64_t z = seed;
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
        return z ^ (z >> 31);
    };
    for (int st = 0; st < eval::P2CoreV2Eval::kMaxStages; ++st) {
        auto& tab = w2->stages[static_cast<size_t>(st)];
        tab.linear_bias = static_cast<int32_t>((st - 30) * 9);
        for (int dp = 0; dp < eval::P2CoreV2Eval::kSurplusStates; ++dp) {
            tab.surplus[dp] = static_cast<int16_t>((dp - 32) * 19);
        }
        for (int k = 0; k < 256; ++k) {
            const uint32_t idx = static_cast<uint32_t>(next_u64() % eval::P2CoreV2Eval::kTotalStates);
            tab.w[idx] = static_cast<int16_t>(static_cast<int64_t>(next_u64() % 1025ULL) - 512);
        }
        tab.nl_enabled = 1u;
    }
    w2->symmetrize();
    eval::P2CoreV2Eval ev(w2, true, false);

    // Build synthetic 6-stage MidMoEval
    auto mid_mo = std::make_shared<eval::MidMoEval>();
    mid_mo->init();
    for (int st = 0; st < eval::MidMoEval::kNumStages; ++st) {
        mid_mo->bias[st][0] = static_cast<int32_t>((st - 3) * 4);
        mid_mo->bias[st][1] = static_cast<int32_t>((st - 3) * 4 - 2);
        int8_t* w = mid_mo->weights.data() + static_cast<size_t>(st) * static_cast<size_t>(eval::MidMoEval::kNumStates);
        for (int k = 0; k < 1024; ++k) {
            const uint32_t idx = static_cast<uint32_t>(next_u64() % eval::MidMoEval::kNumStates);
            w[idx] = static_cast<int8_t>(static_cast<int64_t>(next_u64() % 65ULL) - 32);
        }
    }
    mid_mo->symmetrize();
    mid_mo->loaded = true;
    CHECK(mid_mo->is_valid());

    int ply_mid = 0;
    const Board b_mid = find_rollout_board(openings, 1, 36, ply_mid);
    CHECK(b_mid.empties() == 36);
    const uint64_t leg = bb::get_moves(b_mid.P, b_mid.O);
    CHECK(leg != 0ULL);

    TranspositionTable tt(8);
    SearchEngine<eval::P2CoreV2Eval> eng(tt, &mpc, ev);
    eng.set_midgame_mo(mid_mo);
    CHECK(eng.midgame_mo() == mid_mo.get());

    // 1. Midgame d=10 search with 6-stage MidMoEval, 1-ply top-K MO, ETC pre_key, mid_mpc_d3, mid_mpc_recursive
    SearchConfig sc10{};
    sc10.max_depth = 10;
    sc10.endgame_exact_empties = 12;
    sc10.num_threads = 1;
    sc10.mpc_enabled = true;
    sc10.multi_stage_mpc = true;
    sc10.static_mpc = true;
    sc10.mid_mpc_recursive = true;
    sc10.mid_mpc_d3 = true;
    sc10.mo_1ply_top_k = 5;
    sc10.etc_min_depth = 6;
    tt.clear();
    eng.clear_aux_tt();
    const auto r10 = eng.search(b_mid.P, b_mid.O, ply_mid, sc10);
    CHECK(r10.best_move >= 0 && r10.best_move < 64 && ((leg >> r10.best_move) & 1ULL));
    CHECK(r10.completed_depth == 10);
    CHECK(r10.score >= -SCORE_MAX && r10.score <= SCORE_MAX);

    // 2. mid_mpc_d3 = true reduces (or matches) node count vs mid_mpc_d3 = false at d=7
    SearchConfig sc_d3_off{};
    sc_d3_off.max_depth = 7;
    sc_d3_off.endgame_exact_empties = 12;
    sc_d3_off.num_threads = 1;
    sc_d3_off.mpc_enabled = true;
    sc_d3_off.static_mpc = true;
    sc_d3_off.mid_mpc_d3 = false;
    sc_d3_off.mo_1ply_top_k = 5;
    sc_d3_off.etc_min_depth = 6;
    tt.clear();
    eng.clear_aux_tt();
    const auto r_d3_off = eng.search(b_mid.P, b_mid.O, ply_mid, sc_d3_off);
    CHECK(r_d3_off.best_move >= 0 && r_d3_off.best_move < 64 && ((leg >> r_d3_off.best_move) & 1ULL));

    SearchConfig sc_d3_on = sc_d3_off;
    sc_d3_on.mid_mpc_d3 = true;
    tt.clear();
    eng.clear_aux_tt();
    const auto r_d3_on = eng.search(b_mid.P, b_mid.O, ply_mid, sc_d3_on);
    CHECK(r_d3_on.best_move >= 0 && r_d3_on.best_move < 64 && ((leg >> r_d3_on.best_move) & 1ULL));
    CHECK(r_d3_on.nodes <= r_d3_off.nodes);

    std::printf("[PASS] Phase E18-B MidMoEval d=10 (nodes=%llu) & mid_mpc_d3 (nodes %llu -> %llu)\n",
                static_cast<unsigned long long>(r10.nodes),
                static_cast<unsigned long long>(r_d3_off.nodes),
                static_cast<unsigned long long>(r_d3_on.nodes));
}

static void test_phase_e19a_pava_eg_mpc(const std::vector<XotOpening>& openings) {
    namespace fs = std::filesystem;

    // 1. weighted_pava_nondecreasing: exact values, monotonicity, weighted mean preservation
    {
        const std::vector<double> y = {4.0, 2.0, 5.0, 3.0, 6.0};
        const std::vector<double> w = {1.0, 3.0, 2.0, 2.0, 1.0};
        const auto fit = p2c::train::detail::weighted_pava_nondecreasing(y, w);
        CHECK(fit.size() == y.size());
        const double expected[5] = {2.5, 2.5, 4.0, 4.0, 6.0};
        double sum_wy = 0.0, sum_wf = 0.0;
        for (size_t i = 0u; i < y.size(); ++i) {
            CHECK(std::abs(fit[i] - expected[i]) < 1.0e-12);
            if (i + 1u < y.size()) CHECK(fit[i] <= fit[i + 1u] + 1.0e-12);
            sum_wy += w[i] * y[i];
            sum_wf += w[i] * fit[i];
        }
        CHECK(std::abs(sum_wy - sum_wf) < 1.0e-12);
    }

    // 2. Parity-split weighted PAVA endgame calibration + CSV save/reload preservation (not overwritten by # param_eg:)
    {
        std::vector<TrainingSample> pool;
        uint64_t rng = 0xE19A9A7AULL;
        auto next_u64 = [&]() -> uint64_t {
            uint64_t z = (rng += 0x9E3779B97F4A7C15ULL);
            z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
            z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
            return z ^ (z >> 31);
        };
        for (size_t i = 0; i < 120 && !openings.empty(); ++i) {
            Board b = openings[i % openings.size()].board;
            int ply = openings[i % openings.size()].ply;
            while (b.empties() >= 13) {
                uint64_t m = bb::get_moves(b.P, b.O);
                if (!m) {
                    if (!bb::get_moves(b.O, b.P)) break;
                    b = apply_pass(b);
                    continue;
                }
                if (b.empties() <= 50) {
                    TrainingSample s{};
                    s.P = b.P;
                    s.O = b.O;
                    s.ply = static_cast<uint8_t>(ply);
                    pool.push_back(s);
                }
                const int n = bb::popcount(m);
                int pick = static_cast<int>(next_u64() % static_cast<uint64_t>(n));
                int sq = MOVE_NONE;
                while (m) {
                    const int s = bb::ctz(m);
                    m &= (m - 1);
                    if (pick-- == 0) { sq = s; break; }
                }
                b = apply_move(b, sq, bb::calc_flip(b.P, b.O, sq));
                ++ply;
            }
        }

        const std::string csv_path = "/tmp/p2c_test_e19a_pava_eg.csv";
        fs::remove(csv_path);

        MpcCalibConfig mcfg{};
        mcfg.max_depth            = 6;
        mcfg.samples_per_bucket   = 16;
        mcfg.num_threads          = 2;
        mcfg.calibrate_endgame    = true;
        mcfg.eg_max_empties       = 18;
        mcfg.eg_samples_per_empty = 32;
        mcfg.eg_k_scale           = 0.78f;
        mcfg.eg_use_pava          = true;

        MpcTable cal_mpc;
        const auto cr = calibrate_mpc(MobilityEval{}, pool, csv_path, mcfg, &cal_mpc);
        CHECK(cr.saved);
        CHECK(cr.eg_pairs_fitted > 0);

        MpcTable reloaded;
        CHECK(reloaded.load_csv(csv_path));
        CHECK(reloaded.has_eg_entries());

        // Reloaded eg_sigma_units must match calibrated PAVA values (not overwritten by # param_eg:)
        for (int e = MpcTable::kEgMpcMinEmpties; e <= MpcTable::kEgMpcMaxEmpties; ++e) {
            const float s_cal = cal_mpc.eg_sigma_units(e, p2c::search::eg_mpc_shallow_depth(e));
            const float s_rel = reloaded.eg_sigma_units(e, p2c::search::eg_mpc_shallow_depth(e));
            CHECK(s_rel >= 128.0f);
            CHECK(std::abs(s_cal - s_rel) < 0.05f);
            MpcEntry ee{};
            CHECK(reloaded.get_eg_entry(e, ee));
            CHECK(ee.valid && std::abs(ee.sigma - s_rel) < 0.05f);
        }

        // Monotonic non-decreasing within even series (14,16,...,30) and odd series (13,15,...,29)
        for (int e = 16; e <= 30; e += 2) {
            CHECK(reloaded.eg_sigma_units(e, p2c::search::eg_mpc_shallow_depth(e)) + 1.0e-3f >= reloaded.eg_sigma_units(e - 2, p2c::search::eg_mpc_shallow_depth(e - 2)));
        }
        for (int e = 15; e <= 29; e += 2) {
            CHECK(reloaded.eg_sigma_units(e, p2c::search::eg_mpc_shallow_depth(e)) + 1.0e-3f >= reloaded.eg_sigma_units(e - 2, p2c::search::eg_mpc_shallow_depth(e - 2)));
        }

        fs::remove(csv_path);
    }

    // 3. Explicit CSV conflict test: # eg_mpc: rows MUST take precedence over # param_eg:
    {
        const std::string csv_path = "/tmp/p2c_test_e19a_eg_precedence.csv";
        fs::remove(csv_path);
        {
            std::FILE* fp = std::fopen(csv_path.c_str(), "w");
            CHECK(fp != nullptr);
            std::fprintf(fp, "ply_bucket,depth,ds,a,b,sigma\n");
            std::fprintf(fp, "0,4,%d,1.000000,0.000000,256.0000\n", p2c::search::eg_d2_shallow_depth(4));
            std::fprintf(fp, "# param_eg: 12.000000 0.500000 0.150000 0.780000\n");
            std::fprintf(fp, "# eg_mpc: 19,%d,1.000000,0.000000,912.5000\n", p2c::search::eg_mpc_shallow_depth(19));
            std::fprintf(fp, "# eg_mpc: 20,%d,1.000000,0.000000,777.2500\n", p2c::search::eg_mpc_shallow_depth(20));
            std::fclose(fp);
        }
        MpcTable tbl;
        CHECK(tbl.load_csv(csv_path));
        CHECK(std::abs(tbl.eg_sigma_units(19, p2c::search::eg_mpc_shallow_depth(19)) - 912.5f) < 0.05f);
        CHECK(std::abs(tbl.eg_sigma_units(20, p2c::search::eg_mpc_shallow_depth(20)) - 777.25f) < 0.05f);
        MpcEntry e19{}, e20{};
        CHECK(tbl.get_eg_entry(19, e19) && std::abs(e19.sigma - 912.5f) < 0.05f);
        CHECK(tbl.get_eg_entry(20, e20) && std::abs(e20.sigma - 777.25f) < 0.05f);
        // Unspecified empties still fall back to # param_eg:
        CHECK(tbl.eg_sigma_units(22, p2c::search::eg_mpc_shallow_depth(22)) > 0.0f);
        fs::remove(csv_path);
    }

    std::printf("[PASS] Phase E19-A Parity-Split Weighted PAVA Endgame MPC & CSV Precedence\n");
}


static void test_phase_e20_p2core_v3_search_smoke(const std::vector<XotOpening>& openings) {
    using p2c::eval::P2CoreV3Eval;
    auto w = std::make_shared<P2CoreV3Eval::Weights>(P2CoreV3Eval::kMaxStages);
    uint64_t rng = 0xE205EA6CULL;
    auto next_u64 = [&]() -> uint64_t {
        uint64_t z = (rng += 0x9E3779B97F4A7C15ULL);
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
        return z ^ (z >> 31);
    };
    for (int st = 0; st < P2CoreV3Eval::kMaxStages; ++st) {
        auto& tab = w->stages[static_cast<size_t>(st)];
        tab.linear_bias = static_cast<int32_t>((st - 30) * 7);
        for (int dp = 0; dp < P2CoreV3Eval::kSurplusStates; ++dp) {
            tab.surplus[dp] = static_cast<int16_t>((dp - 32) * 16);
        }
        for (int pm = 0; pm < P2CoreV3Eval::kParityStates; ++pm) {
            tab.parity_lut[pm] = static_cast<int16_t>(static_cast<int64_t>(next_u64() % 121ULL) - 60);
        }
        for (int m = 0; m < P2CoreV3Eval::kPotMobStates; ++m) {
            tab.potmob_diff[m] = static_cast<int16_t>((m - 32) * 12);
        }
        for (int e = 0; e < P2CoreV3Eval::kEdgeStabStates; ++e) {
            tab.edge_stab_diff[e] = static_cast<int16_t>((e - 16) * 20);
        }
        for (int k = 0; k < 512; ++k) {
            tab.w_i8[next_u64() % P2CoreV3Eval::kV3NumI8States] = static_cast<int8_t>(static_cast<int64_t>(next_u64() % 121ULL) - 60);
        }
        for (int k = 0; k < 256; ++k) {
            tab.w_i16[next_u64() % P2CoreV3Eval::kV3NumI16States] = static_cast<int16_t>(static_cast<int64_t>(next_u64() % 401ULL) - 200);
        }
        tab.qb_enabled = 1u;
        for (int k = 0; k < P2CoreV3Eval::kQuadBilinearDim; ++k) {
            tab.qb_w[k] = static_cast<int16_t>(static_cast<int64_t>(next_u64() % 201ULL) - 100);
        }
    }
    w->symmetrize();

    MpcTable mpc;
    CHECK(mpc.load_csv("data/mpc_default.csv"));
    TranspositionTable tt(8);
    SearchEngine<P2CoreV3Eval> engine(tt, &mpc, P2CoreV3Eval(w, true, false));

    // 1. Midgame d=8 (1T & 4T)
    int ply36 = 0;
    const Board b36 = find_rollout_board(openings, 3, 36, ply36);
    SearchConfig sc_mid{};
    sc_mid.max_depth             = 8;
    sc_mid.endgame_exact_empties = 14;
    sc_mid.endgame_mpc_empties   = 0;
    sc_mid.mpc_enabled           = true;
    sc_mid.num_threads           = 1;
    const auto r1 = engine.search(b36.P, b36.O, ply36, sc_mid);
    CHECK(std::abs(r1.score) < SCORE_ABORT);
    CHECK(r1.best_move >= 0 && r1.best_move < 64);
    CHECK(((bb::get_moves(b36.P, b36.O) >> r1.best_move) & 1ULL) != 0ULL);

    tt.clear();
    sc_mid.num_threads = 4;
    const auto r4 = engine.search(b36.P, b36.O, ply36, sc_mid);
    CHECK(std::abs(r4.score) < SCORE_ABORT);
    CHECK(r4.best_move >= 0 && r4.best_move < 64);
    CHECK(((bb::get_moves(b36.P, b36.O) >> r4.best_move) & 1ULL) != 0ULL);

    // 2. Exact endgame (empties=14)
    int ply14 = 0;
    const Board b14 = find_rollout_board(openings, 7, 14, ply14);
    SearchConfig sc_eg{};
    sc_eg.max_depth             = 8;
    sc_eg.endgame_exact_empties = 14;
    sc_eg.endgame_mpc_empties   = 0;
    sc_eg.mpc_enabled           = false;
    sc_eg.num_threads           = 1;
    tt.clear();
    const auto reg = engine.search(b14.P, b14.O, ply14, sc_eg);
    CHECK(reg.exact_endgame);
    TranspositionTable ref_tt(8);
    int ref_mv = MOVE_NONE;
    uint64_t ref_nodes = 0;
    const int exact_disc = solve_endgame_nws(b14.P, b14.O, ref_tt, 1, ref_mv, ref_nodes, 0);
    CHECK(reg.score == exact_disc * SCORE_UNIT);

    std::printf("[PASS] Phase E20 P2CoreV3Eval SearchEngine smoke (midgame d=8 1T/4T + exact endgame e=14)\n");
}


static void test_phase_e21c_param_eg_v2_and_sel_eg(const std::vector<XotOpening>& openings) {
    namespace fs = std::filesystem;

    // 1. 5-element & legacy 4-element # param_eg: CSV roundtrip
    {
        const std::string p5 = "/tmp/p2c_test_e21c_param_eg5.csv";
        const std::string p4 = "/tmp/p2c_test_e21c_param_eg4.csv";
        fs::remove(p5);
        fs::remove(p4);
        {
            std::FILE* fp = std::fopen(p5.c_str(), "w");
            CHECK(fp != nullptr);
            std::fprintf(fp, "# param_eg: 4.10000,1.12000,0.47500,0.40000,0.78000\n");
            std::fprintf(fp, "ply_bucket,depth,d_shallow,a,b,sigma\n");
            std::fprintf(fp, "0,4,%d,1.00000,0.000,256.000\n", eg_d2_shallow_depth(4));
            std::fclose(fp);
        }
        {
            std::FILE* fp = std::fopen(p4.c_str(), "w");
            CHECK(fp != nullptr);
            std::fprintf(fp, "# param_eg: 4.10000,0.50000,0.15000,0.78000\n");
            std::fprintf(fp, "ply_bucket,depth,d_shallow,a,b,sigma\n");
            std::fprintf(fp, "0,4,%d,1.00000,0.000,256.000\n", eg_d2_shallow_depth(4));
            std::fclose(fp);
        }

        MpcTable t5, t4;
        CHECK(t5.load_csv(p5));
        CHECK(t5.has_param_eg());
        CHECK(std::abs(t5.param_eg().c0 - 4.10f) < 1.0e-4f);
        CHECK(std::abs(t5.param_eg().c_odd - 1.12f) < 1.0e-4f);
        CHECK(std::abs(t5.param_eg().gamma1 - 0.475f) < 1.0e-4f);
        CHECK(std::abs(t5.param_eg().gamma2 - 0.400f) < 1.0e-4f);
        CHECK(std::abs(t5.param_eg().k_eg - 0.780f) < 1.0e-4f);
        for (int e = MpcTable::kEgMpcMinEmpties; e <= MpcTable::kEgMpcMaxEmpties; ++e) {
            const int ds = eg_mpc_shallow_depth(e);
            const float expected = MpcTable::eval_param_eg_units(t5.param_eg(), e, ds);
            CHECK(std::abs(t5.eg_sigma_units(e, ds) - expected) < 0.05f);
        }
        // Same (empties - ds) and ds check: odd empties multiplies by c_odd
        {
            const float s_ev = MpcTable::eval_param_eg_units(t5.param_eg(), 20, 4);
            const float s_od = MpcTable::eval_param_eg_units(t5.param_eg(), 21, 5);
            CHECK(s_ev > 128.0f && s_od > 128.0f);
            // At identical (empties-ds, ds) with forced parity comparison:
            const MpcTable::ParamEg pe_unit{4.10f, 1.00f, 0.475f, 0.400f, 0.780f};
            const float s_od_1 = MpcTable::eval_param_eg_units(pe_unit, 21, 5);
            CHECK(std::abs(s_od / s_od_1 - 1.12f) < 1.0e-3f);
        }

        CHECK(t4.load_csv(p4));
        CHECK(t4.has_param_eg());
        CHECK(std::abs(t4.param_eg().c0 - 4.10f) < 1.0e-4f);
        CHECK(std::abs(t4.param_eg().c_odd - 1.00f) < 1.0e-4f);
        CHECK(std::abs(t4.param_eg().gamma1 - 0.500f) < 1.0e-4f);
        CHECK(std::abs(t4.param_eg().gamma2 - 0.150f) < 1.0e-4f);
        CHECK(std::abs(t4.param_eg().k_eg - 0.780f) < 1.0e-4f);

        fs::remove(p5);
        fs::remove(p4);
    }

    // 2. Default eg_use_pava=false calibrate_mpc 5-element CSV roundtrip
    {
        MpcCalibConfig def_cfg{};
        CHECK(!def_cfg.eg_use_pava);

        std::vector<TrainingSample> pool;
        uint64_t rng = 0xE21C0001ULL;
        auto next_u64 = [&]() -> uint64_t {
            uint64_t z = (rng += 0x9E3779B97F4A7C15ULL);
            z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
            z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
            return z ^ (z >> 31);
        };
        for (size_t i = 0; i < 64 && !openings.empty(); ++i) {
            Board b = openings[i % openings.size()].board;
            int ply = openings[i % openings.size()].ply;
            while (b.empties() >= 13) {
                uint64_t m = bb::get_moves(b.P, b.O);
                if (!m) {
                    if (!bb::get_moves(b.O, b.P)) break;
                    b = apply_pass(b);
                    continue;
                }
                if (b.empties() <= 50) {
                    TrainingSample s{};
                    s.P = b.P;
                    s.O = b.O;
                    s.ply = static_cast<uint8_t>(ply);
                    pool.push_back(s);
                }
                const int n = bb::popcount(m);
                int pick = static_cast<int>(next_u64() % static_cast<uint64_t>(n));
                int sq = MOVE_NONE;
                while (m) {
                    const int s = bb::ctz(m);
                    m &= (m - 1);
                    if (pick-- == 0) { sq = s; break; }
                }
                b = apply_move(b, sq, bb::calc_flip(b.P, b.O, sq));
                ++ply;
            }
        }

        const std::string csv_path = "/tmp/p2c_test_e21c_param_eg_cal.csv";
        fs::remove(csv_path);

        MpcCalibConfig mcfg{};
        mcfg.max_depth            = 6;
        mcfg.samples_per_bucket   = 16;
        mcfg.num_threads          = 2;
        mcfg.calibrate_endgame    = true;
        mcfg.eg_max_empties       = 18;
        mcfg.eg_samples_per_empty = 32;
        mcfg.eg_k_scale           = 0.78f;

        MpcTable cal_mpc;
        const auto cr = calibrate_mpc(MobilityEval{}, pool, csv_path, mcfg, &cal_mpc);
        CHECK(cr.saved);
        CHECK(cr.eg_pairs_fitted > 0);
        CHECK(cr.param_eg.c0 >= 0.5f && cr.param_eg.c0 <= 12.0f);
        CHECK(cr.param_eg.c_odd >= 0.85f && cr.param_eg.c_odd <= 1.25f);
        CHECK(cr.param_eg.gamma1 >= 0.15f && cr.param_eg.gamma1 <= 0.75f);
        CHECK(cr.param_eg.gamma2 >= 0.15f && cr.param_eg.gamma2 <= 0.75f);

        MpcTable reloaded;
        CHECK(reloaded.load_csv(csv_path));
        CHECK(reloaded.has_param_eg());
        CHECK(std::abs(reloaded.param_eg().c0 - cr.param_eg.c0) < 1.0e-3f);
        CHECK(std::abs(reloaded.param_eg().c_odd - cr.param_eg.c_odd) < 1.0e-3f);
        CHECK(std::abs(reloaded.param_eg().gamma1 - cr.param_eg.gamma1) < 1.0e-3f);
        CHECK(std::abs(reloaded.param_eg().gamma2 - cr.param_eg.gamma2) < 1.0e-3f);
        for (int e = MpcTable::kEgMpcMinEmpties; e <= MpcTable::kEgMpcMaxEmpties; ++e) {
            const int ds = eg_mpc_shallow_depth(e);
            const float expected = MpcTable::eval_param_eg_units(reloaded.param_eg(), e, ds);
            CHECK(std::abs(reloaded.eg_sigma_units(e, ds) - expected) < 0.05f);
        }
        fs::remove(csv_path);
    }

    // 3. SearchConfig::endgame_mpc_leaf_exact == 14 & selective endgame e=20..22 with EGMO3 Top-4 1-ply
    {
        SearchConfig def_sc{};
        CHECK(def_sc.endgame_mpc_leaf_exact == 14);
        CHECK(def_sc.eg_1ply_min_empties == 22);
        CHECK(def_sc.eg_1ply_top_k == 4);

        auto mo3 = std::make_shared<EndgameMoEval>();
        mo3->init_v3(2);
        mo3->version = 3;
        mo3->loaded  = true;
        uint64_t rng = 0xE21CE603ULL;
        for (size_t i = 0; i < 2048; ++i) {
            rng = (rng ^ (rng >> 30)) * 0xBF58476D1CE4E5B9ULL + 17ULL;
            mo3->weights_v3[rng % mo3->weights_v3.size()] = static_cast<int8_t>(static_cast<int64_t>(rng % 81ULL) - 40);
        }
        CHECK(mo3->is_v3());

        MpcTable mpc;
        CHECK(mpc.load_csv("data/mpc_default.csv"));
        TranspositionTable tt(8);
        SearchEngine<MobilityEval> eng(tt, &mpc, MobilityEval{});
        eng.set_endgame_mo(mo3);

        SearchConfig sc{};
        sc.max_depth             = 10;
        sc.endgame_exact_empties = 14;
        sc.endgame_mpc_empties   = 24;
        sc.endgame_mpc_t         = 1.85f;
        sc.mpc_enabled           = true;
        sc.num_threads           = 1;
        sc.time_limit_ms         = 1500;

        for (int target_e = 20; target_e <= 22; ++target_e) {
            int ply = 0;
            const Board b = find_rollout_board(openings, static_cast<size_t>(target_e - 17), target_e, ply);
            tt.clear();
            const auto r = eng.search(b.P, b.O, ply, sc);
            CHECK(!r.exact_endgame);
            CHECK(std::abs(r.score) < SCORE_ABORT);
            CHECK(r.best_move >= 0 && r.best_move < 64);
            CHECK(((bb::get_moves(b.P, b.O) >> r.best_move) & 1ULL) != 0ULL);

            // TT entry for root (empties > 14) must NOT be polluted with is_exact == true
            TTData tte{};
            if (tt.probe(hash_board(b.P, b.O), tte)) {
                CHECK(!tte.is_exact);
            }
            // Phase E22-B: RAII compact guard must restore local_tt compact_mode to false
            CHECK(eng.main_local_tt() != nullptr);
            CHECK(!eng.main_local_tt()->is_compact());
        }
    }

    std::printf("[PASS] Phase E21-C ParamEgV2 (c_odd/Huber IRLS), leaf_exact=14 & EGMO3 Top-4 1-ply sel_eg\n");
}

void test_phase_e22c_spsa_and_params(const std::vector<XotOpening>& openings) {
    // 1. Default zero-diff for compute_move_time_budget (e=1..60) and MobilityEval d=8 search
    const SearchConfig def_cfg{};
    for (int rem : {300, 1500, 5000}) {
        for (int e = 1; e <= 60; ++e) {
            int s1 = 0, h1 = 0, s2 = 0, h2 = 0;
            compute_move_time_budget(rem, e, s1, h1);
            compute_move_time_budget(rem, e, s2, h2, &def_cfg);
            CHECK(s1 == s2 && h1 == h2);
        }
    }

    const auto all_specs = make_spsa_all_specs(def_cfg);
    CHECK(all_specs.size() == 20u);
    CHECK(make_spsa_group1_specs(def_cfg).size() == 13u);
    CHECK(make_spsa_group2_specs(def_cfg).size() == 7u);

    const std::string p_def = "/tmp/p2c_e22c_def_params.txt";
    std::vector<std::pair<std::string, double>> def_kvs;
    for (const auto& sp : all_specs) def_kvs.emplace_back(sp.name, sp.init);
    CHECK(save_search_params_file(p_def, def_kvs, "default 20-var params"));

    SearchConfig loaded_def{};
    CHECK(load_search_params_file(p_def, loaded_def));
    CHECK(!apply_search_param_kv(loaded_def, "nonexistent_param_xyz", 1.0));
    (void)std::remove(p_def.c_str());

    {
        MobilityEval ev{};
        TranspositionTable tt1(4), tt2(4);
        SearchEngine<MobilityEval> eng1(tt1, nullptr, ev);
        SearchEngine<MobilityEval> eng2(tt2, nullptr, ev);
        SearchConfig sc1 = def_cfg;
        SearchConfig sc2 = loaded_def;
        sc1.max_depth = sc2.max_depth = 8;
        sc1.endgame_exact_empties = sc2.endgame_exact_empties = 10;
        sc1.num_threads = sc2.num_threads = 1;
        const auto& op = openings[0];
        const auto r1 = eng1.search(op.board.P, op.board.O, op.ply, sc1);
        const auto r2 = eng2.search(op.board.P, op.board.O, op.ply, sc2);
        CHECK(r1.best_move == r2.best_move);
        CHECK(r1.score == r2.score);
        CHECK(r1.nodes == r2.nodes);
    }

    // 2. Clock symmetry & 20-var (+3 extra) save/load round-trip
    {
        SearchConfig tm_pert{};
        tm_pert.tm_w_open     = 1.15f;
        tm_pert.tm_w_mid_late = 1.85f;
        tm_pert.tm_w_eg_21_24 = 2.40f;
        tm_pert.tm_hard_mult  = 1.15f;
        for (int e = 17; e <= 52; ++e) {
            int s = 0, h = 0;
            compute_move_time_budget(3000, e, s, h, &tm_pert);
            CHECK(s >= 5 && s <= h && h <= 3000);
        }
        const int sym_evens[] = {52, 44, 30, 24};
        for (int e : sym_evens) {
            int sb = 0, hb = 0, sw = 0, hw = 0;
            compute_move_time_budget(3000, e, sb, hb, &tm_pert);
            compute_move_time_budget(3000, e - 1, sw, hw, &tm_pert);
            CHECK(sw >= sb && sw * 100 <= sb * 120);
            CHECK(hw >= hb && hw * 100 <= hb * 120);
        }

        const std::string p_rt = "/tmp/p2c_e22c_rt_params.txt";
        const std::vector<std::pair<std::string, double>> rt_kvs = {
            {"mpc_t_base", 0.95}, {"eg_k_scale", 0.12}, {"mpc_dyn_t_slope", 0.04},
            {"static_mpc_d2_t_offset", 0.42}, {"mid_mpc_d3_t_offset", 0.22},
            {"static_mpc_d8_t_offset", 1.25}, {"mid_mpc_gate_k", 0.62},
            {"eg_mpc_gate_k", 1.15}, {"rec_var_w_eg", 0.20}, {"eg_child_t_offset", 0.52},
            {"mo_1ply_top_k", 6.0}, {"etc_min_depth", 7.0}, {"d1_skip_moves_empties", 22.0},
            {"tm_w_open", 0.82}, {"tm_w_mid_late", 1.68}, {"tm_w_eg_21_24", 2.25},
            {"tm_hard_mult", 1.08}, {"tm_pred_2ply_coef", 0.92}, {"eg_borrow_scale", 1.15},
            {"eg_ladder_kappa_scale", 0.95}, {"endgame_mpc_leaf_exact", 13.0},
            {"eg_1ply_min_empties", 21.0}, {"eg_1ply_top_k", 5.0}
        };
        CHECK(save_search_params_file(p_rt, rt_kvs, "round-trip test"));
        SearchConfig rt{};
        CHECK(load_search_params_file(p_rt, rt));
        (void)std::remove(p_rt.c_str());

        CHECK(std::abs(rt.mpc_t_base - 0.95f) < 1e-4f);
        CHECK(std::abs(rt.eg_k_scale - 0.12f) < 1e-4f);
        CHECK(std::abs(rt.mpc_dyn_t_slope - 0.04f) < 1e-4f);
        CHECK(std::abs(rt.static_mpc_d2_t_offset - 0.42f) < 1e-4f);
        CHECK(std::abs(rt.mid_mpc_d3_t_offset - 0.22f) < 1e-4f);
        CHECK(std::abs(rt.static_mpc_d8_t_offset - 1.25f) < 1e-4f);
        CHECK(std::abs(rt.mid_mpc_gate_k - 0.62f) < 1e-4f);
        CHECK(std::abs(rt.eg_mpc_gate_k - 1.15f) < 1e-4f);
        CHECK(std::abs(rt.rec_var_w_eg - 0.20f) < 1e-4f);
        CHECK(std::abs(rt.eg_child_t_offset - 0.52f) < 1e-4f);
        CHECK(rt.mo_1ply_top_k == 6);
        CHECK(rt.etc_min_depth == 7);
        CHECK(rt.d1_skip_moves_empties == 22);
        CHECK(std::abs(rt.tm_w_open - 0.82f) < 1e-4f);
        CHECK(std::abs(rt.tm_w_mid_late - 1.68f) < 1e-4f);
        CHECK(std::abs(rt.tm_w_eg_21_24 - 2.25f) < 1e-4f);
        CHECK(std::abs(rt.tm_hard_mult - 1.08f) < 1e-4f);
        CHECK(std::abs(rt.tm_pred_2ply_coef - 0.92f) < 1e-4f);
        CHECK(std::abs(rt.eg_borrow_scale - 1.15f) < 1e-4f);
        CHECK(std::abs(rt.eg_ladder_kappa_scale - 0.95f) < 1e-4f);
        CHECK(rt.endgame_mpc_leaf_exact == 13);
        CHECK(rt.eg_1ply_min_empties == 21);
        CHECK(rt.eg_1ply_top_k == 5);
    }

    // 3. D4 non-overlapping 64-opening training pool
    MobilityEval mob_ev{};
    const auto train_ops = generate_spsa_training_openings(mob_ev, openings, 64, 4.0, 0xE22C0001ULL);
    CHECK(train_ops.size() == 64u);
    {
        std::unordered_set<uint64_t> hold_hashes;
        for (const auto& op : openings) {
            for (int sym = 0; sym < 8; ++sym) {
                hold_hashes.insert(hash_board(transform_bb(op.board.P, sym), transform_bb(op.board.O, sym)));
            }
        }
        std::unordered_set<uint64_t> seen_train;
        for (const auto& op : train_ops) {
            CHECK(op.ply >= 8 && op.ply <= 10);
            CHECK(bb::get_moves(op.board.P, op.board.O) != 0ULL);
            const auto eo = mob_ev.evaluate(op.board.P, op.board.O, op.ply);
            CHECK(std::abs(static_cast<double>(eo.score)) / static_cast<double>(SCORE_UNIT) <= 4.0 + 1e-9);
            const uint64_t h = hash_board(op.board.P, op.board.O);
            CHECK(hold_hashes.find(h) == hold_hashes.end());
            CHECK(seen_train.find(h) == seen_train.end());
            for (int sym = 0; sym < 8; ++sym) {
                seen_train.insert(hash_board(transform_bb(op.board.P, sym), transform_bb(op.board.O, sym)));
            }
        }
    }

    // 3b. Stateful P2CoreV3Eval (random non-zero weights, un-reset) -> evaluate_stateless safety
    {
        using p2c::eval::P2CoreV3Eval;
        auto w = std::make_shared<P2CoreV3Eval::Weights>(P2CoreV3Eval::kMaxStages);
        uint64_t r = 0xE22C57A7ULL;
        auto nxt = [&]() -> uint64_t {
            uint64_t z = (r += 0x9E3779B97F4A7C15ULL);
            z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
            z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
            return z ^ (z >> 31);
        };
        for (int st = 0; st < P2CoreV3Eval::kMaxStages; ++st) {
            auto& tab = w->stages[static_cast<size_t>(st)];
            tab.linear_bias = static_cast<int32_t>((st - 30) * 3);
            for (int dp = 0; dp < P2CoreV3Eval::kSurplusStates; ++dp) {
                tab.surplus[dp] = static_cast<int16_t>((dp - 32) * 4);
            }
            for (int k = 0; k < 256; ++k) {
                tab.w_i8[nxt() % P2CoreV3Eval::kV3NumI8States] = static_cast<int8_t>(static_cast<int64_t>(nxt() % 17ULL) - 8);
            }
            for (int k = 0; k < 128; ++k) {
                tab.w_i16[nxt() % P2CoreV3Eval::kV3NumI16States] = static_cast<int16_t>(static_cast<int64_t>(nxt() % 33ULL) - 16);
            }
        }
        P2CoreV3Eval v3_ev(w); // Intentionally NOT reset() before calling generate_spsa_training_openings
        const auto v3_ops = generate_spsa_training_openings(v3_ev, openings, 16, 4.0, 0xE22C0002ULL);
        CHECK(v3_ops.size() == 16u);
        for (const auto& op : v3_ops) {
            const auto eo = v3_ev.evaluate_stateless(op.board.P, op.board.O, op.ply);
            CHECK(std::abs(static_cast<double>(eo.score)) / static_cast<double>(SCORE_UNIT) <= 4.0 + 1e-9);
        }
    }

    // 4. 4T in-process SPSA smoke (Group 1 & Group 2; game-level 4T dispatch on pairs_per_iter=2)
    CHECK(std::abs(spsa_game_utility(0)) < 1e-12);
    CHECK(std::abs(spsa_game_utility(10) + spsa_game_utility(-10)) < 1e-12);

    auto run_smoke = [&](const std::string& tag, const std::vector<SpsaParamSpec>& specs,
                         const std::string& init_file = "", float expect_mpc_t = -1.0f) {
        SpsaConfig scfg{};
        scfg.init_params_file    = init_file;
        scfg.iters               = 4;
        scfg.pairs_per_iter      = 2;
        scfg.num_threads         = 4;
        scfg.tt_mb               = 4;
        scfg.game_time_ms        = 20;
        scfg.forfeit_on_time     = false;
        scfg.depth               = 8;
        scfg.endgame_empties     = 10;
        scfg.endgame_mpc_empties = 0;
        scfg.mpc_enabled         = false;
        scfg.multi_stage_mpc     = false;
        scfg.static_mpc          = false;
        scfg.endgame_ladder      = false;
        scfg.monitor_every       = 2;
        scfg.monitor_pairs       = 4;
        scfg.abort_elo_drop      = -1000.0;
        scfg.verbose             = false;
        scfg.out_final_params    = "/tmp/p2c_e22c_" + tag + "_final.txt";
        scfg.out_polyak_params   = "/tmp/p2c_e22c_" + tag + "_polyak.txt";
        scfg.trace_csv           = "/tmp/p2c_e22c_" + tag + "_trace.csv";

        const auto res = run_spsa_tune(mob_ev, nullptr, train_ops, openings, specs, scfg);
        CHECK(res.completed_iters == 4);
        CHECK(res.total_games == 16);
        CHECK(!res.aborted_early);
        CHECK(res.final_params.size() == specs.size());
        CHECK(res.polyak_params.size() == specs.size());

        for (size_t i = 0; i < specs.size(); ++i) {
            CHECK(res.final_params[i].second >= specs[i].lo - 1e-9 &&
                  res.final_params[i].second <= specs[i].hi + 1e-9);
            CHECK(res.polyak_params[i].second >= specs[i].lo - 1e-9 &&
                  res.polyak_params[i].second <= specs[i].hi + 1e-9);
            if (specs[i].is_int) {
                CHECK(std::abs(res.final_params[i].second - std::round(res.final_params[i].second)) < 1e-9);
                CHECK(std::abs(res.polyak_params[i].second - std::round(res.polyak_params[i].second)) < 1e-9);
            }
        }

        // Verify CSV lines (1 header + 4 data rows)
        {
            std::ifstream cfs(scfg.trace_csv);
            CHECK(static_cast<bool>(cfs));
            int lines = 0;
            std::string ln;
            while (std::getline(cfs, ln)) {
                if (!ln.empty()) ++lines;
            }
            CHECK(lines == 5);
        }

        // Verify final & polyak params files reload cleanly (and preserve init_params_file keys)
        SearchConfig r_fin{}, r_pol{};
        CHECK(load_search_params_file(scfg.out_final_params, r_fin));
        CHECK(load_search_params_file(scfg.out_polyak_params, r_pol));
        if (expect_mpc_t > 0.0f) {
            CHECK(std::abs(r_fin.mpc_t_base - expect_mpc_t) < 1e-4f);
            CHECK(std::abs(r_pol.mpc_t_base - expect_mpc_t) < 1e-4f);
        }

        (void)std::remove(scfg.out_final_params.c_str());
        (void)std::remove(scfg.out_polyak_params.c_str());
        (void)std::remove(scfg.trace_csv.c_str());
    };

    SearchConfig g1_init_cfg = def_cfg;
    g1_init_cfg.mpc_t_base = 0.95f;
    run_smoke("g1", make_spsa_group1_specs(g1_init_cfg));
    const std::string g1_seed_file = "/tmp/p2c_e22c_g1_seed.txt";
    CHECK(save_search_params_file(g1_seed_file, {{"mpc_t_base", 0.95}}, "g1 carry-over test"));
    run_smoke("g2", make_spsa_group2_specs(def_cfg), g1_seed_file, 0.95f);
    (void)std::remove(g1_seed_file.c_str());

    // Time-forfeit unit test: 1ms clock with depth=20 must forfeit (-64 or +64)
    {
        TranspositionTable tt_fb(4), tt_fw(4);
        SearchEngine<MobilityEval> eng_fb(tt_fb, nullptr, mob_ev);
        SearchEngine<MobilityEval> eng_fw(tt_fw, nullptr, mob_ev);
        SearchConfig sc_forf = def_cfg;
        sc_forf.max_depth = 20;
        sc_forf.endgame_exact_empties = 10;
        sc_forf.num_threads = 1;
        uint64_t f_nodes = 0;
        const int f_diff = play_single_arena_game(
            eng_fb, eng_fw, openings[0], sc_forf, sc_forf, f_nodes, 1, nullptr, nullptr, true
        );
        CHECK(f_diff == -64 || f_diff == 64);
    }

    // SPSA smoke with forfeit_on_time=true and adequate clock
    {
        SpsaConfig scfg{};
        scfg.iters               = 2;
        scfg.pairs_per_iter      = 2;
        scfg.num_threads         = 2;
        scfg.tt_mb               = 4;
        scfg.game_time_ms        = 200;
        scfg.forfeit_on_time     = true;
        scfg.depth               = 6;
        scfg.endgame_empties     = 10;
        scfg.endgame_mpc_empties = 0;
        scfg.mpc_enabled         = false;
        scfg.multi_stage_mpc     = false;
        scfg.static_mpc          = false;
        scfg.endgame_ladder      = false;
        scfg.monitor_every       = 0;
        scfg.verbose             = false;
        const auto res = run_spsa_tune(mob_ev, nullptr, train_ops, openings, make_spsa_group1_specs(def_cfg), scfg);
        CHECK(res.completed_iters == 2);
        CHECK(res.total_games == 8);
    }

    // P2-2: 0-byte init_params_file monitor must not hit failbit, and init_params_file overrides theta initial values
    {
        const std::string empty_seed = "/tmp/p2c_p22_empty.txt";
        {
            std::ofstream ofs(empty_seed, std::ios::trunc);
            CHECK(static_cast<bool>(ofs));
        }
        SpsaConfig scfg{};
        scfg.iters               = 1;
        scfg.pairs_per_iter      = 1;
        scfg.depth               = 2;
        scfg.endgame_empties     = 8;
        scfg.endgame_wld_empties = 0;
        scfg.endgame_mpc_empties = 0;
        scfg.mpc_enabled         = false;
        scfg.num_threads         = 2;
        scfg.tt_mb               = 4;
        scfg.monitor_every       = 1;
        scfg.monitor_pairs       = 1;
        scfg.abort_elo_drop      = -1000.0;
        scfg.init_params_file    = empty_seed;
        scfg.out_final_params    = "/tmp/p2c_p22_fin.txt";
        scfg.out_polyak_params   = "/tmp/p2c_p22_pol.txt";
        scfg.verbose             = false;
        const auto res0 = run_spsa_tune(mob_ev, nullptr, train_ops, openings, make_spsa_group1_specs(def_cfg), scfg);
        CHECK(res0.completed_iters == 1);
        SearchConfig r_fin{};
        CHECK(load_search_params_file(scfg.out_final_params, r_fin));
        (void)std::remove(empty_seed.c_str());
        (void)std::remove(scfg.out_final_params.c_str());
        (void)std::remove(scfg.out_polyak_params.c_str());

        const std::string ov_seed = "/tmp/p2c_p22_override.txt";
        CHECK(save_search_params_file(ov_seed, {{"mpc_t_base", 1.12}}, "p2-2 override test"));
        SpsaConfig ocfg = scfg;
        ocfg.monitor_every    = 0;
        ocfg.init_params_file = ov_seed;
        ocfg.out_final_params = "/tmp/p2c_p22_ov_fin.txt";
        ocfg.out_polyak_params = "/tmp/p2c_p22_ov_pol.txt";
        ocfg.trace_csv        = "/tmp/p2c_p22_ov_trace.csv";
        auto g1_specs = make_spsa_group1_specs(def_cfg);
        g1_specs[0].c_end = 0.0; // zero perturbation so final theta[0] equals initial theta[0]
        g1_specs[0].r_end = 0.0;
        const auto res1 = run_spsa_tune(mob_ev, nullptr, train_ops, openings, g1_specs, ocfg);
        CHECK(res1.completed_iters == 1);
        CHECK(std::abs(res1.final_params[0].second - 1.12) < 1e-6);
        (void)std::remove(ov_seed.c_str());
        (void)std::remove(ocfg.out_final_params.c_str());
        (void)std::remove(ocfg.out_polyak_params.c_str());
        (void)std::remove(ocfg.trace_csv.c_str());
    }

    std::printf("[PASS] Phase E22-C SPSA (4T in-process G1/G2, D4 openings, 20-var params & TM zero-diff)\n");
}

static void test_p0_pre_e23a_regressions(const std::vector<XotOpening>& openings) {
    // 1. Takizawa (2023) 33-legal-move reachable position
    const char* seq = "F5F6E6F4G7C6G3E7D6F3E3D3B7D7C2G2G1C3B2B3B4F7G5C4C7C8E2";
    Board b = Board::initial();
    int ply = 0;
    for (int i = 0; seq[i] != '\0'; i += 2) {
        if (bb::get_moves(b.P, b.O) == 0ULL) {
            b = apply_pass(b);
        }
        const int col = std::tolower(static_cast<unsigned char>(seq[i])) - 'a';
        const int row = seq[i + 1] - '1';
        CHECK(col >= 0 && col < 8 && row >= 0 && row < 8);
        const int sq = row * 8 + col;
        const uint64_t leg = bb::get_moves(b.P, b.O);
        CHECK(((leg >> sq) & 1ULL) != 0ULL);
        b = apply_move(b, sq, bb::calc_flip(b.P, b.O, sq));
        ++ply;
    }
    const uint64_t moves33 = bb::get_moves(b.P, b.O);
    CHECK(bb::popcount(moves33) == 33);

    {
        TranspositionTable tt33(4);
        SearchEngine<eval::MobilityEval> eng33(tt33, nullptr, eval::MobilityEval{});
        SearchConfig sc33{};
        sc33.max_depth   = 4;
        sc33.num_threads = 1;
        sc33.mpc_enabled = false;
        const auto res33 = eng33.search(b.P, b.O, ply, sc33);
        CHECK(res33.best_move >= 0 && res33.best_move < 64 && ((moves33 >> res33.best_move) & 1ULL));
    }

    // 2. do_eg_safety / run_sel_eg_nws must NOT pollute TT with is_exact=true when mpc_lvl > 0
    {
        MpcTable mpc;
        CHECK(mpc.load_csv("data/mpc_default.csv"));
        int eg_ply = 0;
        const Board eg_b = find_rollout_board(openings, 0, 19, eg_ply);
        CHECK(eg_b.empties() == 19);
        const uint64_t eg_leg = bb::get_moves(eg_b.P, eg_b.O);
        CHECK(eg_leg != 0ULL);

        TranspositionTable tt_eg(8);
        SearchEngine<eval::MobilityEval> eng_eg(tt_eg, &mpc, eval::MobilityEval{});
        SearchConfig sc_eg{};
        sc_eg.max_depth              = 60;
        sc_eg.endgame_exact_empties  = 19;
        sc_eg.endgame_mpc_empties    = 24;
        sc_eg.endgame_mpc_leaf_exact = 12;
        sc_eg.endgame_ladder         = false;
        sc_eg.mpc_enabled            = true;
        sc_eg.multi_stage_mpc        = true;
        sc_eg.num_threads            = 1;
        sc_eg.soft_time_limit_ms     = 1;
        sc_eg.time_limit_ms          = 2000;

        const auto res_eg = eng_eg.search(eg_b.P, eg_b.O, eg_ply, sc_eg);
        CHECK(res_eg.best_move >= 0 && res_eg.best_move < 64 && ((eg_leg >> res_eg.best_move) & 1ULL));
        CHECK(!res_eg.exact_endgame);

        TTData td{};
        if (tt_eg.probe(hash_board(eg_b.P, eg_b.O), td)) {
            CHECK(!td.is_exact);
        }
    }

    std::printf("[PASS] P0 pre-E23-A regressions (33-move board & selective-EG TT non-pollution)\n");
}

static void test_phase_e23a_clock_and_borrow() {
    // 1. E23-B: Opening boost reverted (midgame depth preserved) & Black/White symmetry
    int s52 = 0, h52 = 0, s51 = 0, h51 = 0, s48 = 0, h48 = 0;
    compute_move_time_budget(3000, 52, s52, h52);
    compute_move_time_budget(3000, 51, s51, h51);
    compute_move_time_budget(3000, 48, s48, h48);
    CHECK(s52 == 166);
    CHECK(s51 == 171);
    CHECK(s52 > s48);
    CHECK(s51 >= s52 && s51 * 100 <= s52 * 120);

    SearchConfig hi_open{};
    hi_open.tm_w_open = 1.20f;
    int s52_hi = 0, h52_hi = 0, s51_hi = 0, h51_hi = 0;
    compute_move_time_budget(3000, 52, s52_hi, h52_hi, &hi_open);
    compute_move_time_budget(3000, 51, s51_hi, h51_hi, &hi_open);
    CHECK(s52_hi > s52);
    CHECK(s51_hi >= s52_hi && s51_hi * 100 <= s52_hi * 120);

    // 2. 19..22e moderate hard_frac relaxation
    int s21 = 0, h21 = 0, s19 = 0, h19 = 0;
    compute_move_time_budget(371, 21, s21, h21);
    compute_move_time_budget(147, 19, s19, h19);
    CHECK(h21 >= 195 && h21 <= 371);
    CHECK(h19 >= 98 && h19 <= 147);

    // 3. E23-B exact_borrow_budget_ms() boundary checks (protects 18e) & zero overrun
    CHECK(std::abs(exact_borrow_budget_ms(19, 147, 102.0) - 110.25) < 1e-6);
    CHECK(std::abs(exact_borrow_budget_ms(20, 214, 149.0) - 149.0) < 1e-6);
    CHECK(std::abs(exact_borrow_budget_ms(21, 371, 201.0) - 215.18) < 1e-6);

    const int emp_list[] = {18, 19, 20, 21, 22};
    const int rem_list[] = {80, 120, 147, 200, 371, 500, 1000};
    for (int e : emp_list) {
        for (int rem : rem_list) {
            int s = 0, h = 0;
            compute_move_time_budget(rem, e, s, h);
            const double b = exact_borrow_budget_ms(e, rem, static_cast<double>(h));
            CHECK(b >= static_cast<double>(h));
            CHECK(b < static_cast<double>(rem));
        }
    }

    std::printf("[PASS] Phase E23-B clock & borrow (52e=%dms 51e=%dms 48e=%dms, h21=%dms h19=%dms)\n",
                s52, s51, s48, h21, h19);
}

static void test_phase_e24_correction_history(const std::vector<arena::XotOpening>& openings) {
    // 1. Unit test: 4-table CorrectionHistory probe, convergence, clamping, clear, and independence
    {
        search::detail::CorrectionHistory ch;
        const Board b0 = openings.front().board;
        const uint64_t P = b0.P;
        const uint64_t O = b0.O;
        const int ply = openings.front().ply;
        const int emp = b0.empties();
        CHECK(ch.probe(P, O, ply, emp, 19) == 0);

        // Repeatedly update with +2.5 discs (+320 units) at depth=6 -> positive convergence & <= kMaxCorr
        for (int i = 0; i < 20; ++i) {
            ch.update(P, O, ply, emp, 19, 6, 320);
        }
        const int c1 = ch.probe(P, O, ply, emp, 19);
        CHECK(c1 > 100 && c1 <= search::detail::CorrectionHistory::kMaxCorr);

        // prev_sq independence (cont_ table)
        const int c_diff_prev = ch.probe(P, O, ply, emp, 20);
        CHECK(c_diff_prev > 0 && c_diff_prev < c1);

        // Center-only perturbation (d4=27, e4=28, d5=35, e5=36) -> center_ table independence
        const int c_diff_center = ch.probe(P ^ (1ULL << 27), O ^ (1ULL << 28), ply, emp, 19);
        CHECK(c_diff_center != c1);

        // Edge-only perturbation (c1=2) -> edge_ table independence
        const int c_diff_edge = ch.probe(P ^ (1ULL << 2), O ^ (1ULL << 3), ply, emp, 19);
        CHECK(c_diff_edge != c1);

        // Corner2x2 perturbation (a1=0) -> corner_cx_ table independence
        const int c_diff_corner = ch.probe(P ^ 1ULL, O ^ (1ULL << 7), ply, emp, 19);
        CHECK(c_diff_corner != c1);

        ch.clear();
        CHECK(ch.probe(P, O, ply, emp, 19) == 0);
    }

    // 2. Parameter KV roundtrip & [0.0, 2.0] clamping for corr_hist_scale
    {
        search::SearchConfig sc{};
        double v = -1.0;
        CHECK(search::get_search_param_kv(sc, "corr_hist_scale", v));
        CHECK(std::abs(v - 1.0) < 1e-9);
        CHECK(search::apply_search_param_kv(sc, "corr_hist_scale", 1.45));
        CHECK(search::get_search_param_kv(sc, "corr_hist_scale", v));
        CHECK(std::abs(v - 1.45) < 1e-6);
        CHECK(search::apply_search_param_kv(sc, "corr_hist_scale", -5.0));
        CHECK(std::abs(sc.corr_hist_scale - 0.0f) < 1e-6f);
        CHECK(search::apply_search_param_kv(sc, "corr_hist_scale", 5.0));
        CHECK(std::abs(sc.corr_hist_scale - 2.0f) < 1e-6f);
    }

    // 3. Search 0-diff when OFF, 1T/4T Lazy SMP midgame + clear_aux_tt, and exact endgame invariance
    {
        eval::NullEval nev;
        search::TranspositionTable tt_off(4);
        search::TranspositionTable tt_on(4);
        search::SearchEngine<eval::NullEval> eng_off(tt_off, nullptr, nev);
        search::SearchEngine<eval::NullEval> eng_on(tt_on, nullptr, nev);

        const auto& op = openings.front();
        search::SearchConfig cfg_off{};
        cfg_off.max_depth = 6;
        cfg_off.num_threads = 1;
        cfg_off.use_corr_hist = false;

        const auto r_off = eng_off.search(op.board.P, op.board.O, op.ply, cfg_off);
        CHECK(eng_off.main_corr_hist() == nullptr);
        CHECK(r_off.best_move != MOVE_NONE);

        // 1T & 4T Lazy SMP with use_corr_hist = true
        search::SearchConfig cfg_on = cfg_off;
        cfg_on.use_corr_hist = true;
        cfg_on.corr_hist_scale = 1.0f;
        const auto r_on_1t = eng_on.search(op.board.P, op.board.O, op.ply, cfg_on);
        CHECK(eng_on.main_corr_hist() != nullptr);
        CHECK(r_on_1t.best_move != MOVE_NONE);
        CHECK(std::abs(r_on_1t.score) <= SCORE_MAX);

        cfg_on.num_threads = 4;
        const auto r_on_4t = eng_on.search(op.board.P, op.board.O, op.ply, cfg_on);
        CHECK(r_on_4t.best_move != MOVE_NONE);
        CHECK(std::abs(r_on_4t.score) <= SCORE_MAX);

        eng_on.clear_aux_tt();
        CHECK(eng_on.main_corr_hist()->probe(op.board.P, op.board.O, op.ply, op.board.empties(), MOVE_NONE) == 0);

        // Exact endgame (empties <= 12) must match bit-for-bit regardless of use_corr_hist
        Board eg = op.board;
        int eg_ply = op.ply;
        uint64_t rng = 242424ULL;
        while (eg.empties() > 11) {
            const uint64_t m = bb::get_moves(eg.P, eg.O);
            if (m == 0ULL) {
                if (bb::get_moves(eg.O, eg.P) == 0ULL) break;
                eg = apply_pass(eg);
                continue;
            }
            std::vector<int> mvs;
            uint64_t mm = m;
            while (mm) {
                mvs.push_back(bb::ctz(mm));
                mm &= (mm - 1ULL);
            }
            rng = rng * 6364136223846793005ULL + 1442695040888963407ULL;
            const int pick = mvs[static_cast<size_t>((rng >> 32) % mvs.size())];
            eg = apply_move(eg, pick, bb::calc_flip(eg.P, eg.O, pick));
            ++eg_ply;
        }
        if (eg.empties() > 0 && eg.empties() <= 12) {
            tt_off.clear();
            tt_on.clear();
            eng_off.clear_aux_tt();
            eng_on.clear_aux_tt();
            search::SearchConfig ecfg{};
            ecfg.max_depth = 12;
            ecfg.endgame_exact_empties = 12;
            ecfg.num_threads = 1;
            ecfg.use_corr_hist = false;
            const auto eg_off = eng_off.search(eg.P, eg.O, eg_ply, ecfg);
            ecfg.use_corr_hist = true;
            const auto eg_on  = eng_on.search(eg.P, eg.O, eg_ply, ecfg);
            CHECK(eg_off.score == eg_on.score);
        }
    }

    // Fixed-point probe_q8 vs double reference across scales {0.0, 0.75, 1.0, 1.45, 2.0}
    {
        search::detail::CorrectionHistory ch;
        const Board b0 = openings[0].board;
        for (int iter = 0; iter < 64; ++iter) {
            const uint64_t P = b0.P ^ (static_cast<uint64_t>(iter) << 16);
            const uint64_t O = b0.O & ~P;
            ch.update(P, O, 12 + (iter & 15), 32 - (iter & 7), static_cast<uint8_t>(iter & 63), 6,
                      ((iter & 1) ? 1 : -1) * 512);
        }
        const float scales[] = {0.0f, 0.75f, 1.0f, 1.45f, 2.0f};
        for (int iter = 0; iter < 32; ++iter) {
            const uint64_t P = b0.P ^ (static_cast<uint64_t>(iter) << 16);
            const uint64_t O = b0.O & ~P;
            const int ply = 12 + (iter & 15);
            const int emp = 32 - (iter & 7);
            const uint8_t psq = static_cast<uint8_t>(iter & 63);
            const int raw_c1 = ch.probe_q8(P, O, ply, emp, psq, 256);
            CHECK(raw_c1 == ch.probe(P, O, ply, emp, psq, 1.0f));
            for (float sc : scales) {
                const int32_t sq8 = static_cast<int32_t>(std::lround(static_cast<double>(sc) * 256.0));
                const int got_q8  = ch.probe_q8(P, O, ply, emp, psq, sq8);
                const int got_flt = ch.probe(P, O, ply, emp, psq, sc);
                CHECK(got_q8 == got_flt);
                const int approx_ref = static_cast<int>(std::lround(static_cast<double>(raw_c1) * static_cast<double>(sc)));
                CHECK(std::abs(got_q8 - approx_ref) <= 2);
            }
        }
    }

    // mpc_tt_store = true stores non-exact mpc_level > 0 bounds without polluting subsequent full-width search
    {
        search::MpcTable mpc;
        CHECK(mpc.load_csv("data/mpc_default.csv"));
        search::TranspositionTable tt_mpc(4);
        search::TranspositionTable tt_clean(4);
        search::SearchEngine<eval::MobilityEval> eng_mpc(tt_mpc, &mpc, eval::MobilityEval{});
        search::SearchEngine<eval::MobilityEval> eng_clean(tt_clean, nullptr, eval::MobilityEval{});

        search::SearchConfig mcfg{};
        mcfg.max_depth             = 6;
        mcfg.endgame_exact_empties = 0;
        mcfg.num_threads           = 1;
        mcfg.mpc_enabled           = true;
        mcfg.mpc_level             = 2;
        mcfg.mpc_t_base            = 1.55f;
        mcfg.mpc_tt_store          = true;

        search::SearchConfig fcfg{};
        fcfg.max_depth             = 6;
        fcfg.endgame_exact_empties = 0;
        fcfg.num_threads           = 1;
        fcfg.mpc_enabled           = false;

        for (size_t i = 0; i < 6; ++i) {
            const auto& op = openings[i];
            const auto r_mpc = eng_mpc.search(op.board.P, op.board.O, op.ply, mcfg);
            CHECK(std::abs(r_mpc.score) < SCORE_ABORT);

            // Re-use the SAME un-cleared tt_mpc for a full-width non-MPC search:
            // must match an empty-TT full-width search bit-for-bit!
            const auto r_after = eng_mpc.search(op.board.P, op.board.O, op.ply, fcfg);
            tt_clean.clear();
            const auto r_clean = eng_clean.search(op.board.P, op.board.O, op.ply, fcfg);
            CHECK(r_after.score == r_clean.score);
        }
    }

    std::printf("[PASS] Phase E24 4-table Multi-Correction History (unit, KV, fixed-point q8, mpc_tt_store, 1T/4T SMP & exact invariance)\n");
}

static void test_mpc_calib_v2_wrapped_and_treestrap() {
    const std::string ring_p = "/tmp/p2c_test_mpc_v2_wrap.ring";
    std::remove(ring_p.c_str());

    MmapRingBufferV2 ring;
    CHECK(ring.open(ring_p, 64, true));

    std::vector<Sample32> singles;
    singles.reserve(96);
    for (int i = 0; i < 96; ++i) {
        Sample32 s{};
        s.P = 0x0000000810000000ULL | static_cast<uint64_t>(i);
        s.O = 0x0000001008000000ULL;
        s.weight_q8 = 256u;
        s.pair_salt = 0u;
        s.depth_eff = 6u;
        if (i < 32) {
            s.gen_id = 0u;
            s.ply    = 10u;
        } else if (i < 64) {
            s.gen_id = 1u;
            s.ply    = 15u;
        } else {
            s.gen_id = 2u;
            const int k = i - 64;
            if (k < 8) {
                s.flags     = S32_OFFPOLICY_TRUNC;
                s.lambda_q8 = S32_LAM_TS_UPPER;
                s.ply       = 21u;
            } else if (k < 16) {
                s.flags     = S32_OFFPOLICY_TRUNC;
                s.lambda_q8 = S32_LAM_TS_LOWER;
                s.ply       = 22u;
            } else if (k < 24) {
                s.flags     = S32_OFFPOLICY_TRUNC;
                s.lambda_q8 = S32_LAM_TS_EXACT;
                s.ply       = 23u;
            } else {
                s.flags     = S32_NONE;
                s.lambda_q8 = 128u;
                s.ply       = 24u;
            }
        }
        singles.push_back(s);
    }

    ring.append_samples(singles, {});
    CHECK(ring.is_wrapped());
    CHECK(ring.size() == 64ULL);

    const auto pool = collect_calib_pool_v2(ring, 100, 0xCAFE1234ULL, 32ULL);
    CHECK(!pool.empty());
    bool saw_normal = false;
    for (const auto& ts : pool) {
        CHECK(ts.gen_id == 2u);
        CHECK(ts.ply != 21);
        CHECK(ts.ply != 22);
        CHECK(ts.ply != 23);
        if (ts.ply == 24) saw_normal = true;
    }
    CHECK(saw_normal);

    ring.close();
    std::remove(ring_p.c_str());
    std::printf("[PASS] collect_calib_pool_v2 wrapped at_logical & TreeStrap exclusion\n");
}

static void test_search_tm_mpc_7_bugfixes(const std::vector<XotOpening>& openings) {
    // 1. hard_frac == 0.45 for emp_c >= 25 even with tm_hard_mult == 1.50f and small rem
    {
        search::SearchConfig tm_cfg{};
        tm_cfg.tm_hard_mult = 1.50f;
        for (int rem : {80, 150, 300, 600}) {
            const int reserve = std::min(15, std::max(0, rem / 32));
            const int usable  = std::max(5, rem - reserve);
            int soft = 0, hard = 0;
            search::compute_move_time_budget(rem, 30, soft, hard, &tm_cfg);
            const int cap45 = std::max(soft, static_cast<int>(static_cast<double>(usable) * 0.45));
            CHECK(hard >= soft);
            CHECK(hard <= cap45);
        }
    }

    // 2. MpcTable::load_csv comma-separated # fast_gate_sigma, non-negative # eofm_fg b1/b2, & set_param_eg refresh
    {
        const std::string csv_p = "/tmp/p2c_test_mpc_7fixes.csv";
        {
            std::ofstream ofs(csv_p);
            ofs << "ply_bucket,depth,d_shallow,a,b,sigma\n";
            ofs << "0,4,2,1.0,0.0,200.0\n";
            ofs << "# eg_mpc: 20 4 1.0 0.0 999.0\n";
            ofs << "# fast_gate_sigma: 100,110,120,130,140,150\n";
            ofs << "# eofm_fg: 0,0,500,-120,600,-45\n";
        }
        search::MpcTable mpc;
        CHECK(mpc.load_csv(csv_p));
        std::remove(csv_p.c_str());

        const float exp_fg[6] = {100.0f, 110.0f, 120.0f, 130.0f, 140.0f, 150.0f};
        for (int pb = 0; pb < 6; ++pb) {
            CHECK(std::abs(mpc.fast_gate_sigma(pb) - exp_fg[pb]) < 1e-4f);
        }
        CHECK(mpc.eofm_fg_rows().size() == 1u);
        CHECK(mpc.eofm_fg_rows()[0].b1 == 0 && mpc.eofm_fg_rows()[0].b2 == 0);

        search::MpcEntry e_before{};
        CHECK(mpc.get_eg_entry(20, e_before));
        CHECK(std::abs(e_before.sigma - 999.0f) < 1e-3f);

        search::MpcTable::ParamEg pe{};
        pe.c0 = 10.0f;
        pe.c_odd = 0.95f;
        pe.gamma1 = 0.50f;
        pe.gamma2 = 0.15f;
        pe.k_eg = 0.80f;
        mpc.set_param_eg(pe);

        const float exp_sig20 = search::MpcTable::eval_param_eg_units(pe, 20, search::eg_mpc_shallow_depth(20));
        search::MpcEntry e_after{};
        CHECK(mpc.get_eg_entry(20, e_after));
        CHECK(std::abs(e_after.sigma - exp_sig20) < 1e-3f);
        CHECK(std::abs(mpc.eg_sigma_units(20, search::eg_mpc_shallow_depth(20)) - exp_sig20) < 1e-3f);
    }

    // 3. SearchEngine with use_corr_hist=true + clear_aux_tt + find_second_best_move + prove_move_ge
    {
        search::TranspositionTable tt(4);
        search::SearchEngine<eval::MobilityEval> eng(tt, nullptr, eval::MobilityEval{});
        search::SearchConfig sc{};
        sc.max_depth             = 6;
        sc.endgame_exact_empties = 0;
        sc.num_threads           = 2;
        sc.use_corr_hist         = true;
        sc.corr_hist_scale       = 1.25f;

        const auto& op = openings[0];
        const auto r1 = eng.search(op.board.P, op.board.O, op.ply, sc);
        CHECK(std::abs(r1.score) < SCORE_ABORT && r1.best_move >= 0 && r1.best_move < 64);

        uint64_t pnodes = 0;
        (void)eng.prove_move_ge(op.board.P, op.board.O, r1.best_move, 4, op.ply, r1.score - 64, sc, pnodes);
        int sq2 = MOVE_NONE, sc2 = -SCORE_INF;
        uint64_t s2nodes = 0;
        const bool ok2 = eng.find_second_best_move(op.board.P, op.board.O, op.ply, r1.best_move, r1.score,
                                                   4, 1.55f, sc, sq2, sc2, s2nodes);
        CHECK(ok2 && sq2 != r1.best_move && sq2 >= 0 && sq2 < 64);

        eng.clear_aux_tt();
        const auto r2 = eng.search(op.board.P, op.board.O, op.ply, sc);
        CHECK(std::abs(r2.score) < SCORE_ABORT && r2.best_move >= 0 && r2.best_move < 64);
    }

    std::printf("[PASS] 7 search/TM/MpcTable bugfixes (hard_frac, crisis cap, stab SCORE_MAX, clear_aux_tt, corr_hist, set_param_eg, CSV)\n");
}

static void test_spsa_edax_6_bugfixes(const std::vector<XotOpening>& openings) {
    // 1. EdaxProcess::parse_gtp_response_block: CRLF, diagnostic banners, ID mismatch, '?' error
    {
        std::string payload;
        bool found_gtp = false;
        CHECK(EdaxProcess::parse_gtp_response_block("= 7 f5\r\n", 7, payload, &found_gtp));
        CHECK(found_gtp);
        CHECK(payload.find("f5") != std::string::npos);

        payload.clear();
        found_gtp = false;
        const std::string mixed =
            "=== DEBUG ===\r\n"
            "*** SEARCH STILL RUNNING ? (0) ***\r\n"
            "??? weird\r\n"
            "= 3 d3\r\n";
        CHECK(EdaxProcess::parse_gtp_response_block(mixed, 3, payload, &found_gtp));
        CHECK(found_gtp);
        CHECK(payload.find("d3") != std::string::npos);

        payload.clear();
        found_gtp = true;
        const std::string diag_only =
            "=== BANNER ===\r\n"
            "*** SEARCH STILL RUNNING ? (0) ***\r\n";
        CHECK(!EdaxProcess::parse_gtp_response_block(diag_only, 3, payload, &found_gtp));
        CHECK(!found_gtp);

        found_gtp = false;
        CHECK(!EdaxProcess::parse_gtp_response_block("= 4 d3\r\n", 3, payload, &found_gtp));
        CHECK(found_gtp);

        found_gtp = false;
        CHECK(!EdaxProcess::parse_gtp_response_block("? 3 illegal move\r\n", 3, payload, &found_gtp));
        CHECK(found_gtp);
    }

    // 2. run_spsa_tune save_ok detection (unwritable path vs valid path)
    {
        p2c::eval::MobilityEval mob_ev;
        std::vector<XotOpening> train_ops(openings.begin(), openings.begin() + std::min<size_t>(4, openings.size()));
        p2c::search::SearchConfig def_cfg{};
        auto specs = make_spsa_group1_specs(def_cfg);
        if (specs.size() > 1) specs.resize(1);

        SpsaConfig scfg{};
        scfg.iters               = 1;
        scfg.pairs_per_iter      = 1;
        scfg.num_threads         = 1;
        scfg.tt_mb               = 1;
        scfg.game_time_ms        = 0;
        scfg.depth               = 2;
        scfg.endgame_empties     = 4;
        scfg.endgame_mpc_empties = 0;
        scfg.mpc_enabled         = false;
        scfg.multi_stage_mpc     = false;
        scfg.static_mpc          = false;
        scfg.endgame_ladder      = false;
        scfg.monitor_every       = 0;
        scfg.verbose             = false;

        scfg.out_final_params = "/tmp/p2c_nonexistent_dir_spsa_test/final.txt";
        const auto res_bad = run_spsa_tune(mob_ev, nullptr, train_ops, openings, specs, scfg);
        CHECK(!res_bad.save_ok);

        const std::string good_path = "/tmp/p2c_spsa_save_ok_test.txt";
        std::remove(good_path.c_str());
        scfg.out_final_params = good_path;
        const auto res_good = run_spsa_tune(mob_ev, nullptr, train_ops, openings, specs, scfg);
        CHECK(res_good.save_ok);
        std::remove(good_path.c_str());
    }

    std::printf("[PASS] 6 SPSA / Edax GTP / time-precision bugfixes\n");
}

static void test_score_max_immediate_cutoff() {
    struct ParitySatEval : public p2c::eval::NullEval {
        EvalOutput evaluate(uint64_t, uint64_t, int ply) const noexcept {
            return EvalOutput{static_cast<int16_t>(((ply & 1) == 0) ? SCORE_MAX : -SCORE_MAX), 0};
        }
        EvalOutput evaluate_with_moves(uint64_t P, uint64_t O, int ply, uint64_t) const noexcept {
            return evaluate(P, O, ply);
        }
        EvalOutput evaluate_stateless(uint64_t P, uint64_t O, int ply) const noexcept {
            return evaluate(P, O, ply);
        }
        EvalOutput evaluate_lazy(uint64_t P, uint64_t O, int ply,
                                 int, int, int, bool& out_lazy_hit) const noexcept {
            out_lazy_hit = false;
            return evaluate(P, O, ply);
        }
        EvalOutput evaluate_stateless_fast(uint64_t P, uint64_t O, int ply) const noexcept {
            return evaluate(P, O, ply);
        }
    };
    ParitySatEval sat_ev;
    p2c::search::TranspositionTable tt(1);
    p2c::search::SearchEngine<ParitySatEval> eng(tt, nullptr, sat_ev);

    Board b = Board::initial();
    int ply = 0;
    for (int k = 0; k < 10; ++k) {
        const uint64_t m = bb::get_moves(b.P, b.O);
        if (m == 0ULL) break;
        const int sq = bb::ctz(m);
        b = apply_move(b, sq, bb::calc_flip(b.P, b.O, sq));
        ++ply;
    }
    const uint64_t moves = bb::get_moves(b.P, b.O);
    CHECK(bb::popcount(moves) >= 4);

    p2c::search::SearchConfig scfg{};
    scfg.max_depth = 6;
    scfg.endgame_exact_empties = 0;
    scfg.num_threads = 1;
    scfg.mpc_enabled = false;
    const auto r_nompc = eng.search(b.P, b.O, ply, scfg);
    CHECK(r_nompc.score == SCORE_MAX);
    CHECK(r_nompc.best_move >= 0 && r_nompc.best_move < 64 && ((moves >> r_nompc.best_move) & 1ULL));
    CHECK(r_nompc.nodes < 5000ULL);

    tt.clear();
    eng.clear_aux_tt();
    scfg.mpc_enabled = true;
    const auto r_mpc = eng.search(b.P, b.O, ply, scfg);
    CHECK(r_mpc.score == SCORE_MAX);
    CHECK(r_mpc.best_move >= 0 && r_mpc.best_move < 64 && ((moves >> r_mpc.best_move) & 1ULL));
    CHECK(r_mpc.nodes < 5000ULL);

    std::printf("[PASS] SCORE_MAX immediate cutoff at root & PV (nompc=%llu nodes, mpc=%llu nodes)\n",
                static_cast<unsigned long long>(r_nompc.nodes),
                static_cast<unsigned long long>(r_mpc.nodes));
}

static void test_phase_e26_ua_mpc(const std::vector<XotOpening>& openings) {
    // 1. Faithful NLL solver unit test (non-negative [0, 1] features + Group 5-Fold + mean_lin > 2.5)
    {
        constexpr size_t kN = 2000;
        constexpr int kD = MpcTable::kUaDim;
        uint64_t rng = 0xE26FAC01ULL;
        auto next_u64 = [&]() -> uint64_t {
            uint64_t z = (rng += 0x9E3779B97F4A7C15ULL);
            z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
            z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
            return z ^ (z >> 31);
        };
        auto next_u01 = [&]() -> double {
            return static_cast<double>(next_u64() >> 11) * (1.0 / 9007199254740992.0);
        };

        const std::array<double, kD> w_true = {
            0.0, 0.10, 2.20, 0.20, 1.90, 0.30, 1.60, 0.40, 1.30, 0.50, 1.10
        };
        std::vector<std::array<float, kD>> grp_feats(kN / 4u);
        for (auto& gf : grp_feats) {
            gf[0] = 1.0f;
            for (int k = 1; k < kD; ++k) {
                gf[static_cast<size_t>(k)] = static_cast<float>(0.1 + 0.8 * next_u01());
            }
        }

        std::vector<std::array<float, kD>> feats(kN);
        std::vector<size_t> group_ids(kN);
        std::vector<double> lin(kN, 0.0);
        double mean_lin = 0.0;
        for (size_t i = 0; i < kN; ++i) {
            const size_t gid = i / 4u;
            group_ids[i] = gid;
            feats[i][0] = 1.0f;
            double s = 0.0;
            for (int k = 1; k < kD; ++k) {
                const float fk = std::clamp(
                    grp_feats[gid][static_cast<size_t>(k)] + static_cast<float>((next_u01() - 0.5) * 0.16),
                    0.0f, 1.0f);
                feats[i][static_cast<size_t>(k)] = fk;
                s += w_true[static_cast<size_t>(k)] * static_cast<double>(fk);
            }
            lin[i] = s;
            mean_lin += s;
        }
        mean_lin /= static_cast<double>(kN);
        CHECK(mean_lin > 2.5);

        std::vector<double> z_sq(kN, 1.0);
        for (size_t i = 0; i < kN; i += 2u) {
            const double u1 = std::max(1.0e-12, next_u01());
            const double u2 = next_u01();
            const double mag = std::sqrt(-2.0 * std::log(u1));
            const double e0 = mag * std::cos(6.283185307179586 * u2);
            const double e1 = mag * std::sin(6.283185307179586 * u2);
            z_sq[i]      = std::exp(lin[i] - mean_lin) * e0 * e0;
            z_sq[i + 1u] = std::exp(lin[i + 1u] - mean_lin) * e1 * e1;
        }

        MpcTable::UaMpcParams up{};
        double oof_gain = 0.0;
        double q4_q1 = 1.0;
        p2c::train::detail::fit_faithful_ua_nll(feats, z_sq, group_ids, 2.0, 0.80f, 1.50f,
                                                up, oof_gain, q4_q1);
        CHECK(up.valid);
        CHECK(oof_gain > 0.05);
        CHECK(q4_q1 > 1.2);

        double mx = 0.0, my = 0.0;
        for (int k = 1; k < kD; ++k) {
            mx += w_true[static_cast<size_t>(k)];
            my += static_cast<double>(up.w[static_cast<size_t>(k)]);
        }
        mx /= static_cast<double>(kD - 1);
        my /= static_cast<double>(kD - 1);
        double num = 0.0, dx2 = 0.0, dy2 = 0.0;
        for (int k = 1; k < kD; ++k) {
            const double dx = w_true[static_cast<size_t>(k)] - mx;
            const double dy = static_cast<double>(up.w[static_cast<size_t>(k)]) - my;
            num += dx * dy;
            dx2 += dx * dx;
            dy2 += dy * dy;
        }
        const double corr_r = num / std::sqrt(dx2 * dy2);
        CHECK(corr_r > 0.95);

        double sum_scale = 0.0;
        for (size_t i = 0; i < kN; ++i) {
            sum_scale += static_cast<double>(MpcTable::eval_ua_scale(up, feats[i].data(), 1.0f));
        }
        const double mean_scale = sum_scale / static_cast<double>(kN);
        CHECK(std::abs(mean_scale - 1.0) < 0.01);
    }

    // 2. D4 symmetry invariance & feature range check (100 random boards x 8 transforms)
    {
        auto flip_h = [](uint64_t x) -> uint64_t {
            x = ((x >> 1) & 0x5555555555555555ULL) | ((x & 0x5555555555555555ULL) << 1);
            x = ((x >> 2) & 0x3333333333333333ULL) | ((x & 0x3333333333333333ULL) << 2);
            x = ((x >> 4) & 0x0F0F0F0F0F0F0F0FULL) | ((x & 0x0F0F0F0F0F0F0F0FULL) << 4);
            return x;
        };
        auto flip_v = [](uint64_t x) -> uint64_t {
            return __builtin_bswap64(x);
        };
        auto transpose = [](uint64_t x) -> uint64_t {
            uint64_t t = (x ^ (x >> 7)) & 0x00AA00AA00AA00AAULL;
            x = x ^ t ^ (t << 7);
            t = (x ^ (x >> 14)) & 0x0000CCCC0000CCCCULL;
            x = x ^ t ^ (t << 14);
            t = (x ^ (x >> 28)) & 0x00000000F0F0F0F0ULL;
            x = x ^ t ^ (t << 28);
            return x;
        };
        auto d4_xform = [&](uint64_t x, int sym) -> uint64_t {
            if (sym & 1) x = flip_h(x);
            if (sym & 2) x = flip_v(x);
            if (sym & 4) x = transpose(x);
            return x;
        };

        uint64_t rng = 0xD4E26001ULL;
        auto next_u64 = [&]() -> uint64_t {
            uint64_t z = (rng += 0x9E3779B97F4A7C15ULL);
            z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
            z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
            return z ^ (z >> 31);
        };

        for (int bi = 0; bi < 100; ++bi) {
            const auto& op = openings[static_cast<size_t>(bi) % openings.size()];
            uint64_t P = op.board.P;
            uint64_t O = op.board.O;
            const int extra_plies = static_cast<int>(next_u64() % 28ULL);
            for (int p = 0; p < extra_plies; ++p) {
                uint64_t mv = bb::get_moves(P, O);
                if (mv == 0ULL) {
                    if (bb::get_moves(O, P) == 0ULL) break;
                    std::swap(P, O);
                    continue;
                }
                const int cnt = bb::popcount(mv);
                const int pick = static_cast<int>(next_u64() % static_cast<uint64_t>(cnt));
                for (int k = 0; k < pick; ++k) mv &= (mv - 1ULL);
                const int sq = bb::ctz(mv);
                const uint64_t fl = bb::calc_flip_unchecked(P, O, sq);
                const uint64_t nP = O ^ fl;
                const uint64_t nO = P ^ fl ^ (1ULL << sq);
                P = nP;
                O = nO;
            }

            const int empties = 64 - bb::popcount(P | O);
            const int sc128 = static_cast<int>(static_cast<int64_t>(next_u64() % 4001ULL) - 2000);
            float f0[MpcTable::kUaDim]{};
            MpcTable::extract_ua_features(
                P, O, bb::popcount(bb::get_moves(P, O)), bb::popcount(bb::get_moves(O, P)),
                empties, sc128, f0);
            CHECK(f0[0] == 1.0f);
            for (int k = 1; k < MpcTable::kUaDim; ++k) {
                CHECK(std::isfinite(f0[k]) && f0[k] >= 0.0f);
                if (k != 2 && k != 3 && k != 4) {
                    CHECK(f0[k] <= 1.0f);
                }
            }
            for (int sym = 1; sym < 8; ++sym) {
                const uint64_t tP = d4_xform(P, sym);
                const uint64_t tO = d4_xform(O, sym);
                float fs[MpcTable::kUaDim]{};
                MpcTable::extract_ua_features(
                    tP, tO, bb::popcount(bb::get_moves(tP, tO)), bb::popcount(bb::get_moves(tO, tP)),
                    empties, sc128, fs);
                for (int k = 0; k < MpcTable::kUaDim; ++k) {
                    CHECK(std::abs(fs[k] - f0[k]) < 1.0e-6f);
                }
            }
        }
    }

    // 3. CSV roundtrip, corruption resistance, and legacy compatibility
    {
        const std::string valid_csv = "/tmp/p2c_test_e26_ua_valid.csv";
        const std::string bad_csv   = "/tmp/p2c_test_e26_ua_bad.csv";
        const std::array<float, MpcTable::kUaDim> wm = {
            -0.12f, 0.25f, -0.18f, 0.14f, 0.09f, 0.31f, -0.22f, 0.19f, 0.07f, -0.15f, 0.28f
        };
        const std::array<float, MpcTable::kUaDim> we = {
            0.05f, -0.11f, 0.21f, -0.09f, 0.17f, 0.24f, -0.16f, 0.13f, -0.04f, 0.12f, -0.20f
        };
        {
            std::ofstream ofs(valid_csv);
            ofs << "# param_mid: 1.60000,0.00000,0.00000,0.35000,0.15000,1.00000\n";
            ofs << "# ua_mid: 0.800000,1.500000";
            for (float v : wm) ofs << ',' << v;
            ofs << '\n';
            ofs << "# ua_eg: 0.820000,1.450000";
            for (float v : we) ofs << ',' << v;
            ofs << '\n';
            ofs << "ply_bucket,depth,d_shallow,a,b,sigma\n";
            ofs << "0,4,2,1.00000,0.000,256.000\n";
        }
        MpcTable tbl;
        CHECK(tbl.load_csv(valid_csv));
        CHECK(tbl.has_ua_mid() && tbl.has_ua_eg());
        CHECK(std::abs(tbl.ua_mid().scale_min - 0.80f) < 1.0e-5f);
        CHECK(std::abs(tbl.ua_mid().scale_max - 1.50f) < 1.0e-5f);
        CHECK(std::abs(tbl.ua_eg().scale_min - 0.82f) < 1.0e-5f);
        CHECK(std::abs(tbl.ua_eg().scale_max - 1.45f) < 1.0e-5f);
        for (int k = 0; k < MpcTable::kUaDim; ++k) {
            CHECK(std::abs(tbl.ua_mid().w[static_cast<size_t>(k)] - wm[static_cast<size_t>(k)]) < 1.0e-5f);
            CHECK(std::abs(tbl.ua_eg().w[static_cast<size_t>(k)] - we[static_cast<size_t>(k)]) < 1.0e-5f);
        }

        // Corrupt directives must be ignored and reset stale state
        {
            std::ofstream ofs(bad_csv);
            ofs << "# param_mid: 1.60000,0.00000,0.00000,0.35000,0.15000,1.00000\n";
            ofs << "# ua_mid: 0.40,1.50,0,0,0,0,0,0,0,0,0,0,0\n";
            ofs << "# ua_mid: 1.10,1.50,0,0,0,0,0,0,0,0,0,0,0\n";
            ofs << "# ua_mid: 0.80,0.90,0,0,0,0,0,0,0,0,0,0,0\n";
            ofs << "# ua_mid: 0.80,3.00,0,0,0,0,0,0,0,0,0,0,0\n";
            ofs << "# ua_mid: 0.80,1.50,nan,0,0,0,0,0,0,0,0,0,0\n";
            ofs << "# ua_eg: 0.82,1.45,0,0,0,0,0\n";
            ofs << "# ua_eg: 0.82,1.45,0,0,0,0,0,0,0,0,0,0,0,99\n";
            ofs << "ply_bucket,depth,d_shallow,a,b,sigma\n";
            ofs << "0,4,2,1.00000,0.000,256.000\n";
        }
        CHECK(tbl.load_csv(bad_csv));
        CHECK(!tbl.has_ua_mid() && !tbl.has_ua_eg());

        // Legacy CSV compatibility
        CHECK(tbl.load_csv("data/mpc_default.csv"));
        CHECK(!tbl.has_ua_mid() && !tbl.has_ua_eg());

        std::remove(valid_csv.c_str());
        std::remove(bad_csv.c_str());
    }

    // 4. SearchConfig KV roundtrip
    {
        SearchConfig cfg{};
        double v = -1.0;
        CHECK(apply_search_param_kv(cfg, "ua_mpc_strength", -0.5));
        CHECK(get_search_param_kv(cfg, "ua_mpc_strength", v) && std::abs(v - 0.0) < 1.0e-6);
        CHECK(apply_search_param_kv(cfg, "ua_mpc_strength", 1.35));
        CHECK(get_search_param_kv(cfg, "ua_mpc_strength", v) && std::abs(v - 1.35) < 1.0e-6);
        CHECK(apply_search_param_kv(cfg, "ua_mpc_strength", 3.5));
        CHECK(get_search_param_kv(cfg, "ua_mpc_strength", v) && std::abs(v - 2.0) < 1.0e-6);
    }

    // 5. Search 0-diff (use_ua_mpc=false) & execution (MobilityEval + P2CoreV3Eval(use_sigma=false))
    {
        MpcTable mpc_base;
        CHECK(mpc_base.load_csv("data/mpc_default.csv"));
        MpcTable mpc_ua = mpc_base;
        MpcTable::UaMpcParams um{};
        um.scale_min = 0.80f;
        um.scale_max = 1.50f;
        um.w = {-0.20f, 0.35f, -0.25f, 0.20f, 0.15f, 0.30f, 0.25f, -0.15f, 0.10f, -0.10f, 0.15f};
        um.valid = true;
        MpcTable::UaMpcParams ue = um;
        ue.scale_min = 0.82f;
        ue.scale_max = 1.45f;
        mpc_ua.set_ua_mid(um);
        mpc_ua.set_ua_eg(ue);

        auto p2_w = std::make_shared<P2CoreV3Eval::Weights>(P2CoreV3Eval::kMaxStages);
        uint64_t rng = 0xE26C0DEULL;
        auto next_u64 = [&]() -> uint64_t {
            uint64_t z = (rng += 0x9E3779B97F4A7C15ULL);
            z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
            z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
            return z ^ (z >> 31);
        };
        for (int st = 0; st < P2CoreV3Eval::kMaxStages; ++st) {
            auto& tab = p2_w->stages[static_cast<size_t>(st)];
            tab.linear_bias = static_cast<int32_t>((st - 30) * 5);
            for (int dp = 0; dp < P2CoreV3Eval::kSurplusStates; ++dp) {
                tab.surplus[dp] = static_cast<int16_t>((dp - 32) * 14);
            }
            for (int pm = 0; pm < P2CoreV3Eval::kParityStates; ++pm) {
                tab.parity_lut[pm] = static_cast<int16_t>(static_cast<int64_t>(next_u64() % 101ULL) - 50);
            }
            for (int m = 0; m < P2CoreV3Eval::kPotMobStates; ++m) {
                tab.potmob_diff[m] = static_cast<int16_t>((m - 32) * 10);
            }
            for (int e = 0; e < P2CoreV3Eval::kEdgeStabStates; ++e) {
                tab.edge_stab_diff[e] = static_cast<int16_t>((e - 16) * 18);
            }
            for (int k = 0; k < 512; ++k) {
                tab.w_i8[next_u64() % P2CoreV3Eval::kV3NumI8States] =
                    static_cast<int8_t>(static_cast<int64_t>(next_u64() % 121ULL) - 60);
            }
            for (int k = 0; k < 256; ++k) {
                tab.w_i16[next_u64() % P2CoreV3Eval::kV3NumI16States] =
                    static_cast<int16_t>(static_cast<int64_t>(next_u64() % 401ULL) - 200);
            }
        }
        p2_w->symmetrize();

        int ply36 = 0, ply16 = 0, ply12 = 0;
        const Board b36 = find_rollout_board(openings, 2, 36, ply36);
        const Board b16 = find_rollout_board(openings, 5, 16, ply16);
        const Board b12 = find_rollout_board(openings, 8, 12, ply12);

        auto verify_eval = [&](auto eval_obj) {
            using EvalT = decltype(eval_obj);
            TranspositionTable tt_base(8);
            TranspositionTable tt_ua(8);
            SearchEngine<EvalT> eng_base(tt_base, &mpc_base, eval_obj);
            SearchEngine<EvalT> eng_ua(tt_ua, &mpc_ua, eval_obj);

            SearchConfig sc_mid{};
            sc_mid.max_depth             = 7;
            sc_mid.endgame_exact_empties = 12;
            sc_mid.endgame_mpc_empties   = 0;
            sc_mid.mpc_enabled           = true;
            sc_mid.static_mpc            = true;
            sc_mid.use_ua_mpc            = false;
            sc_mid.num_threads           = 1;

            const auto r_base = eng_base.search(b36.P, b36.O, ply36, sc_mid);
            const auto r_off  = eng_ua.search(b36.P, b36.O, ply36, sc_mid);
            CHECK(r_base.nodes == r_off.nodes);
            CHECK(r_base.score == r_off.score);
            CHECK(r_base.best_move == r_off.best_move);

            // UA-MPC ON: 1T & 4T Lazy SMP midgame
            sc_mid.use_ua_mpc      = true;
            sc_mid.ua_mpc_strength = 1.0f;
            tt_ua.clear();
            eng_ua.clear_aux_tt();
            const auto r_on1 = eng_ua.search(b36.P, b36.O, ply36, sc_mid);
            CHECK(std::abs(r_on1.score) < SCORE_ABORT);
            CHECK(r_on1.best_move >= 0 && r_on1.best_move < 64 &&
                  ((bb::get_moves(b36.P, b36.O) >> r_on1.best_move) & 1ULL));

            sc_mid.num_threads = 4;
            tt_ua.clear();
            eng_ua.clear_aux_tt();
            const auto r_on4 = eng_ua.search(b36.P, b36.O, ply36, sc_mid);
            CHECK(std::abs(r_on4.score) < SCORE_ABORT);
            CHECK(r_on4.best_move >= 0 && r_on4.best_move < 64 &&
                  ((bb::get_moves(b36.P, b36.O) >> r_on4.best_move) & 1ULL));

            // UA-MPC ON: 1T & 4T selective endgame (e=16)
            SearchConfig sc_sel{};
            sc_sel.max_depth              = 16;
            sc_sel.endgame_exact_empties  = 12;
            sc_sel.endgame_mpc_empties    = 18;
            sc_sel.endgame_mpc_leaf_exact = 12;
            sc_sel.mpc_enabled            = true;
            sc_sel.use_ua_mpc             = true;
            sc_sel.ua_mpc_strength        = 1.0f;
            sc_sel.num_threads            = 1;
            tt_ua.clear();
            eng_ua.clear_aux_tt();
            const auto r_sel1 = eng_ua.search(b16.P, b16.O, ply16, sc_sel);
            CHECK(std::abs(r_sel1.score) < SCORE_ABORT);
            CHECK(r_sel1.best_move >= 0 && r_sel1.best_move < 64 &&
                  ((bb::get_moves(b16.P, b16.O) >> r_sel1.best_move) & 1ULL));

            sc_sel.num_threads = 4;
            tt_ua.clear();
            eng_ua.clear_aux_tt();
            const auto r_sel4 = eng_ua.search(b16.P, b16.O, ply16, sc_sel);
            CHECK(std::abs(r_sel4.score) < SCORE_ABORT);
            CHECK(r_sel4.best_move >= 0 && r_sel4.best_move < 64 &&
                  ((bb::get_moves(b16.P, b16.O) >> r_sel4.best_move) & 1ULL));

            // Exact endgame (e=12): exact score must match with UA-MPC OFF vs ON
            SearchConfig sc_ex{};
            sc_ex.max_depth             = 12;
            sc_ex.endgame_exact_empties = 12;
            sc_ex.mpc_enabled           = true;
            sc_ex.num_threads           = 1;
            sc_ex.use_ua_mpc            = false;
            tt_ua.clear();
            eng_ua.clear_aux_tt();
            const auto r_ex_off = eng_ua.search(b12.P, b12.O, ply12, sc_ex);
            sc_ex.use_ua_mpc      = true;
            sc_ex.ua_mpc_strength = 1.0f;
            tt_ua.clear();
            eng_ua.clear_aux_tt();
            const auto r_ex_on  = eng_ua.search(b12.P, b12.O, ply12, sc_ex);
            CHECK(r_ex_off.exact_endgame && r_ex_on.exact_endgame);
            CHECK(r_ex_off.score == r_ex_on.score);
        };

        verify_eval(MobilityEval{});
        verify_eval(P2CoreV3Eval(p2_w, false, false));
    }

    // 6. SPSA smoke test with UA-MPC ON (loop + Holdout Monitor)
    {
        MpcTable mpc_ua;
        CHECK(mpc_ua.load_csv("data/mpc_default.csv"));
        MpcTable::UaMpcParams um{};
        um.scale_min = 0.80f;
        um.scale_max = 1.50f;
        um.w = {-0.20f, 0.35f, -0.25f, 0.20f, 0.15f, 0.30f, 0.25f, -0.15f, 0.10f, -0.10f, 0.15f};
        um.valid = true;
        MpcTable::UaMpcParams ue = um;
        ue.scale_min = 0.82f;
        ue.scale_max = 1.45f;
        mpc_ua.set_ua_mid(um);
        mpc_ua.set_ua_eg(ue);
        CHECK(mpc_ua.has_ua_mid() && mpc_ua.has_ua_eg());

        std::vector<XotOpening> train_ops(openings.begin(), openings.begin() + std::min<size_t>(4, openings.size()));
        SearchConfig def_cfg{};
        def_cfg.use_ua_mpc      = true;
        def_cfg.ua_mpc_strength = 1.0f;
        const auto specs = make_spsa_group2_specs(def_cfg);

        SpsaConfig scfg{};
        scfg.use_ua_mpc          = true;
        scfg.ua_mpc_strength     = 1.0f;
        scfg.mpc_enabled         = true;
        scfg.static_mpc          = true;
        scfg.iters               = 2;
        scfg.pairs_per_iter      = 2;
        scfg.monitor_every       = 2;
        scfg.monitor_pairs       = 2;
        scfg.game_time_ms        = 0;
        scfg.time_limit_ms       = 0;
        scfg.depth               = 4;
        scfg.endgame_empties     = 8;
        scfg.endgame_mpc_empties = 0;
        scfg.endgame_ladder      = false;
        scfg.num_threads         = 2;
        scfg.tt_mb               = 2;
        scfg.abort_elo_drop      = -1000.0;
        scfg.verbose             = false;
        scfg.out_final_params    = "/tmp/p2c_e26_spsa_ua_final.txt";
        scfg.out_polyak_params   = "/tmp/p2c_e26_spsa_ua_polyak.txt";
        scfg.trace_csv           = "/tmp/p2c_e26_spsa_ua_trace.csv";

        std::remove(scfg.out_final_params.c_str());
        std::remove(scfg.out_polyak_params.c_str());
        std::remove(scfg.trace_csv.c_str());

        const auto res = run_spsa_tune(MobilityEval{}, &mpc_ua, train_ops, openings, specs, scfg);
        CHECK(res.completed_iters == 2);
        CHECK(res.total_games == 8);
        CHECK(!res.aborted_early);
        CHECK(res.save_ok);
        CHECK(res.final_params.size() == specs.size());
        CHECK(res.polyak_params.size() == specs.size());
        CHECK(std::isfinite(res.last_monitor_elo));

        {
            std::ifstream f_fin(scfg.out_final_params);
            std::ifstream f_pol(scfg.out_polyak_params);
            std::ifstream f_csv(scfg.trace_csv);
            CHECK(static_cast<bool>(f_fin));
            CHECK(static_cast<bool>(f_pol));
            CHECK(static_cast<bool>(f_csv));
            int lines = 0;
            std::string line;
            while (std::getline(f_csv, line)) {
                if (!line.empty()) ++lines;
            }
            CHECK(lines == 3);
        }

        std::remove(scfg.out_final_params.c_str());
        std::remove(scfg.out_polyak_params.c_str());
        std::remove(scfg.trace_csv.c_str());
    }

    std::printf("[PASS] Phase E26 UA-MPC (Faithful NLL, D4 invariance, CSV/KV, 0-diff, 1T/4T search & SPSA smoke)\n");
}

static void test_phase_e33a_clock_and_26e_ladder(const std::vector<XotOpening>& openings) {
    // 1. E33-A clock budget invariants for Black (52..18e) & White (51..17e) at rem=3000
    for (int e = 17; e <= 52; ++e) {
        int s = 0, h = 0;
        compute_move_time_budget(3000, e, s, h);
        CHECK(s >= 5 && s <= h && h <= 3000);
    }
    int s21 = 0, h21 = 0, s22 = 0, h22 = 0;
    compute_move_time_budget(312, 21, s21, h21);
    compute_move_time_budget(357, 22, s22, h22);
    CHECK(s21 >= 160 && s21 <= h21 && (312 - h21) >= 119);
    CHECK(s22 >= 170 && s22 <= h22 && (357 - h22) >= 157);

    // E33-B tail safety floor checks at 20..22e
    int s20_low = 0, h20_low = 0, s21_low = 0, h21_low = 0, s22_low = 0, h22_low = 0;
    compute_move_time_budget(150, 20, s20_low, h20_low);
    compute_move_time_budget(220, 21, s21_low, h21_low);
    compute_move_time_budget(260, 22, s22_low, h22_low);
    CHECK((150 - h20_low) >= 45);
    CHECK((220 - h21_low) >= 65);
    CHECK((260 - h22_low) >= 80);

    // 2. 26e eg_ladder promotion smoke test (legal move, zero overrun)
    MpcTable mpc;
    CHECK(mpc.load_csv("data/mpc_default.csv"));
    TranspositionTable tt(8);
    SearchEngine<eval::MobilityEval> eng(tt, &mpc, eval::MobilityEval{});

    Board b = openings[0].board;
    int ply = openings[0].ply;
    while (b.empties() > 26) {
        uint64_t m = bb::get_moves(b.P, b.O);
        if (m == 0ULL) {
            b = apply_pass(b);
            continue;
        }
        int sq = bb::ctz(m);
        b = apply_move(b, sq, bb::calc_flip(b.P, b.O, sq));
        ++ply;
    }
    CHECK(b.empties() == 26);
    uint64_t moves26 = bb::get_moves(b.P, b.O);
    if (moves26 == 0ULL) {
        b = apply_pass(b);
        moves26 = bb::get_moves(b.P, b.O);
    }
    CHECK(moves26 != 0ULL);

    SearchConfig sc{};
    sc.max_depth = 60;
    sc.endgame_exact_empties = 18;
    sc.endgame_wld_empties = 0;
    sc.endgame_mpc_empties = 26;
    sc.endgame_ladder = true;
    sc.mpc_enabled = true;
    sc.multi_stage_mpc = true;
    sc.remaining_game_ms = 600;
    compute_move_time_budget(sc.remaining_game_ms, b.empties(), sc.soft_time_limit_ms, sc.time_limit_ms);
    const auto t0 = std::chrono::steady_clock::now();
    const SearchResult r = eng.search(b.P, b.O, ply, sc);
    const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    CHECK(r.best_move >= 0 && r.best_move < 64);
    CHECK(((moves26 >> r.best_move) & 1ULL) != 0ULL);
    CHECK(ms < static_cast<double>(sc.time_limit_ms) + 250.0);

    std::printf("[PASS] Phase E33-A clock & 26e ladder (s21(312)=%dms s22(357)=%dms, 26e move=%d in %.1fms)\n",
                s21, s22, r.best_move, ms);
}

static void test_phase_e34a_lazy_nl_and_28e_ladder(const std::vector<XotOpening>& openings) {
    // 1. 28e eg_ladder promotion smoke test (endgame_mpc_empties=28, legal move, zero overrun)
    MpcTable mpc;
    CHECK(mpc.load_csv("data/mpc_default.csv"));
    TranspositionTable tt(8);
    SearchEngine<eval::MobilityEval> eng(tt, &mpc, eval::MobilityEval{});

    Board b28 = openings[0].board;
    int ply28 = openings[0].ply;
    while (b28.empties() > 28) {
        uint64_t m = bb::get_moves(b28.P, b28.O);
        if (m == 0ULL) {
            b28 = apply_pass(b28);
            continue;
        }
        int sq = bb::ctz(m);
        b28 = apply_move(b28, sq, bb::calc_flip(b28.P, b28.O, sq));
        ++ply28;
    }
    CHECK(b28.empties() == 28);
    uint64_t moves28 = bb::get_moves(b28.P, b28.O);
    if (moves28 == 0ULL) {
        b28 = apply_pass(b28);
        moves28 = bb::get_moves(b28.P, b28.O);
    }
    CHECK(moves28 != 0ULL);

    SearchConfig sc28{};
    sc28.max_depth = 60;
    sc28.endgame_exact_empties = 18;
    sc28.endgame_wld_empties = 0;
    sc28.endgame_mpc_empties = 28;
    sc28.endgame_ladder = true;
    sc28.mpc_enabled = true;
    sc28.multi_stage_mpc = true;
    sc28.remaining_game_ms = 600;
    compute_move_time_budget(sc28.remaining_game_ms, b28.empties(), sc28.soft_time_limit_ms, sc28.time_limit_ms);
    const auto t0 = std::chrono::steady_clock::now();
    const SearchResult r28 = eng.search(b28.P, b28.O, ply28, sc28);
    const double ms28 = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    CHECK(r28.best_move >= 0 && r28.best_move < 64);
    CHECK(((moves28 >> r28.best_move) & 1ULL) != 0ULL);
    CHECK(ms28 < static_cast<double>(sc28.time_limit_ms) + 250.0);

    // 2. P2CoreV3Eval (DualScreluTable) SearchEngine d=6 FastGate smoke (1T & 4T)
    auto wv3 = std::make_shared<eval::P2CoreV3Eval::Weights>(eval::P2CoreV3Eval::kMaxStages);
    uint64_t rng = 0xE34A5EEDULL;
    auto next_u64 = [&]() -> uint64_t {
        uint64_t z = (rng += 0x9E3779B97F4A7C15ULL);
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
        return z ^ (z >> 31);
    };
    for (int st = 0; st < 60; ++st) {
        auto& tab = wv3->stages[static_cast<size_t>(st)];
        for (int i = 0; i < eval::P2CoreV3Eval::kSurplusStates; ++i)
            tab.surplus[i] = static_cast<int16_t>((i - 32) * 24);
        for (int k = 0; k < 256; ++k) {
            const uint32_t idx = static_cast<uint32_t>(next_u64() % eval::P2CoreV3Eval::kV3NumI8States);
            tab.w_i8[idx] = static_cast<int8_t>(static_cast<int64_t>(next_u64() % 65ULL) - 32);
        }
    }
    wv3->ds_table.resize(1);
    auto& ds = wv3->ds_table[0];
    ds.enabled = 1u;
    ds.use_exact_mob = 1u;
    for (int t = 0; t < 5; ++t)
        for (int s = 0; s < 6561; ++s)
            for (int f = 0; f < 16; ++f)
                ds.v_pat[t][s][f] = static_cast<int8_t>(static_cast<int64_t>(next_u64() % 17ULL) - 8);
    for (int st = 0; st < 60; ++st) {
        ds.stage_enabled[st] = 1u;
        for (int f = 0; f < 16; ++f) {
            ds.stages[st].w_pos[f] = static_cast<int16_t>(static_cast<int64_t>(next_u64() % 17ULL) - 8);
            ds.stages[st].w_neg[f] = static_cast<int16_t>(static_cast<int64_t>(next_u64() % 17ULL) - 8);
        }
    }

    const Board& bp = openings[1].board;
    const int plyp  = openings[1].ply;
    const uint64_t mvp = bb::get_moves(bp.P, bp.O);
    CHECK(mvp != 0ULL);

    TranspositionTable tt_v3(8);
    SearchEngine<eval::P2CoreV3Eval> eng_v3(tt_v3, &mpc, eval::P2CoreV3Eval(wv3, true, false));
    SearchConfig cfg_off{};
    cfg_off.max_depth = 6;
    cfg_off.num_threads = 1;
    cfg_off.mpc_enabled = false;
    cfg_off.fast_gate = false;
    tt_v3.clear();
    const SearchResult r_off = eng_v3.search(bp.P, bp.O, plyp, cfg_off);
    CHECK(r_off.best_move >= 0 && r_off.best_move < 64 && (((mvp >> r_off.best_move) & 1ULL) != 0ULL));
    CHECK(std::abs(r_off.score) <= SCORE_MAX);

    SearchConfig cfg_fg1 = cfg_off;
    cfg_fg1.fast_gate = true;
    cfg_fg1.fast_gate_mult = 0.70f;
    tt_v3.clear();
    const SearchResult r_fg1 = eng_v3.search(bp.P, bp.O, plyp, cfg_fg1);
    CHECK(r_fg1.best_move == r_off.best_move);
    CHECK(std::abs(r_fg1.score) <= SCORE_MAX);

    SearchConfig cfg_fg4 = cfg_fg1;
    cfg_fg4.num_threads = 4;
    tt_v3.clear();
    const SearchResult r_fg4 = eng_v3.search(bp.P, bp.O, plyp, cfg_fg4);
    CHECK(r_fg4.best_move == r_off.best_move);
    CHECK(std::abs(r_fg4.score) <= SCORE_MAX);

    std::printf("[PASS] Phase E34-A Lazy-NL FastGate & 28e ladder (28e move=%d in %.1fms, d6 1T/4T move=%d sc=%d/%d/%d)\n",
                r28.best_move, ms28, r_fg1.best_move, r_off.score, r_fg1.score, r_fg4.score);
}


static void test_phase_e34b_clock_30e_and_arena_overrides(const std::vector<XotOpening>& openings) {
    // 1. fast_gate_mult KV roundtrip & clamping verification
    {
        SearchConfig cfg{};
        double v = 0.0;
        CHECK(apply_search_param_kv(cfg, "fast_gate_mult", 0.65));
        CHECK(get_search_param_kv(cfg, "fast_gate_mult", v));
        CHECK(std::abs(v - 0.65) < 1e-5);

        CHECK(apply_search_param_kv(cfg, "fast_gate_mult", -1.0));
        CHECK(get_search_param_kv(cfg, "fast_gate_mult", v));
        CHECK(std::abs(v - 0.25) < 1e-5);

        CHECK(apply_search_param_kv(cfg, "fast_gate_mult", 9.9));
        CHECK(get_search_param_kv(cfg, "fast_gate_mult", v));
        CHECK(std::abs(v - 3.50) < 1e-5);
    }

    // 2. 30e eg_ladder promotion smoke test (endgame_mpc_empties=30, legal move, zero overrun)
    MpcTable mpc;
    CHECK(mpc.load_csv("data/mpc_default.csv"));
    TranspositionTable tt(8);
    SearchEngine<eval::MobilityEval> eng(tt, &mpc, eval::MobilityEval{});

    Board b30 = openings[0].board;
    int ply30 = openings[0].ply;
    while (b30.empties() > 30) {
        uint64_t m = bb::get_moves(b30.P, b30.O);
        if (m == 0ULL) {
            b30 = apply_pass(b30);
            continue;
        }
        int sq = bb::ctz(m);
        b30 = apply_move(b30, sq, bb::calc_flip(b30.P, b30.O, sq));
        ++ply30;
    }
    CHECK(b30.empties() == 30);
    uint64_t moves30 = bb::get_moves(b30.P, b30.O);
    if (moves30 == 0ULL) {
        b30 = apply_pass(b30);
        moves30 = bb::get_moves(b30.P, b30.O);
    }
    CHECK(moves30 != 0ULL);

    SearchConfig sc30{};
    sc30.max_depth = 60;
    sc30.endgame_exact_empties = 18;
    sc30.endgame_wld_empties = 0;
    sc30.endgame_mpc_empties = 30;
    sc30.endgame_ladder = true;
    sc30.mpc_enabled = true;
    sc30.multi_stage_mpc = true;
    sc30.remaining_game_ms = 800;
    compute_move_time_budget(sc30.remaining_game_ms, b30.empties(), sc30.soft_time_limit_ms, sc30.time_limit_ms);
    const auto t0 = std::chrono::steady_clock::now();
    const SearchResult r30 = eng.search(b30.P, b30.O, ply30, sc30);
    const double ms30 = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    CHECK(r30.best_move >= 0 && r30.best_move < 64);
    CHECK(((moves30 >> r30.best_move) & 1ULL) != 0ULL);
    CHECK(ms30 < static_cast<double>(sc30.time_limit_ms) + 250.0);

    // 3. ArenaConfig per-side overrides (explicit & -1 inherit fallback) 2-game smoke
    {
        ArenaConfig ac{};
        ac.depth                    = 4;
        ac.time_limit_ms            = 25;
        ac.endgame_empties          = 12;
        ac.endgame_mpc_empties      = 26;
        ac.cand_endgame_mpc_empties = 30;
        ac.base_endgame_mpc_empties = 28;
        ac.cand_endgame_ladder      = true;
        ac.base_endgame_ladder      = true;
        ac.cand_fast_gate           = true;
        ac.base_fast_gate           = true;
        ac.fast_gate_mult           = 0.70f;
        ac.cand_fast_gate_mult      = 0.65f;
        ac.base_fast_gate_mult      = 0.80f;
        ac.mpc_enabled              = true;
        ac.num_threads              = 1;
        ac.tt_mb                    = 4;
        ac.sprt.max_games           = 2;

        const std::vector<XotOpening> sub_openings(openings.begin(), openings.begin() + 1);
        const ArenaResult res_ovr = run_xot_arena(eval::MobilityEval{}, &mpc, eval::MobilityEval{}, &mpc, sub_openings, ac);
        CHECK(res_ovr.sprt.total_games() == 2);
        CHECK(res_ovr.cand_stats.moves > 0 && res_ovr.base_stats.moves > 0);

        // -1 inherit fallback
        ac.cand_endgame_mpc_empties = -1;
        ac.base_endgame_mpc_empties = -1;
        ac.cand_fast_gate_mult      = -1.0f;
        ac.base_fast_gate_mult      = -1.0f;
        const ArenaResult res_inh = run_xot_arena(eval::MobilityEval{}, &mpc, eval::MobilityEval{}, &mpc, sub_openings, ac);
        CHECK(res_inh.sprt.total_games() == 2);
        CHECK(res_inh.cand_stats.moves > 0 && res_inh.base_stats.moves > 0);
    }

    std::printf("[PASS] Phase E34-B clock rebalance, 30e ladder & arena overrides (30e move=%d in %.1fms, KV clamp & 2+2 arena smoke)\n",
                r30.best_move, ms30);
}

static void test_phase_e35a_midgame_fastpaths(const std::vector<XotOpening>& openings) {
    using p2c::eval::P2CoreV3Eval;
    auto make_v3_base = [](uint64_t seed) {
        uint64_t rng = seed;
        auto next_u64 = [&]() -> uint64_t {
            uint64_t z = (rng += 0x9E3779B97F4A7C15ULL);
            z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
            z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
            return z ^ (z >> 31);
        };
        auto w = std::make_shared<P2CoreV3Eval::Weights>(P2CoreV3Eval::kMaxStages);
        for (int st = 0; st < 60; ++st) {
            auto& tab = w->stages[static_cast<size_t>(st)];
            tab.linear_bias = static_cast<int32_t>(static_cast<int64_t>(next_u64() % 513ULL) - 256);
            for (int i = 0; i < P2CoreV3Eval::kSurplusStates; ++i)
                tab.surplus[i] = static_cast<int16_t>(static_cast<int64_t>(next_u64() % 129ULL) - 64);
            for (int i = 0; i < P2CoreV3Eval::kParityStates; ++i)
                tab.parity_lut[i] = static_cast<int16_t>(static_cast<int64_t>(next_u64() % 65ULL) - 32);
            for (int i = 0; i < P2CoreV3Eval::kPotMobStates; ++i)
                tab.potmob_diff[i] = static_cast<int16_t>(static_cast<int64_t>(next_u64() % 65ULL) - 32);
            for (int i = 0; i < P2CoreV3Eval::kEdgeStabStates; ++i)
                tab.edge_stab_diff[i] = static_cast<int16_t>(static_cast<int64_t>(next_u64() % 65ULL) - 32);
            for (int k = 0; k < 512; ++k) {
                const uint32_t idx = static_cast<uint32_t>(next_u64() % P2CoreV3Eval::kV3NumI8States);
                tab.w_i8[idx] = static_cast<int8_t>(static_cast<int64_t>(next_u64() % 65ULL) - 32);
            }
        }
        return w;
    };

    auto w_ds = make_v3_base(0xE35AD501ULL);
    {
        uint64_t rng = 0xE35AD502ULL;
        auto next_u64 = [&]() -> uint64_t {
            uint64_t z = (rng += 0x9E3779B97F4A7C15ULL);
            z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
            z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
            return z ^ (z >> 31);
        };
        w_ds->ds_table.resize(1);
        auto& ds = w_ds->ds_table[0];
        ds.enabled = 1u;
        ds.use_exact_mob = 1u;
        for (int t = 0; t < 5; ++t)
            for (int s = 0; s < 6561; ++s)
                for (int f = 0; f < 16; ++f)
                    ds.v_pat[t][s][f] = static_cast<int8_t>(static_cast<int64_t>(next_u64() % 33ULL) - 16);
        for (int st = 0; st < 60; ++st) {
            ds.stage_enabled[st] = 1u;
            for (int f = 0; f < 16; ++f) {
                ds.stages[st].bias[f]  = static_cast<int16_t>(static_cast<int64_t>(next_u64() % 33ULL) - 16);
                ds.stages[st].w_pos[f] = static_cast<int16_t>(static_cast<int64_t>(next_u64() % 65ULL) - 32);
                ds.stages[st].w_neg[f] = static_cast<int16_t>(static_cast<int64_t>(next_u64() % 65ULL) - 32);
            }
        }
    }

    auto w_fm = make_v3_base(0xE35AF161ULL);
    {
        uint64_t rng = 0xE35AF162ULL;
        auto next_u64 = [&]() -> uint64_t {
            uint64_t z = (rng += 0x9E3779B97F4A7C15ULL);
            z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
            z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
            return z ^ (z >> 31);
        };
        w_fm->fm_table.resize(1);
        auto& fm = w_fm->fm_table[0];
        fm.enabled = 1u;
        for (int t = 0; t < 5; ++t)
            for (int s = 0; s < 6561; ++s)
                for (int f = 0; f < 16; ++f)
                    fm.v_pat[t][s][f] = static_cast<int8_t>(static_cast<int64_t>(next_u64() % 33ULL) - 16);
        for (int st = 0; st < 60; ++st) {
            fm.stage_enabled[st] = 1u;
            for (int f = 0; f < 16; ++f) {
                fm.fm_bias[st][f] = static_cast<int16_t>(static_cast<int64_t>(next_u64() % 33ULL) - 16);
                fm.alpha[st][f]   = static_cast<int16_t>(static_cast<int64_t>(next_u64() % 65ULL) - 32);
            }
        }
    }

    MpcTable mpc;
    CHECK(mpc.load_csv("data/mpc_default.csv"));

    int p38 = 0;
    const Board b38 = find_rollout_board(openings, 0, 38, p38);
    const uint64_t mv38 = bb::get_moves(b38.P, b38.O);
    CHECK(mv38 != 0ULL);

    auto run_suite = [&](const std::shared_ptr<P2CoreV3Eval::Weights>& w, const char* tag) {
        TranspositionTable tt1(8), tt4(8);
        SearchEngine<P2CoreV3Eval> eng1(tt1, &mpc, P2CoreV3Eval(w, true, false));
        SearchEngine<P2CoreV3Eval> eng4(tt4, &mpc, P2CoreV3Eval(w, true, false));

        // 1. d=8 1T & 4T with fast_gate=true, static_mpc=true, disable_lmr=true
        SearchConfig sc8{};
        sc8.max_depth   = 8;
        sc8.num_threads = 1;
        sc8.mpc_enabled = true;
        sc8.static_mpc  = true;
        sc8.fast_gate   = true;
        sc8.disable_lmr = true;
        const SearchResult r8_1t = eng1.search(b38.P, b38.O, p38, sc8);
        CHECK(r8_1t.completed_depth == 8);
        CHECK(std::abs(r8_1t.score) <= SCORE_MAX);
        CHECK(r8_1t.best_move >= 0 && r8_1t.best_move < 64 && (((mv38 >> r8_1t.best_move) & 1ULL) != 0ULL));

        sc8.num_threads = 4;
        const SearchResult r8_4t = eng4.search(b38.P, b38.O, p38, sc8);
        CHECK(r8_4t.completed_depth == 8);
        CHECK(std::abs(r8_4t.score) <= SCORE_MAX);
        CHECK(r8_4t.best_move >= 0 && r8_4t.best_move < 64 && (((mv38 >> r8_4t.best_move) & 1ULL) != 0ULL));

        // 2. d=6 MPC-off & fast_gate=false deterministic consistency (fresh engines: d2_tt_probe=true vs false)
        SearchConfig sc6{};
        sc6.max_depth   = 6;
        sc6.num_threads = 1;
        sc6.mpc_enabled = false;
        sc6.static_mpc  = false;
        sc6.fast_gate   = false;
        sc6.disable_lmr = true;
        sc6.d2_tt_probe = true;
        TranspositionTable tt6a(8), tt6b(8), tt6c(8);
        SearchEngine<P2CoreV3Eval> eng6a(tt6a, &mpc, P2CoreV3Eval(w, true, false));
        SearchEngine<P2CoreV3Eval> eng6b(tt6b, &mpc, P2CoreV3Eval(w, true, false));
        const SearchResult r6_a = eng6a.search(b38.P, b38.O, p38, sc6);
        const SearchResult r6_b = eng6b.search(b38.P, b38.O, p38, sc6);
        CHECK(r6_a.completed_depth == 6 && r6_b.completed_depth == 6);
        CHECK(r6_a.score == r6_b.score && r6_a.best_move == r6_b.best_move && r6_a.nodes == r6_b.nodes);
        CHECK(r6_a.best_move >= 0 && r6_a.best_move < 64 && (((mv38 >> r6_a.best_move) & 1ULL) != 0ULL));

        sc6.d2_tt_probe = false;
        SearchEngine<P2CoreV3Eval> eng6c(tt6c, &mpc, P2CoreV3Eval(w, true, false));
        const SearchResult r6_no_d2tt = eng6c.search(b38.P, b38.O, p38, sc6);
        CHECK(r6_no_d2tt.completed_depth == 6 && r6_no_d2tt.score == r6_a.score);
        CHECK(r6_no_d2tt.best_move >= 0 && r6_no_d2tt.best_move < 64 && (((mv38 >> r6_no_d2tt.best_move) & 1ULL) != 0ULL));
        std::printf("[PASS] Phase E35-A midgame fastpaths (%s): d=8 1T(%llu)/4T(%llu), d=6 exact=%d mv=%d\n",
                    tag, static_cast<unsigned long long>(r8_1t.nodes),
                    static_cast<unsigned long long>(r8_4t.nodes), r6_a.score, r6_a.best_move);
    };

    run_suite(w_ds, "P2CoreV3-DualSCReLU");
    run_suite(w_fm, "P2CoreV3-FoldedFM16");
}

static void test_phase_e35b_p2core_v4_and_selfplay_fg_mult(const std::vector<XotOpening>& openings) {
    using p2c::eval::P2CoreV4Eval;
    auto w4 = std::make_shared<P2CoreV4Eval::Weights>(P2CoreV4Eval::kMaxStages);
    uint64_t rng = 0xE35B4AE1ULL;
    auto nxt = [&]() -> uint64_t {
        uint64_t z = (rng += 0x9E3779B97F4A7C15ULL);
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
        return z ^ (z >> 31);
    };
    for (int st = 0; st < P2CoreV4Eval::kMaxStages; ++st) {
        auto& tab = w4->stages[static_cast<size_t>(st)];
        tab.linear_bias = static_cast<int32_t>((st - 30) * 6);
        for (int dp = 0; dp < P2CoreV4Eval::kSurplusStates; ++dp) tab.surplus[dp] = static_cast<int16_t>((dp - 32) * 14);
        for (int pm = 0; pm < P2CoreV4Eval::kParityStates; ++pm) tab.parity_lut[pm] = static_cast<int16_t>(static_cast<int64_t>(nxt() % 121ULL) - 60);
        for (int m = 0; m < P2CoreV4Eval::kPotMobStates; ++m) tab.potmob_diff[m] = static_cast<int16_t>((m - 32) * 12);
        for (int e = 0; e < P2CoreV4Eval::kEdgeStabStates; ++e) tab.edge_stab_diff[e] = static_cast<int16_t>((e - 16) * 18);
        for (int k = 0; k < 512; ++k) tab.w_i8[nxt() % P2CoreV4Eval::kV3NumI8States] = static_cast<int8_t>(static_cast<int64_t>(nxt() % 101ULL) - 50);
        for (int k = 0; k < 256; ++k) tab.w_i16[nxt() % P2CoreV4Eval::kV3NumI16States] = static_cast<int16_t>(static_cast<int64_t>(nxt() % 301ULL) - 150);
    }
    w4->ds_table.resize(1);
    w4->ds_table[0].enabled = 1u;
    w4->ds_table[0].use_exact_mob = 1u;
    for (int ft = 0; ft < P2CoreV4Eval::kFmNumTypes; ++ft)
        for (int s = 0; s < P2CoreV4Eval::kFmStatesPerType; ++s)
            for (int f = 0; f < 16; ++f)
                w4->ds_table[0].v_pat[ft][s][f] = static_cast<int8_t>(static_cast<int64_t>(nxt() % 41ULL) - 20);
    for (int st = 0; st < P2CoreV4Eval::kMaxStages; ++st) {
        w4->ds_table[0].stage_enabled[st] = 1u;
        for (int f = 0; f < 16; ++f) {
            w4->ds_table[0].stages[st].w_pos[f] = static_cast<int16_t>(static_cast<int64_t>(nxt() % 201ULL) - 100);
            w4->ds_table[0].stages[st].w_neg[f] = static_cast<int16_t>(static_cast<int64_t>(nxt() % 201ULL) - 100);
        }
    }
    w4->symmetrize();

    MpcTable mpc;
    CHECK(mpc.load_csv("data/mpc_default.csv"));
    int p38 = 0;
    const Board b38 = find_rollout_board(openings, 4, 38, p38);
    const uint64_t mv38 = bb::get_moves(b38.P, b38.O);

    SearchConfig sc{};
    sc.max_depth             = 6;
    sc.endgame_exact_empties = 12;
    sc.mpc_enabled           = true;
    sc.static_mpc            = true;
    sc.fast_gate             = true;
    sc.fast_gate_mult        = 0.65f;
    sc.num_threads           = 1;

    TranspositionTable tt1a(8), tt1b(8), tt4(8);
    SearchEngine<P2CoreV4Eval> eng1a(tt1a, &mpc, P2CoreV4Eval(w4, true, false));
    SearchEngine<P2CoreV4Eval> eng1b(tt1b, &mpc, P2CoreV4Eval(w4, true, false));
    const SearchResult r1a = eng1a.search(b38.P, b38.O, p38, sc);
    const SearchResult r1b = eng1b.search(b38.P, b38.O, p38, sc);
    CHECK(r1a.completed_depth == 6 && r1a.score == r1b.score && r1a.best_move == r1b.best_move && r1a.nodes == r1b.nodes);
    CHECK(r1a.best_move >= 0 && r1a.best_move < 64 && (((mv38 >> r1a.best_move) & 1ULL) != 0ULL));

    sc.num_threads = 4;
    SearchEngine<P2CoreV4Eval> eng4(tt4, &mpc, P2CoreV4Eval(w4, true, false));
    const SearchResult r4 = eng4.search(b38.P, b38.O, p38, sc);
    CHECK(r4.completed_depth == 6 && std::abs(r4.score) < SCORE_ABORT);
    CHECK(r4.best_move >= 0 && r4.best_move < 64 && (((mv38 >> r4.best_move) & 1ULL) != 0ULL));

    // selfplay-dcr 2-game smoke with fast_gate=true & fast_gate_mult=0.65f
    const std::string sp_ring = "/tmp/p2c_test_e35b_dcr.ring";
    std::remove(sp_ring.c_str());
    p2c::train::MmapRingBufferV2 ring;
    CHECK(ring.open(sp_ring, 4096ULL, true, false, false));
    p2c::train::DcrSelfPlayConfig dcfg{};
    dcfg.num_threads       = 2;
    dcfg.num_games         = 2;
    dcfg.tt_mb_per_thread  = 4;
    dcfg.d_fast            = 2;
    dcfg.d_deep            = 2;
    dcfg.p_deep            = 0.25f;
    dcfg.eg_anchor_empties = 8;
    dcfg.fast_gate         = true;
    dcfg.fast_gate_mult    = 0.65f;
    dcfg.seed              = 0xE35B5E1FULL;
    p2c::train::ForkQueue fq;
    std::vector<P2CoreV4Eval> empty_pool;
    const P2CoreV4Eval sp_ev(w4, true, false);
    const auto sp_rep = p2c::train::run_selfplay_dcr(sp_ev, empty_pool, &mpc, ring, &fq, dcfg);
    CHECK(sp_rep.games_completed == 2u && sp_rep.samples_written > 0u);
    ring.close();
    std::remove(sp_ring.c_str());
    std::printf("[PASS] Phase E35-B P2CoreV4Eval search (d=6 1T=%llu / 4T=%llu, fg_mult=0.65) + selfplay-dcr 2-game smoke (samples=%llu)\n",
                static_cast<unsigned long long>(r1a.nodes),
                static_cast<unsigned long long>(r4.nodes),
                static_cast<unsigned long long>(sp_rep.samples_written));
}


static void test_phase_e37a_sel_eg_wld_first(const std::vector<p2c::arena::XotOpening>& openings) {
    using namespace p2c;
    using namespace p2c::eval;
    using namespace p2c::search;

    // Build deterministic P2CoreV3Eval weights + endgame MPC table
    auto w3 = std::make_shared<P2CoreV3Eval::Weights>(P2CoreV3Eval::kMaxStages);
    {
        uint64_t rng = 0xE37A123456789ABCULL;
        auto next_u64 = [&]() -> uint64_t {
            uint64_t z = (rng += 0x9E3779B97F4A7C15ULL);
            z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
            z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
            return z ^ (z >> 31);
        };
        for (int st = 0; st < 60; ++st) {
            auto& tab = w3->stages[static_cast<size_t>(st)];
            tab.linear_bias = static_cast<int32_t>(static_cast<int64_t>(next_u64() % 257ULL) - 128);
            for (int i = 0; i < P2CoreV3Eval::kSurplusStates; ++i)
                tab.surplus[i] = static_cast<int16_t>(static_cast<int64_t>(next_u64() % 65ULL) - 32);
            for (int i = 0; i < P2CoreV3Eval::kParityStates; ++i)
                tab.parity_lut[i] = static_cast<int16_t>(static_cast<int64_t>(next_u64() % 33ULL) - 16);
            for (int k = 0; k < 512; ++k) {
                const uint32_t idx = static_cast<uint32_t>(next_u64() % P2CoreV3Eval::kV3NumI8States);
                tab.w_i8[idx] = static_cast<int8_t>(static_cast<int64_t>(next_u64() % 33ULL) - 16);
            }
        }
    }
    const P2CoreV3Eval ev(w3, false, false);

    MpcTable mpc;
    CHECK(mpc.load_csv("data/mpc_default.csv"));

    auto play_to_empties = [&](size_t op_idx, int target_emp, Board& out_b, int& out_ply) -> bool {
        Board b = openings[op_idx % openings.size()].board;
        int ply = openings[op_idx % openings.size()].ply;
        uint64_t r = 0xE37A0001ULL + op_idx * 1315423911ULL;
        int consec_pass = 0;
        while (b.empties() > target_emp && consec_pass < 2) {
            const uint64_t mv = bb::get_moves(b.P, b.O);
            if (mv == 0ULL) {
                if (bb::get_moves(b.O, b.P) == 0ULL) return false;
                b = apply_pass(b);
                ++consec_pass;
                continue;
            }
            consec_pass = 0;
            const int cnt = bb::popcount(mv);
            r ^= r << 13; r ^= r >> 7; r ^= r << 17;
            const int pick = static_cast<int>(r % static_cast<uint64_t>(cnt));
            uint64_t tmp = mv;
            int sq = MOVE_NONE;
            for (int k = 0; k <= pick; ++k) {
                sq = bb::ctz(tmp);
                tmp &= tmp - 1ULL;
            }
            b = apply_move(b, sq, bb::calc_flip(b.P, b.O, sq));
            ++ply;
        }
        if (b.empties() != target_emp || bb::get_moves(b.P, b.O) == 0ULL) return false;
        out_b = b;
        out_ply = ply;
        return true;
    };

    // E37-A2: Continuous +/-1.0 disc zero-window <-> exact handoff window invariance
    CHECK(floor_div128(SCORE_UNIT - 1) == 0 && ceil_div128(SCORE_UNIT) == 1);
    CHECK(floor_div128(-SCORE_UNIT) == -1 && ceil_div128(-SCORE_UNIT + 1) == 0);

    Board b28{}, b26{}, b24{}, b20{};
    int ply28 = 0, ply26 = 0, ply24 = 0, ply20 = 0;
    bool ok28 = false, ok26 = false, ok24 = false, ok20 = false;
    for (size_t i = 0; i < openings.size() && (!ok28 || !ok26 || !ok24 || !ok20); ++i) {
        if (!ok28) ok28 = play_to_empties(i + 2, 28, b28, ply28);
        if (!ok26) ok26 = play_to_empties(i, 26, b26, ply26);
        if (!ok24) ok24 = play_to_empties(i + 5, 24, b24, ply24);
        if (!ok20) ok20 = play_to_empties(i + 10, 20, b20, ply20);
    }
    CHECK(ok28 && ok26 && ok24 && ok20);

    // (a) Default backward compatibility: eg_wld_first == false at 26e
    {
        SearchConfig cfg{};
        cfg.max_depth             = 60;
        cfg.endgame_exact_empties = 18;
        cfg.endgame_mpc_empties   = 28;
        cfg.endgame_ladder        = true;
        cfg.eg_wld_first          = false;
        cfg.multi_stage_mpc       = true;
        cfg.mpc_enabled           = true;
        cfg.num_threads           = 1;
        cfg.time_limit_ms         = 250;
        cfg.soft_time_limit_ms    = 120;

        TranspositionTable tt1(8), tt2(8);
        SearchEngine<P2CoreV3Eval> e1(tt1, &mpc, ev), e2(tt2, &mpc, ev);
        const auto r26_a = e1.search(b26.P, b26.O, ply26, cfg);
        const auto r26_b = e2.search(b26.P, b26.O, ply26, cfg);
        const uint64_t m26 = bb::get_moves(b26.P, b26.O);
        CHECK(r26_a.best_move >= 0 && r26_a.best_move < 64 && ((m26 >> r26_a.best_move) & 1ULL));
        CHECK(r26_b.best_move >= 0 && r26_b.best_move < 64 && ((m26 >> r26_b.best_move) & 1ULL));
        CHECK(r26_a.nodes > 0 && r26_b.nodes > 0);
    }

    // (b) 26e & 24e WLD-first 1T + 4T Lazy SMP safety
    {
        SearchConfig cfg{};
        cfg.max_depth             = 60;
        cfg.endgame_exact_empties = 18;
        cfg.endgame_mpc_empties   = 28;
        cfg.endgame_ladder        = true;
        cfg.eg_wld_first          = true;
        cfg.multi_stage_mpc       = true;
        cfg.mpc_enabled           = true;
        cfg.num_threads           = 1;
        cfg.time_limit_ms         = 250;
        cfg.soft_time_limit_ms    = 120;

        TranspositionTable tt1(8), tt2(8), tt4(8);
        SearchEngine<P2CoreV3Eval> e1(tt1, &mpc, ev), e2(tt2, &mpc, ev), e4(tt4, &mpc, ev);
        const auto r26_1a = e1.search(b26.P, b26.O, ply26, cfg);
        const auto r26_1b = e2.search(b26.P, b26.O, ply26, cfg);
        const uint64_t m26 = bb::get_moves(b26.P, b26.O);
        CHECK(r26_1a.best_move >= 0 && r26_1a.best_move < 64 && ((m26 >> r26_1a.best_move) & 1ULL));
        CHECK(r26_1b.best_move >= 0 && r26_1b.best_move < 64 && ((m26 >> r26_1b.best_move) & 1ULL));
        CHECK(r26_1a.score >= -SCORE_MAX && r26_1a.score <= SCORE_MAX);
        CHECK(r26_1a.nodes > 0 && r26_1b.nodes > 0);

        SearchConfig cfg4 = cfg;
        cfg4.num_threads = 4;
        const auto r26_4 = e4.search(b26.P, b26.O, ply26, cfg4);
        CHECK(r26_4.best_move >= 0 && r26_4.best_move < 64 && ((m26 >> r26_4.best_move) & 1ULL));
        CHECK(r26_4.score >= -SCORE_MAX && r26_4.score <= SCORE_MAX);
        CHECK(r26_4.nodes > 0);

        // 28e (E37-A2 capped tiers {5,4,3} + 0.60 soft budget) 1T smoke
        TranspositionTable tt28(8);
        SearchEngine<P2CoreV3Eval> e28(tt28, &mpc, ev);
        const auto r28 = e28.search(b28.P, b28.O, ply28, cfg);
        const uint64_t m28 = bb::get_moves(b28.P, b28.O);
        CHECK(r28.best_move >= 0 && r28.best_move < 64 && ((m28 >> r28.best_move) & 1ULL));
        CHECK(r28.score >= -SCORE_MAX && r28.score <= SCORE_MAX);
        CHECK(r28.nodes > 0);

        // 24e (includes kLadderStageWld tier) 1T + 4T
        TranspositionTable tt24_1(8), tt24_4(8);
        SearchEngine<P2CoreV3Eval> e24_1(tt24_1, &mpc, ev), e24_4(tt24_4, &mpc, ev);
        const auto r24_1 = e24_1.search(b24.P, b24.O, ply24, cfg);
        const auto r24_4 = e24_4.search(b24.P, b24.O, ply24, cfg4);
        const uint64_t m24 = bb::get_moves(b24.P, b24.O);
        CHECK(r24_1.best_move >= 0 && r24_1.best_move < 64 && ((m24 >> r24_1.best_move) & 1ULL));
        CHECK(r24_4.best_move >= 0 && r24_4.best_move < 64 && ((m24 >> r24_4.best_move) & 1ULL));
        CHECK(r24_1.score >= -SCORE_MAX && r24_1.score <= SCORE_MAX);
        CHECK(r24_4.score >= -SCORE_MAX && r24_4.score <= SCORE_MAX);
        CHECK(r24_1.nodes > 0 && r24_4.nodes > 0);
    }

    // (c) 24e winning/losing margin sign consistency + 20e exact_endgame unaffected
    {
        SearchConfig cfg{};
        cfg.max_depth             = 60;
        cfg.endgame_exact_empties = 18;
        cfg.endgame_mpc_empties   = 28;
        cfg.endgame_ladder        = true;
        cfg.eg_wld_first          = true;
        cfg.multi_stage_mpc       = true;
        cfg.mpc_enabled           = true;
        cfg.num_threads           = 1;
        cfg.time_limit_ms         = 1200;
        cfg.soft_time_limit_ms    = 600;
        cfg.remaining_game_ms     = 3000;

        TranspositionTable tt20(8);
        SearchEngine<P2CoreV3Eval> e20(tt20, &mpc, ev);
        const auto r20 = e20.search(b20.P, b20.O, ply20, cfg);
        const uint64_t m20 = bb::get_moves(b20.P, b20.O);
        CHECK(r20.best_move >= 0 && r20.best_move < 64 && ((m20 >> r20.best_move) & 1ULL));
        CHECK(r20.exact_endgame);

        SearchConfig cfg24 = cfg;
        cfg24.time_limit_ms      = 250;
        cfg24.soft_time_limit_ms = 120;
        TranspositionTable tt_w(8);
        SearchEngine<P2CoreV3Eval> ew(tt_w, &mpc, ev);
        const auto r24_w = ew.search(b24.P, b24.O, ply24, cfg24);
        CHECK(r24_w.score >= -SCORE_MAX && r24_w.score <= SCORE_MAX);
        if (r24_w.score > 0) CHECK(r24_w.score >= 2 * SCORE_UNIT || r24_w.completed_depth < 24);
        if (r24_w.score < 0) CHECK(r24_w.score <= -2 * SCORE_UNIT || r24_w.completed_depth < 24);
    }

    // (d) KV roundtrip for "eg_wld_first"
    {
        SearchConfig kv_cfg{};
        CHECK(!kv_cfg.eg_wld_first);
        double v = -1.0;
        CHECK(get_search_param_kv(kv_cfg, "eg_wld_first", v) && v == 0.0);
        CHECK(apply_search_param_kv(kv_cfg, "eg_wld_first", 1.0));
        CHECK(kv_cfg.eg_wld_first);
        CHECK(get_search_param_kv(kv_cfg, "eg_wld_first", v) && v == 1.0);
        CHECK(apply_search_param_kv(kv_cfg, "eg_wld_first", 0.0));
        CHECK(!kv_cfg.eg_wld_first);
        CHECK(get_search_param_kv(kv_cfg, "eg_wld_first", v) && v == 0.0);
    }

    // (e) Arena 2+2 game smoke: cand_eg_wld_first=true vs base_eg_wld_first=false
    {
        p2c::arena::ArenaConfig acfg{};
        acfg.depth                  = 60;
        acfg.game_time_ms           = 500;
        acfg.endgame_empties        = 18;
        acfg.endgame_mpc_empties    = 28;
        acfg.mpc_enabled            = true;
        acfg.cand_multi_stage_mpc   = true;
        acfg.base_multi_stage_mpc   = true;
        acfg.cand_endgame_ladder    = true;
        acfg.base_endgame_ladder    = true;
        acfg.cand_eg_wld_first      = true;
        acfg.base_eg_wld_first      = false;
        acfg.num_threads            = 2;
        acfg.tt_mb                  = 4;
        acfg.sprt.max_games         = 4;

        const auto ares = p2c::arena::run_xot_arena(ev, &mpc, ev, &mpc, openings, acfg);
        CHECK(ares.sprt.total_games() == 4);
        CHECK(ares.total_nodes > 0);
        std::printf("[PASS] Phase E37-A2 WLD-first +/-1.0-disc MPC windows + 23..28e capped scheduler + KV + 4-game Arena smoke (games=%d, nodes=%llu)\n",
                    ares.sprt.total_games(),
                    static_cast<unsigned long long>(ares.total_nodes));
    }
}


static void test_phase_e37b_stack_canon_and_cut_asym(const std::vector<p2c::arena::XotOpening>& openings) {
    using namespace p2c;
    using namespace p2c::eval;
    using namespace p2c::search;

    // 1. SearchConfig defaults & KV roundtrip + clamping
    SearchConfig cfg{};
    CHECK(cfg.cut_asym_mpc == false);
    CHECK(std::fabs(cfg.cut_mpc_t_delta - 0.12f) < 1e-6f);

    double v = -1.0;
    CHECK(get_search_param_kv(cfg, "cut_asym_mpc", v) && v == 0.0);
    CHECK(get_search_param_kv(cfg, "cut_mpc_t_delta", v) && std::fabs(v - 0.12) < 1e-6);

    CHECK(apply_search_param_kv(cfg, "cut_asym_mpc", 1.0) && cfg.cut_asym_mpc);
    CHECK(apply_search_param_kv(cfg, "cut_mpc_t_delta", 0.99) && std::fabs(cfg.cut_mpc_t_delta - 0.50f) < 1e-6f);
    CHECK(apply_search_param_kv(cfg, "cut_mpc_t_delta", -0.50) && std::fabs(cfg.cut_mpc_t_delta - 0.00f) < 1e-6f);
    CHECK(apply_search_param_kv(cfg, "cut_mpc_t_delta", 0.18) && std::fabs(cfg.cut_mpc_t_delta - 0.18f) < 1e-6f);

    // 2. ThreadState::OrderedMove / PlyScratch layout checks
    static_assert(sizeof(p2c::search::detail::ThreadState::OrderedMove) == 32, "OrderedMove must be 32 bytes");
    static_assert(alignof(p2c::search::detail::ThreadState::PlyScratch) == 64, "PlyScratch must be 64-byte aligned");

    // 3. Bit-exact search equivalence: P2CoreV3Eval vs P2CoreV3CanonEval (DualScrelu & FoldedFm16)
    auto make_v3_w = [](uint64_t seed, bool folded_fm) {
        uint64_t s = seed;
        auto nxt = [&]() -> uint64_t {
            uint64_t z = (s += 0x9E3779B97F4A7C15ULL);
            z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
            z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
            return z ^ (z >> 31);
        };
        auto w = std::make_shared<P2CoreV3Eval::Weights>(P2CoreV3Eval::kMaxStages);
        for (int st = 0; st < P2CoreV3Eval::kMaxStages; ++st) {
            auto& tab = w->stages[static_cast<size_t>(st)];
            tab.linear_bias = static_cast<int32_t>(static_cast<int64_t>(nxt() % 257ULL) - 128);
            for (int i = 0; i < P2CoreV3Eval::kSurplusStates; ++i)
                tab.surplus[i] = static_cast<int16_t>(static_cast<int64_t>(nxt() % 65ULL) - 32);
            for (int i = 0; i < P2CoreV3Eval::kParityStates; ++i)
                tab.parity_lut[i] = static_cast<int16_t>(static_cast<int64_t>(nxt() % 33ULL) - 16);
            for (int k = 0; k < 512; ++k) {
                const uint32_t id = static_cast<uint32_t>(nxt() % P2CoreV3Eval::kV3NumI8States);
                tab.w_i8[id] = static_cast<int8_t>(static_cast<int64_t>(nxt() % 33ULL) - 16);
            }
            for (int k = 0; k < 256; ++k) {
                const uint32_t id = static_cast<uint32_t>(nxt() % P2CoreV3Eval::kV3NumI16States);
                tab.w_i16[id] = static_cast<int16_t>(static_cast<int64_t>(nxt() % 65ULL) - 32);
            }
        }
        if (folded_fm) {
            w->fm_table.resize(1);
            auto& fm = w->fm_table[0];
            fm.enabled = 1u;
            for (int ft = 0; ft < P2CoreV3Eval::kFmNumTypes; ++ft)
                for (int st_i = 0; st_i < P2CoreV3Eval::kFmStatesPerType; ++st_i)
                    for (int f = 0; f < 16; ++f)
                        fm.v_pat[ft][st_i][f] = static_cast<int8_t>(static_cast<int64_t>(nxt() % 41ULL) - 20);
            for (int st = 0; st < P2CoreV3Eval::kMaxStages; ++st) {
                fm.stage_enabled[st] = 1u;
                for (int f = 0; f < 16; ++f) {
                    fm.alpha[st][f]   = static_cast<int16_t>(static_cast<int64_t>(nxt() % 401ULL) - 200);
                    fm.fm_bias[st][f] = static_cast<int16_t>(static_cast<int64_t>(nxt() % 81ULL) - 40);
                }
            }
        } else {
            w->ds_table.resize(1);
            auto& ds = w->ds_table[0];
            ds.enabled = 1u;
            ds.use_exact_mob = 1u;
            for (int ft = 0; ft < P2CoreV3Eval::kFmNumTypes; ++ft)
                for (int st_i = 0; st_i < P2CoreV3Eval::kFmStatesPerType; ++st_i)
                    for (int h = 0; h < 16; ++h)
                        ds.v_pat[ft][st_i][h] = static_cast<int8_t>(static_cast<int64_t>(nxt() % 41ULL) - 20);
            for (int st = 0; st < P2CoreV3Eval::kMaxStages; ++st) {
                ds.stage_enabled[st] = 1u;
                for (int h = 0; h < 16; ++h) {
                    ds.stages[st].bias[h]  = static_cast<int16_t>(static_cast<int64_t>(nxt() % 121ULL) - 60);
                    ds.stages[st].w_pos[h] = static_cast<int16_t>(static_cast<int64_t>(nxt() % 401ULL) - 200);
                    ds.stages[st].w_neg[h] = static_cast<int16_t>(static_cast<int64_t>(nxt() % 401ULL) - 200);
                }
            }
        }
        w->symmetrize();
        return w;
    };

    MpcTable mpc;
    for (int d = 2; d <= 16; ++d) {
        const int ds = (d <= 4) ? 1 : ((d <= 8) ? 2 : 4);
        for (int b = 0; b < 6; ++b) {
            MpcEntry e{};
            e.a = 1.0f; e.inv_a = 1.0f; e.b = 0.0f;
            e.sigma = 220.0f + 15.0f * static_cast<float>(d - ds);
            e.valid = true;
            mpc.set_entry(b, d, e);
        }
    }

    auto play_to_ply = [](Board b, int target_ply) {
        int cur_ply = bb::popcount(b.P | b.O) - 4;
        while (cur_ply < target_ply) {
            uint64_t mv = bb::get_moves(b.P, b.O);
            if (!mv) {
                if (!bb::get_moves(b.O, b.P)) break;
                b = Board{b.O, b.P};
                continue;
            }
            int sq = bb::ctz(mv);
            b = apply_move(b, sq, bb::calc_flip(b.P, b.O, sq));
            ++cur_ply;
        }
        return b;
    };

    std::vector<Board> test_boards;
    for (size_t i = 0; i < std::min<size_t>(4, openings.size()); ++i) {
        test_boards.push_back(play_to_ply(openings[i].board, 14 + static_cast<int>(i * 3)));
    }

    for (bool fm : {false, true}) {
        auto w = make_v3_w(fm ? 0xE37BA002ULL : 0xE37BA001ULL, fm);
        CHECK(w->has_canon_v3());
        TranspositionTable tt_ref(8), tt_can(8);
        SearchEngine<P2CoreV3Eval> eng_ref(tt_ref, &mpc, P2CoreV3Eval(w, true, false));
        SearchEngine<P2CoreV3CanonEval> eng_can(tt_can, &mpc, P2CoreV3CanonEval(w, true, false));

        SearchConfig sc{};
        sc.max_depth = 8;
        sc.num_threads = 1;
        sc.mpc_enabled = true;
        sc.multi_stage_mpc = true;
        sc.static_mpc = true;
        sc.fast_gate = true;
        sc.cut_asym_mpc = false;

        for (const Board& b : test_boards) {
            tt_ref.clear();
            tt_can.clear();
            const int ply = bb::popcount(b.P | b.O) - 4;
            const SearchResult r_ref = eng_ref.search(b.P, b.O, ply, sc);
            const SearchResult r_can = eng_can.search(b.P, b.O, ply, sc);
            CHECK(r_can.best_move == r_ref.best_move);
            CHECK(r_can.score == r_ref.score);
            CHECK(r_can.nodes == r_ref.nodes);
        }

        // 4. cut_asym_mpc delta==0.0 must be 0-bit identical to cut_asym_mpc==false,
        //    and cut_asym_mpc==true with delta=0.25 must run cleanly and produce valid moves.
        uint64_t total_base = 0, total_asym = 0;
        for (const Board& b : test_boards) {
            const int ply = bb::popcount(b.P | b.O) - 4;
            sc.cut_asym_mpc = false;
            sc.cut_mpc_t_delta = 0.12f;
            tt_can.clear();
            eng_can.clear_aux_tt();
            const SearchResult r_off = eng_can.search(b.P, b.O, ply, sc);

            sc.cut_asym_mpc = true;
            sc.cut_mpc_t_delta = 0.0f;
            tt_can.clear();
            eng_can.clear_aux_tt();
            const SearchResult r_zero = eng_can.search(b.P, b.O, ply, sc);
            CHECK(r_zero.best_move == r_off.best_move);
            CHECK(r_zero.score == r_off.score);
            CHECK(r_zero.nodes == r_off.nodes);

            sc.cut_asym_mpc = true;
            sc.cut_mpc_t_delta = 0.25f;
            tt_can.clear();
            const SearchResult r_on = eng_can.search(b.P, b.O, ply, sc);
            CHECK(r_on.best_move >= 0 && r_on.best_move < 64 && ((bb::get_moves(b.P, b.O) >> r_on.best_move) & 1ULL));
            CHECK(std::abs(r_on.score) <= SCORE_MAX);
            total_base += r_off.nodes;
            total_asym += r_on.nodes;
        }
        CHECK(total_base > 0 && total_asym > 0);
    }
    std::printf("[PASS] Phase E37-B PlyScratch stack arena, P2CoreV3CanonEval bit-exact search, & cut-node asymmetric MPC\n");
}


static void test_phase_e37c_d3nws_iir_and_multicut(const std::vector<p2c::arena::XotOpening>& openings) {
    using namespace p2c;
    using namespace p2c::eval;
    using namespace p2c::search;

    // 1. KV round-trip & clamping
    {
        SearchConfig cfg{};
        CHECK(!cfg.mid_iir);
        CHECK(cfg.iir_min_depth == 6);
        CHECK(!cfg.mid_multicut);
        CHECK(cfg.multicut_m == 6);
        CHECK(cfg.multicut_c == 3);

        CHECK(apply_search_param_kv(cfg, "mid_iir", 1.0));
        CHECK(apply_search_param_kv(cfg, "iir_min_depth", 2.0));
        CHECK(cfg.iir_min_depth == 4);
        CHECK(apply_search_param_kv(cfg, "iir_min_depth", 20.0));
        CHECK(cfg.iir_min_depth == 12);
        CHECK(apply_search_param_kv(cfg, "iir_min_depth", 7.0));

        CHECK(apply_search_param_kv(cfg, "mid_multicut", 1.0));
        CHECK(apply_search_param_kv(cfg, "multicut_m", 1.0));
        CHECK(cfg.multicut_m == 2);
        CHECK(apply_search_param_kv(cfg, "multicut_m", 25.0));
        CHECK(cfg.multicut_m == 12);
        CHECK(apply_search_param_kv(cfg, "multicut_m", 8.0));

        CHECK(apply_search_param_kv(cfg, "multicut_c", 1.0));
        CHECK(cfg.multicut_c == 2);
        CHECK(apply_search_param_kv(cfg, "multicut_c", 10.0));
        CHECK(cfg.multicut_c == 6);
        CHECK(apply_search_param_kv(cfg, "multicut_c", 4.0));

        double v = -1.0;
        CHECK(get_search_param_kv(cfg, "mid_iir", v) && v == 1.0);
        CHECK(get_search_param_kv(cfg, "iir_min_depth", v) && v == 7.0);
        CHECK(get_search_param_kv(cfg, "mid_multicut", v) && v == 1.0);
        CHECK(get_search_param_kv(cfg, "multicut_m", v) && v == 8.0);
        CHECK(get_search_param_kv(cfg, "multicut_c", v) && v == 4.0);
    }

    auto make_v3_w = [](uint64_t seed) {
        uint64_t st_rng = seed;
        auto nxt = [&]() -> uint64_t {
            uint64_t z = (st_rng += 0x9E3779B97F4A7C15ULL);
            z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
            z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
            return z ^ (z >> 31);
        };
        auto w = std::make_shared<P2CoreV3Eval::Weights>(P2CoreV3Eval::kMaxStages);
        for (int st = 0; st < P2CoreV3Eval::kMaxStages; ++st) {
            auto& tab = w->stages[static_cast<size_t>(st)];
            tab.linear_bias = static_cast<int32_t>(static_cast<int64_t>(nxt() % 257ULL) - 128);
            for (int k = 0; k < 512; ++k) {
                const uint32_t id = static_cast<uint32_t>(nxt() % P2CoreV3Eval::kV3NumI8States);
                tab.w_i8[id] = static_cast<int8_t>(static_cast<int64_t>(nxt() % 33ULL) - 16);
            }
            for (int k = 0; k < 256; ++k) {
                const uint32_t id = static_cast<uint32_t>(nxt() % P2CoreV3Eval::kV3NumI16States);
                tab.w_i16[id] = static_cast<int16_t>(static_cast<int64_t>(nxt() % 65ULL) - 32);
            }
        }
        w->symmetrize();
        return w;
    };

    auto w = make_v3_w(0xE37C0001ULL);
    MpcTable mpc{};
    for (int d = 2; d <= 16; ++d) {
        const int ds = (d <= 4) ? 1 : ((d <= 8) ? 2 : 4);
        for (int b = 0; b < 6; ++b) {
            MpcEntry e{};
            e.a = 1.0f; e.inv_a = 1.0f; e.b = 0.0f;
            e.sigma = 220.0f + 15.0f * static_cast<float>(d - ds);
            e.valid = true;
            mpc.set_entry(b, d, e);
        }
    }

    auto play_to_empties = [](Board b, int target_empties) {
        while (64 - bb::popcount(b.P | b.O) > target_empties) {
            uint64_t mv = bb::get_moves(b.P, b.O);
            if (!mv) {
                if (!bb::get_moves(b.O, b.P)) break;
                b = Board{b.O, b.P};
                continue;
            }
            int sq = bb::ctz(mv);
            b = apply_move(b, sq, bb::calc_flip(b.P, b.O, sq));
        }
        return b;
    };

    Board b_mid = play_to_empties(openings[0].board, 36);
    const int ply_mid = bb::popcount(b_mid.P | b_mid.O) - 4;
    Board b_eg = play_to_empties(openings[1 % openings.size()].board, 20);
    const int ply_eg = bb::popcount(b_eg.P | b_eg.O) - 4;

    // 2. pvs_depth3_nws 0-bit identity check (d=3 empty TT: etc_min_depth=6 vs etc_min_depth=3,
    //    and d=6 1T determinism with cut_asym_mpc=false and true)
    {
        TranspositionTable tt_a(8), tt_b(8);
        SearchEngine<P2CoreV3Eval> eng_a(tt_a, &mpc, P2CoreV3Eval(w, true, false));
        SearchEngine<P2CoreV3Eval> eng_b(tt_b, &mpc, P2CoreV3Eval(w, true, false));

        for (bool asym : {false, true}) {
            SearchConfig sc_fast{};
            sc_fast.max_depth = 3;
            sc_fast.num_threads = 1;
            sc_fast.mpc_enabled = true;
            sc_fast.mid_mpc_d3 = true;
            sc_fast.etc_min_depth = 6;
            sc_fast.cut_asym_mpc = asym;
            sc_fast.cut_mpc_t_delta = 0.20f;

            SearchConfig sc_ref = sc_fast;
            sc_ref.etc_min_depth = 3; // bypasses pvs_depth3_nws; empty TT at d=3 has 0 ETC hits

            tt_a.clear(); eng_a.clear_aux_tt();
            tt_b.clear(); eng_b.clear_aux_tt();
            const SearchResult ra3 = eng_a.search(b_mid.P, b_mid.O, ply_mid, sc_fast);
            const SearchResult rb3 = eng_b.search(b_mid.P, b_mid.O, ply_mid, sc_ref);
            CHECK(ra3.best_move == rb3.best_move);
            CHECK(ra3.score == rb3.score);
            CHECK(ra3.nodes == rb3.nodes);

            // d=6 1T determinism through pvs_depth3_nws
            sc_fast.max_depth = 6;
            tt_a.clear(); eng_a.clear_aux_tt();
            tt_b.clear(); eng_b.clear_aux_tt();
            const SearchResult ra6 = eng_a.search(b_mid.P, b_mid.O, ply_mid, sc_fast);
            const SearchResult rb6 = eng_b.search(b_mid.P, b_mid.O, ply_mid, sc_fast);
            CHECK(ra6.best_move == rb6.best_move);
            CHECK(ra6.score == rb6.score);
            CHECK(ra6.nodes == rb6.nodes);
            CHECK(ra6.best_move >= 0 && ra6.best_move < 64 && ((bb::get_moves(b_mid.P, b_mid.O) >> ra6.best_move) & 1ULL));
            CHECK(std::abs(ra6.score) <= SCORE_MAX);
        }
    }

    // 3 & 4. --mid-iir and --mid-multicut: d=8 1T determinism, 4T Lazy SMP safety, empties==20 exact invariance
    {
        TranspositionTable tt(8);
        SearchEngine<P2CoreV3Eval> eng(tt, &mpc, P2CoreV3Eval(w, true, false));

        SearchConfig sc_eg_base{};
        sc_eg_base.max_depth = 20;
        sc_eg_base.num_threads = 1;
        sc_eg_base.mpc_enabled = false;
        sc_eg_base.endgame_exact_empties = 20;
        tt.clear(); eng.clear_aux_tt();
        const SearchResult eg_ref = eng.search(b_eg.P, b_eg.O, ply_eg, sc_eg_base);
        CHECK(eg_ref.exact_endgame);

        for (int mode = 0; mode < 2; ++mode) {
            const bool use_iir = (mode == 0);
            const bool use_mc  = (mode == 1);

            SearchConfig sc_mid{};
            sc_mid.max_depth = 8;
            sc_mid.num_threads = 1;
            sc_mid.mpc_enabled = true;
            sc_mid.mid_iir = use_iir;
            sc_mid.iir_min_depth = 6;
            sc_mid.mid_multicut = use_mc;
            sc_mid.multicut_m = 6;
            sc_mid.multicut_c = 3;

            tt.clear(); eng.clear_aux_tt();
            const SearchResult r1 = eng.search(b_mid.P, b_mid.O, ply_mid, sc_mid);
            tt.clear(); eng.clear_aux_tt();
            const SearchResult r2 = eng.search(b_mid.P, b_mid.O, ply_mid, sc_mid);
            CHECK(r1.best_move == r2.best_move);
            CHECK(r1.score == r2.score);
            CHECK(r1.nodes == r2.nodes);
            CHECK(r1.best_move >= 0 && r1.best_move < 64 && ((bb::get_moves(b_mid.P, b_mid.O) >> r1.best_move) & 1ULL));
            CHECK(std::abs(r1.score) <= SCORE_MAX);

            // 4T Lazy SMP safety
            sc_mid.num_threads = 4;
            tt.clear(); eng.clear_aux_tt();
            const SearchResult r4 = eng.search(b_mid.P, b_mid.O, ply_mid, sc_mid);
            CHECK(r4.best_move >= 0 && r4.best_move < 64 && ((bb::get_moves(b_mid.P, b_mid.O) >> r4.best_move) & 1ULL));
            CHECK(std::abs(r4.score) <= SCORE_MAX);

            // empties == 20 exact endgame invariance
            SearchConfig sc_eg = sc_eg_base;
            sc_eg.mid_iir = use_iir;
            sc_eg.mid_multicut = use_mc;
            tt.clear(); eng.clear_aux_tt();
            const SearchResult eg_r = eng.search(b_eg.P, b_eg.O, ply_eg, sc_eg);
            CHECK(eg_r.exact_endgame);
            CHECK(eg_r.score == eg_ref.score);
        }
    }

    // 5. 4-game Arena smoke: cand(mid_iir + mid_multicut) vs base(both OFF)
    {
        p2c::arena::ArenaConfig acfg{};
        acfg.depth = 60;
        acfg.game_time_ms = 500;
        acfg.endgame_empties = 18;
        acfg.mpc_enabled = true;
        acfg.cand_mid_iir = true;
        acfg.cand_mid_multicut = true;
        acfg.base_mid_iir = false;
        acfg.base_mid_multicut = false;
        acfg.num_threads = 2;
        acfg.tt_mb = 4;
        acfg.sprt.max_games = 4;

        P2CoreV3Eval ev(w, true, false);
        const auto ares = p2c::arena::run_xot_arena(ev, &mpc, ev, &mpc, openings, acfg);
        CHECK(ares.sprt.total_games() == 4);
        CHECK(ares.total_nodes > 0);
        std::printf("[PASS] Phase E37-C flat pvs_depth3_nws, mid-IIR, & Cut-node Multi-Cut (KV, 0-bit d3, 1T/4T, 20e exact, 4-game Arena: games=%d, nodes=%llu)\n",
                    ares.sprt.total_games(),
                    static_cast<unsigned long long>(ares.total_nodes));
    }
}


static void test_xot_holdout_300_integrity() {
    using namespace p2c;
    using namespace p2c::arena;
    const std::string holdout_path = "data/xot_holdout_300.txt";
    std::ifstream probe(holdout_path);
    if (!probe.good()) {
        std::printf("[SKIP] data/xot_holdout_300.txt not present\n");
        return;
    }
    probe.close();

    const auto holdout = load_xot_openings(holdout_path);
    CHECK(holdout.size() == 300u);

    auto canon_pair = [](uint64_t P, uint64_t O) -> std::pair<uint64_t, uint64_t> {
        std::pair<uint64_t, uint64_t> best{P, O};
        for (int sym = 1; sym < 8; ++sym) {
            const std::pair<uint64_t, uint64_t> cand{
                eval::transform_bb(P, sym),
                eval::transform_bb(O, sym)
            };
            if (cand < best) best = cand;
        }
        return best;
    };

    const auto base_openings = load_xot_openings("data/xot_openings.txt");
    CHECK(base_openings.size() == 300u);
    std::set<std::pair<uint64_t, uint64_t>> base_canon;
    for (const auto& op : base_openings) {
        base_canon.insert(canon_pair(op.board.P, op.board.O));
    }

    constexpr uint64_t kCornerMask = 0x8100000000000081ULL;
    std::set<std::pair<uint64_t, uint64_t>> holdout_canon;
    size_t d4_overlap = 0u;
    for (const auto& op : holdout) {
        CHECK(op.ply == 8);
        CHECK(op.line.size() == 16u);
        CHECK(((op.board.P | op.board.O) & kCornerMask) == 0ULL);
        const uint64_t mp = bb::get_moves(op.board.P, op.board.O);
        const uint64_t mo = bb::get_moves(op.board.O, op.board.P);
        CHECK(mp != 0ULL && mo != 0ULL);
        const int mob_diff = bb::popcount(mp) - bb::popcount(mo);
        CHECK(mob_diff >= -4 && mob_diff <= 4);
        const auto key = canon_pair(op.board.P, op.board.O);
        CHECK(holdout_canon.insert(key).second);
        if (base_canon.count(key) != 0u) ++d4_overlap;
    }
    CHECK(holdout_canon.size() == 300u);
    CHECK(d4_overlap == 0u);
    std::printf("[PASS] data/xot_holdout_300.txt integrity (300/300 unique D4, 0 overlap with xot_openings.txt)\n");
}


static void test_phase_e43b_reserve_clock_and_cmh(const std::vector<p2c::arena::XotOpening>& openings) {
    using namespace p2c;
    using namespace p2c::search;
    CHECK(!openings.empty());

    // 1. 0-bit compatibility: default SearchConfig{} vs nullptr in compute_move_time_budget for e=1..60
    {
        const SearchConfig def_cfg{};
        for (int rem : {300, 600, 1000, 3000}) {
            for (int e = 1; e <= 60; ++e) {
                int s0 = 0, h0 = 0, s1 = 0, h1 = 0;
                compute_move_time_budget(rem, e, s0, h0, nullptr);
                compute_move_time_budget(rem, e, s1, h1, &def_cfg);
                CHECK(s0 == s1 && h0 == h1);
            }
        }
    }

    // 2. Parameter KV round-trip & clamping
    {
        SearchConfig c{};
        double v = -1.0;
        CHECK(apply_search_param_kv(c, "tm_eg_reserve_ms", 300.0));
        CHECK(get_search_param_kv(c, "tm_eg_reserve_ms", v) && std::abs(v - 300.0) < 1e-9);
        CHECK(apply_search_param_kv(c, "tm_eg_reserve_ms", 9999.0));
        CHECK(c.tm_eg_reserve_ms == 800);
        CHECK(apply_search_param_kv(c, "tm_eg_reserve_ms", -50.0));
        CHECK(c.tm_eg_reserve_ms == 0);

        CHECK(apply_search_param_kv(c, "eg_wld_23_24_kappa", 3.50));
        CHECK(get_search_param_kv(c, "eg_wld_23_24_kappa", v) && std::abs(v - 3.50) < 1e-6);
        CHECK(apply_search_param_kv(c, "eg_wld_23_24_kappa", 10.0));
        CHECK(std::abs(c.eg_wld_23_24_kappa - 6.0f) < 1e-6f);
        CHECK(apply_search_param_kv(c, "eg_wld_23_24_kappa", 0.1));
        CHECK(std::abs(c.eg_wld_23_24_kappa - 1.0f) < 1e-6f);

        CHECK(apply_search_param_kv(c, "cmh_scale", 1.25));
        CHECK(get_search_param_kv(c, "cmh_scale", v) && std::abs(v - 1.25) < 1e-6);
        CHECK(apply_search_param_kv(c, "cmh_scale", 5.0));
        CHECK(std::abs(c.cmh_scale - 2.0f) < 1e-6f);
        CHECK(apply_search_param_kv(c, "cmh_scale", -1.0));
        CHECK(std::abs(c.cmh_scale - 0.0f) < 1e-6f);
    }

    // 3. Reserve-Split clock invariants
    int s52_res = 0, h52_res = 0, s51_res = 0, h51_res = 0;
    int sim_rem_at_22 = 0;
    {
        SearchConfig res_cfg{};
        res_cfg.tm_eg_reserve_ms = 300;
        res_cfg.tm_w_open        = 1.38f;
        res_cfg.tm_w_eg_21_24    = 2.00f;
        res_cfg.tm_hard_mult     = 0.92f;

        int s52_def = 0, h52_def = 0, s51_def = 0, h51_def = 0;
        compute_move_time_budget(3000, 52, s52_def, h52_def, nullptr);
        compute_move_time_budget(3000, 51, s51_def, h51_def, nullptr);
        compute_move_time_budget(3000, 52, s52_res, h52_res, &res_cfg);
        compute_move_time_budget(3000, 51, s51_res, h51_res, &res_cfg);
        CHECK(s52_res > s52_def);
        CHECK(s51_res > s51_def);
        CHECK(s51_res >= s52_res && s51_res * 100 <= s52_res * 120);

        for (int rem : {400, 600, 1000, 3000}) {
            const int reserve = std::min(15, std::max(0, rem / 32));
            const int usable  = std::max(5, rem - reserve);
            for (int e = 23; e <= 52; ++e) {
                int s = 0, h = 0;
                compute_move_time_budget(rem, e, s, h, &res_cfg);
                const int fl = eg_reserve_floor_ms(e, usable, res_cfg.tm_eg_reserve_ms);
                CHECK(s >= 5 && h >= s);
                CHECK((rem - h >= fl) || (s == h));
            }
        }

        // Simulate hard game from rem=3000 consuming hard_ms every move from 52e down to 24e
        int rem_sim = 3000;
        int rem_at_24 = 0;
        for (int e = 52; e >= 24; e -= 2) {
            if (e == 24) rem_at_24 = rem_sim;
            int s = 0, h = 0;
            compute_move_time_budget(rem_sim, e, s, h, &res_cfg);
            rem_sim -= h;
        }
        int rem_leg = 3000;
        for (int e = 52; e >= 24; e -= 2) {
            int s = 0, h = 0;
            compute_move_time_budget(rem_leg, e, s, h, nullptr);
            rem_leg -= h;
        }
        int rem_soft = 3000;
        for (int e = 52; e >= 24; e -= 2) {
            int s = 0, h = 0;
            compute_move_time_budget(rem_soft, e, s, h, &res_cfg);
            rem_soft -= s;
        }
        sim_rem_at_22 = rem_sim;
        CHECK(rem_at_24 >= 280);
        CHECK(sim_rem_at_22 >= 200 && sim_rem_at_22 >= rem_leg * 3);
        CHECK(rem_soft >= 400);

        // Vault unlocks at e <= 22: matches legacy allocation for <=22e
        for (int e : {22, 20, 18}) {
            int s_r = 0, h_r = 0, s_d = 0, h_d = 0;
            SearchConfig no_res_same = res_cfg;
            no_res_same.tm_eg_reserve_ms = 0;
            compute_move_time_budget(sim_rem_at_22, e, s_r, h_r, &res_cfg);
            compute_move_time_budget(sim_rem_at_22, e, s_d, h_d, &no_res_same);
            CHECK(s_r == s_d && h_r == h_d);
            CHECK(s_r >= 10 && h_r >= s_r);
        }
    }

    // 4. CMH 0-bit compat (cmh_scale=0.0f vs default) & active CMH + WLD guard smoke
    MpcTable mpc;
    CHECK(mpc.load_csv("data/mpc_default.csv"));

    const Board mid_b = openings[0].board;
    const int mid_ply = openings[0].ply;
    {
        SearchConfig c_def{};
        c_def.max_depth = 8;
        c_def.num_threads = 1;
        c_def.endgame_exact_empties = 14;
        c_def.endgame_mpc_empties = 22;
        c_def.mpc_enabled = true;

        SearchConfig c_zero = c_def;
        c_zero.cmh_scale = 0.0f;

        TranspositionTable tt0(8);
        SearchEngine<eval::MobilityEval> eng0(tt0, &mpc, eval::MobilityEval{});
        const SearchResult r0 = eng0.search(mid_b.P, mid_b.O, mid_ply, c_def);

        TranspositionTable tt1(8);
        SearchEngine<eval::MobilityEval> eng1(tt1, &mpc, eval::MobilityEval{});
        const SearchResult r1 = eng1.search(mid_b.P, mid_b.O, mid_ply, c_zero);
        CHECK(r0.best_move == r1.best_move && r0.score == r1.score && r0.nodes == r1.nodes);
    }

    // Midgame d=10 with cmh_scale=1.0f + tm_eg_reserve_ms=300
    uint64_t mid_nodes = 0;
    int mid_move = MOVE_NONE;
    {
        SearchConfig c_cmh{};
        c_cmh.max_depth = 10;
        c_cmh.num_threads = 1;
        c_cmh.mpc_enabled = true;
        c_cmh.cmh_scale = 1.0f;
        c_cmh.eg_wld_23_24_kappa = 3.5f;
        c_cmh.tm_eg_reserve_ms = 300;
        TranspositionTable tt(8);
        SearchEngine<eval::MobilityEval> eng(tt, &mpc, eval::MobilityEval{});
        const SearchResult r = eng.search(mid_b.P, mid_b.O, mid_ply, c_cmh);
        const uint64_t leg = bb::get_moves(mid_b.P, mid_b.O);
        CHECK(r.best_move >= 0 && r.best_move < 64 && ((leg >> r.best_move) & 1ULL));
        CHECK(std::abs(r.score) <= SCORE_MAX);
        mid_nodes = r.nodes;
        mid_move  = r.best_move;
    }

    // 24e endgame ladder smoke with eg_wld_23_24_kappa=3.5f + tm_eg_reserve_ms=300 + cmh_scale=1.0f
    Board eg24 = openings[1 % openings.size()].board;
    int ply24 = openings[1 % openings.size()].ply;
    {
        uint64_t rng = 0xE43B2424CAFE1234ULL;
        while (bb::popcount(~(eg24.P | eg24.O)) > 24) {
            uint64_t mv = bb::get_moves(eg24.P, eg24.O);
            if (!mv) {
                if (!bb::get_moves(eg24.O, eg24.P)) break;
                eg24 = Board{eg24.O, eg24.P};
                continue;
            }
            rng ^= rng << 13; rng ^= rng >> 7; rng ^= rng << 17;
            const int cnt = bb::popcount(mv);
            int pick = static_cast<int>(rng % static_cast<uint64_t>(cnt));
            int sq = 0;
            while (mv) {
                const int s = bb::ctz(mv);
                mv &= (mv - 1ULL);
                if (pick-- == 0) { sq = s; break; }
            }
            const uint64_t fl = bb::calc_flip(eg24.P, eg24.O, sq);
            eg24 = Board{eg24.O ^ fl, eg24.P ^ fl ^ (1ULL << sq)};
            ++ply24;
        }
        CHECK(bb::popcount(~(eg24.P | eg24.O)) == 24);
        uint64_t leg24 = bb::get_moves(eg24.P, eg24.O);
        if (!leg24) {
            eg24 = Board{eg24.O, eg24.P};
            leg24 = bb::get_moves(eg24.P, eg24.O);
        }
        CHECK(leg24 != 0ULL);

        SearchConfig c_eg{};
        c_eg.max_depth = 12;
        c_eg.num_threads = 1;
        c_eg.mpc_enabled = true;
        c_eg.multi_stage_mpc = true;
        c_eg.endgame_ladder = true;
        c_eg.endgame_exact_empties = 22;
        c_eg.endgame_mpc_empties = 28;
        c_eg.remaining_game_ms = 600;
        c_eg.tm_eg_reserve_ms = 300;
        c_eg.eg_wld_23_24_kappa = 3.5f;
        c_eg.cmh_scale = 1.0f;
        int s24 = 0, h24 = 0;
        compute_move_time_budget(600, 24, s24, h24, &c_eg);
        c_eg.soft_time_limit_ms = s24;
        c_eg.time_limit_ms = h24;

        TranspositionTable tt(8);
        SearchEngine<eval::MobilityEval> eng(tt, &mpc, eval::MobilityEval{});
        const auto t0 = std::chrono::steady_clock::now();
        const SearchResult r = eng.search(eg24.P, eg24.O, ply24, c_eg);
        const double dt_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        CHECK(r.best_move >= 0 && r.best_move < 64 && ((leg24 >> r.best_move) & 1ULL));
        CHECK(std::abs(r.score) <= SCORE_MAX);
        CHECK(dt_ms <= static_cast<double>(h24) + 150.0);

        std::printf("[PASS] Phase E43-B Reserve-Split clock (52e=%dms 51e=%dms sim22e=%dms) + 23..24e WLD kappa=3.5 (24e mv=%d in %.1fms/%dms) + CMH (d10 mv=%d nodes=%llu)\n",
                    s52_res, s51_res, sim_rem_at_22, r.best_move, dt_ms, h24, mid_move,
                    static_cast<unsigned long long>(mid_nodes));
    }
}

static void test_phase_e45_midgame_fastpaths_and_kv(const std::vector<XotOpening>& openings) {
    // 1. KV roundtrip for d2_tt_probe (default true, toggle false/true)
    {
        SearchConfig cfg{};
        CHECK(cfg.d2_tt_probe == true);
        double v = -1.0;
        CHECK(get_search_param_kv(cfg, "d2_tt_probe", v) && v == 1.0);
        CHECK(apply_search_param_kv(cfg, "d2_tt_probe", 0.0));
        CHECK(cfg.d2_tt_probe == false);
        CHECK(get_search_param_kv(cfg, "d2_tt_probe", v) && v == 0.0);
        CHECK(apply_search_param_kv(cfg, "d2_tt_probe", 1.0));
        CHECK(cfg.d2_tt_probe == true);
    }

    // 2. Midgame d=8 smoke exercising E45 fast d=4 + skip_pot_mob + inline TT/child lambdas (d2_tt_probe on/off)
    {
        MpcTable mpc;
        CHECK(mpc.load_csv("data/mpc_default.csv"));
        TranspositionTable tt(8);
        SearchEngine<MobilityEval> engine(tt, &mpc, MobilityEval{});
        const Board b = openings.empty() ? Board::initial() : openings[0].board;
        const int ply = openings.empty() ? 0 : openings[0].ply;
        const uint64_t legal = bb::get_moves(b.P, b.O);

        SearchConfig cfg{};
        cfg.max_depth = 8;
        cfg.num_threads = 1;
        cfg.mpc_enabled = true;
        cfg.d2_tt_probe = true;
        const auto r_on = engine.search(b.P, b.O, ply, cfg);
        CHECK(r_on.best_move < 64 && ((legal >> r_on.best_move) & 1ULL) != 0ULL);
        CHECK(std::abs(r_on.score) <= SCORE_MAX);

        tt.clear();
        cfg.d2_tt_probe = false;
        const auto r_off = engine.search(b.P, b.O, ply, cfg);
        CHECK(r_off.best_move < 64 && ((legal >> r_off.best_move) & 1ULL) != 0ULL);
        CHECK(std::abs(r_off.score) <= SCORE_MAX);

        std::printf("[PASS] Phase E45 midgame fastpaths & d2_tt_probe KV (d=8 on: mv=%d sc=%d nodes=%llu | off: mv=%d sc=%d nodes=%llu)\n",
                    static_cast<int>(r_on.best_move), r_on.score, static_cast<unsigned long long>(r_on.nodes),
                    static_cast<int>(r_off.best_move), r_off.score, static_cast<unsigned long long>(r_off.nodes));
    }
}

int main() {
    test_pentanomial_sprt();
    test_nonreg_gate_and_phase4_schedule();
    test_continuous_and_init_fp_cli_smoke();
    const auto openings = test_xot_openings();
    test_mpc_calib_excludes_treestrap(openings);
    test_mpc_calib_v2_excludes_ts_and_fork(openings);
    test_mpc_calib_v2_wrapped_and_treestrap();
    test_mpc_calibrator(openings);
    test_mpc_d16_and_eg_csv_roundtrip(openings);
    test_mpc_two_stage_d12_and_d15_recursive_probe(openings);
    test_endgame_mpc_tt_nonpollution_and_abort(openings);
    test_endgame_mpc_node_reduction(openings);
    test_phase_e2_local_tt_and_egmo();
    test_phase_e2_wld_first_proof(openings);
    test_phase_e2_multi_mpc_and_static_probcut(openings);
    test_phase_e3_dynamic_time_and_forced_move(openings);
    test_phase_e3_edax_equal_time_smoke(openings);
    test_phase_e4_safety_fast_gate_and_lmr(openings);
    test_phase_e5a_d1_nws_and_etc(openings);
    test_phase_e5b_predictive_tm_and_eg_ladder(openings);
    test_phase_e5c_mpc_and_local_tt_smoke(openings);
    test_phase_e6a_eofm_search_smoke(openings);
    test_phase_e6b_calibrate_fastgate_smoke(openings);
    test_phase_e6c_mpc_level_tag_regression(openings);
    test_phase_e7a_eofm_selfplay_dcr_smoke();
    test_phase_e7c_skip_ladder_and_partial_proof(openings);
    test_phase_e16c_sel_eg_nws_and_budget(openings);
    test_phase_e18a_d2_static_mpc_and_parity_lock(openings);
    test_phase_e18b_mid_mo_and_mpc_d3(openings);
    test_phase_e19a_pava_eg_mpc(openings);
    test_phase_e20_p2core_v3_search_smoke(openings);
    test_phase_e21c_param_eg_v2_and_sel_eg(openings);
    test_phase_e22c_spsa_and_params(openings);
    test_e2e_gen0_to_gen1_vs_null(openings);
    test_cand_a_phase2_e2e_promotion(openings);
    test_edax_protocol_smoke(openings);
    test_p0_pre_e23a_regressions(openings);
    test_phase_e23a_clock_and_borrow();
    test_phase_e24_correction_history(openings);
    test_search_tm_mpc_7_bugfixes(openings);
    test_spsa_edax_6_bugfixes(openings);
    test_score_max_immediate_cutoff();
    test_phase_e26_ua_mpc(openings);
    test_phase_e33a_clock_and_26e_ladder(openings);
    test_phase_e34a_lazy_nl_and_28e_ladder(openings);
    test_phase_e34b_clock_30e_and_arena_overrides(openings);
    test_phase_e35a_midgame_fastpaths(openings);
    test_phase_e35b_p2core_v4_and_selfplay_fg_mult(openings);
    test_phase_e37a_sel_eg_wld_first(openings);
    test_phase_e37b_stack_canon_and_cut_asym(openings);
    test_phase_e37c_d3nws_iir_and_multicut(openings);
    test_xot_holdout_300_integrity();
    test_phase_e43b_reserve_clock_and_cmh(openings);
    test_phase_e45_midgame_fastpaths_and_kv(openings);
    std::printf("ALL ARENA / E2E TESTS PASSED.\n");
    return 0;
}
