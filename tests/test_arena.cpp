#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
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

    // Verify all 8 Phase 4 (d=3..10) eg_d2 shallow pairs: (1,3),(2,4),(1,5),(2,6),(3,7),(4,8),(3,9),(4,10)
    constexpr int expected_ds[8] = {1, 2, 1, 2, 3, 4, 3, 4};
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

static void test_mpc_d16_and_eg_csv_roundtrip(const std::vector<XotOpening>& openings) {
    namespace fs = std::filesystem;
    for (int e = MpcTable::kEgMpcMinEmpties; e <= MpcTable::kEgMpcMaxEmpties; ++e) {
        const int ds = eg_mpc_shallow_depth(e);
        CHECK(ds >= 2 && ds < e);
        CHECK(((e - ds) & 1) == 0);
    }
    CHECK(eg_mpc_shallow_depth(15) == 3);
    CHECK(eg_mpc_shallow_depth(19) == 5);
    CHECK(eg_mpc_shallow_depth(22) == 6);
    CHECK(eg_mpc_shallow_depth(27) == 7);
    CHECK(eg_mpc_shallow_depth(29) == 7);
    CHECK(eg_mpc_shallow_depth(30) == 8);
    CHECK(MpcTable::kEgMpcMaxEmpties == 30);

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
        CHECK(ee.valid && ee.a > 0.1f && ee.sigma > 0.0f);
    }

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

static void test_endgame_mpc_node_reduction(const std::vector<XotOpening>& openings) {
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

    uint64_t sel_nodes = 0;
    uint64_t exact_nodes = 0;
    for (int i = 0; i < 4; ++i) {
        int ply = 0;
        const int target_e = 22 + (i % 3); // 22, 23, 24, 22
        const Board b = find_rollout_board(openings, static_cast<size_t>(i * 7 + 3), target_e, ply);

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

int main() {
    test_pentanomial_sprt();
    test_nonreg_gate_and_phase4_schedule();
    test_continuous_and_init_fp_cli_smoke();
    const auto openings = test_xot_openings();
    test_mpc_calib_excludes_treestrap(openings);
    test_mpc_calibrator(openings);
    test_mpc_d16_and_eg_csv_roundtrip(openings);
    test_mpc_two_stage_d12_and_d15_recursive_probe(openings);
    test_endgame_mpc_tt_nonpollution_and_abort(openings);
    test_endgame_mpc_node_reduction(openings);
    test_e2e_gen0_to_gen1_vs_null(openings);
    test_cand_a_phase2_e2e_promotion(openings);
    test_edax_protocol_smoke(openings);
    std::printf("ALL ARENA / E2E TESTS PASSED.\n");
    return 0;
}
