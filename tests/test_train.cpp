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
#include "search/search.hpp"
#include "train/mpc_calibrator.hpp"
#include "train/open_dag.hpp"
#include "train/ring_buffer.hpp"
#include "train/selfplay.hpp"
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
        P2C_CHECK(w->num_stages() == 22 || w->num_stages() == 60);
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
    test_sample32_ring_v2();
    test_dcr_pass_aware_td_lambda();
    test_dcr_selfplay_and_leaf_research_smoke();
    test_sample_pairs_v2();
    test_treestrap_selfplay_smoke();
    test_clean_v3_selfplay();
    test_clean_v4_selfplay();
    test_phase_e19b_clean_v6_tabularasa();
    test_phase_e19c_adamw_4t_determinism();
    test_phase_e20_p2core_v3_trainers();
    test_phase_e22a_p2core_v3_qat_and_stage_shifts();
    test_phase_e25_rgsc_pfsp_treestrap_rcr();
    test_tier1_dag_recent_and_v3_qb_order_1t4t();
    {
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
                tcfg.train_dual_screlu = true;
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
            P2C_CHECK(w_fm->num_stages() == 22);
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
