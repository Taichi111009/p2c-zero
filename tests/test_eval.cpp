#include <cassert>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <string>
#include <vector>

#include "core/bitboard_simd.hpp"
#include "core/board.hpp"
#include "core/types.hpp"
#include "eval/eval_baseline.hpp"
#include "eval/eval_common.hpp"
#include "eval/eval_l2_hybrid.hpp"
#include "eval/eval_ntuple.hpp"

using namespace p2c;
using namespace p2c::eval;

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

struct SamplePos {
    uint64_t P;
    uint64_t O;
    int ply;
};

static std::vector<SamplePos> generate_positions(size_t count, uint64_t seed) {
    std::vector<SamplePos> out;
    out.reserve(count);
    Rng64 rng(seed);
    while (out.size() < count) {
        Board b = Board::initial();
        int ply = 0;
        int consec_pass = 0;
        while (out.size() < count && ply < 60 && consec_pass < 2) {
            if (ply >= 2 || (rng.next() & 3ULL) == 0ULL) {
                out.push_back(SamplePos{b.P, b.O, ply});
            }
            uint64_t m = bb::get_moves(b.P, b.O);
            if (m == 0ULL) {
                b = apply_pass(b);
                ++consec_pass;
            } else {
                consec_pass = 0;
                int cnt = bb::popcount(m);
                int pick = static_cast<int>(rng.next() % static_cast<uint64_t>(cnt));
                for (int k = 0; k < pick; ++k) m &= (m - 1);
                int sq = bb::ctz(m);
                uint64_t fl = bb::calc_flip(b.P, b.O, sq);
                b = apply_move(b, sq, fl);
                ++ply;
            }
        }
    }
    return out;
}

template <typename Eval>
static void test_zero_init_and_concepts(Eval& ev, const char* name) {
    static_assert(std::is_same_v<decltype(ev.make_pass()), void>);
    static_assert(std::is_same_v<decltype(ev.unmake_pass()), void>);
    Board init = Board::initial();
    ev.reset(init.P, init.O);
    EvalOutput eo = ev.evaluate(init.P, init.O, 0);
    assert(eo.score == 0);
    assert(eo.sigma == 0);
    EvalOutput eo_ref = ev.evaluate_scalar_ref(init.P, init.O, 0);
    assert(eo_ref.score == 0 && eo_ref.sigma == 0);
    std::printf("[PASS] %s zero-init -> score=0, sigma=0\n", name);
}

template <typename Eval>
static void test_16_symmetries(Eval& ev, const std::vector<SamplePos>& positions, const char* name) {
    assert(positions.size() >= 1000);
    for (size_t i = 0; i < 1000; ++i) {
        const auto& pos = positions[i];
        const EvalOutput ref = ev.evaluate_stateless(pos.P, pos.O, pos.ply);
        const EvalOutput opp_ref = ev.evaluate_stateless(pos.O, pos.P, pos.ply);

        for (int sym = 0; sym < 8; ++sym) {
            const uint64_t Ps = transform_bb(pos.P, sym);
            const uint64_t Os = transform_bb(pos.O, sym);

            // Z2 bit 0: direct color-to-move perspective (stm = 0)
            ev.reset(Ps, Os);
            const EvalOutput e0 = ev.evaluate(Ps, Os, pos.ply);
            if (e0.score != ref.score || e0.sigma != ref.sigma) {
                std::fprintf(stderr, "FAIL %s D4 sym=%d z2=0 pos=%zu ref=(%d,%u) got=(%d,%u)\n",
                             name, sym, i, ref.score, ref.sigma, e0.score, e0.sigma);
                std::abort();
            }

            // Z2 bit 1:
            // - For incremental absolute-color eval (Cand A): reset swapped & make_pass() -> stm_=1
            // - Verify D4 invariance also on swapped color roles (O_s, P_s) for complete 16-check
            if constexpr (Eval::kIncremental) {
                ev.reset(Os, Ps);
                ev.make_pass();
                const EvalOutput e1 = ev.evaluate(Ps, Os, pos.ply);
                if (e1.score != ref.score || e1.sigma != ref.sigma) {
                    std::fprintf(stderr, "FAIL %s D4xZ2(pass stm=1) sym=%d pos=%zu ref=(%d,%u) got=(%d,%u)\n",
                                 name, sym, i, ref.score, ref.sigma, e1.score, e1.sigma);
                    std::abort();
                }
                ev.unmake_pass();
            } else {
                const EvalOutput e1 = ev.evaluate_stateless(Os, Ps, pos.ply);
                if (e1.score != opp_ref.score || e1.sigma != opp_ref.sigma) {
                    std::fprintf(stderr, "FAIL %s D4(opp) sym=%d pos=%zu ref=(%d,%u) got=(%d,%u)\n",
                                 name, sym, i, opp_ref.score, opp_ref.sigma, e1.score, e1.sigma);
                    std::abort();
                }
            }
        }
    }
    std::printf("[PASS] %s 16 symmetries (D4 x Z2, 1,000 positions = 16,000 checks): 0 error (score & sigma)\n", name);
}

template <typename Eval>
static void test_neon_vs_scalar(Eval& ev, const std::vector<SamplePos>& positions, const char* name) {
    assert(positions.size() >= 100000);
    for (size_t i = 0; i < 100000; ++i) {
        const auto& pos = positions[i];
        ev.reset(pos.P, pos.O);
        const EvalOutput neon_eo   = ev.evaluate(pos.P, pos.O, pos.ply);
        const EvalOutput scalar_eo = ev.evaluate_scalar_ref(pos.P, pos.O, pos.ply);
        if (neon_eo.score != scalar_eo.score || neon_eo.sigma != scalar_eo.sigma) {
            std::fprintf(stderr, "FAIL %s NEON vs Scalar pos=%zu ply=%d neon=(%d,%u) scalar=(%d,%u)\n",
                         name, i, pos.ply, neon_eo.score, neon_eo.sigma, scalar_eo.score, scalar_eo.sigma);
            std::abort();
        }
        assert(neon_eo.score >= -SCORE_MAX && neon_eo.score <= SCORE_MAX);
    }
    std::printf("[PASS] %s NEON SDOT vs scalar ref (100,000 positions): 0 error\n", name);
}

static void verify_inc_tree(FusedNTupleEval& ev, uint64_t P, uint64_t O, int depth, int ply,
                            uint64_t& checked) {
    const EvalOutput inc_eo  = ev.evaluate(P, O, ply);
    const EvalOutput stat_eo = ev.evaluate_stateless(P, O, ply);
    const EvalOutput scal_eo = ev.evaluate_scalar_ref(P, O, ply);
    if (inc_eo.score != stat_eo.score || inc_eo.sigma != stat_eo.sigma ||
        inc_eo.score != scal_eo.score || inc_eo.sigma != scal_eo.sigma) {
        std::fprintf(stderr, "FAIL inc tree mismatch ply=%d stm=%u inc=(%d,%u) stat=(%d,%u) scal=(%d,%u)\n",
                     ply, ev.stm(), inc_eo.score, inc_eo.sigma,
                     stat_eo.score, stat_eo.sigma, scal_eo.score, scal_eo.sigma);
        std::abort();
    }
    ++checked;
    if (depth <= 0) return;

    uint64_t m = bb::get_moves(P, O);
    if (m == 0ULL) {
        if (bb::get_moves(O, P) == 0ULL) return;
        ev.make_pass();
        verify_inc_tree(ev, O, P, depth, ply, checked);
        ev.unmake_pass();
        return;
    }

    int branch = 0;
    while (m && branch < 3) {
        int sq = bb::ctz(m);
        m &= (m - 1);
        uint64_t fl = bb::calc_flip(P, O, sq);
        ev.make_move(P, O, sq, fl);
        verify_inc_tree(ev, O ^ fl, P ^ fl ^ (1ULL << sq), depth - 1, ply + 1, checked);
        ev.unmake_move(P, O, sq, fl);
        ++branch;
    }
}

static void test_candidate_a_incremental(const std::shared_ptr<FusedNTupleEval::Weights>& w,
                                         bool use_nonlinear, const char* name) {
    FusedNTupleEval ev(w, use_nonlinear);
    Rng64 rng(0x123456789ABCDEF0ULL ^ (use_nonlinear ? 1ULL : 0ULL));
    uint64_t checked = 0;

    // 1. 200 full random games from start
    for (int g = 0; g < 200; ++g) {
        Board b = Board::initial();
        ev.reset(b.P, b.O);
        int ply = 0;
        int consec_pass = 0;
        while (ply < 60 && consec_pass < 2) {
            const EvalOutput inc_eo  = ev.evaluate(b.P, b.O, ply);
            const EvalOutput stat_eo = ev.evaluate_stateless(b.P, b.O, ply);
            assert(inc_eo.score == stat_eo.score && inc_eo.sigma == stat_eo.sigma);
            ++checked;

            uint64_t m = bb::get_moves(b.P, b.O);
            if (m == 0ULL) {
                ev.make_pass();
                b = apply_pass(b);
                ++consec_pass;
            } else {
                consec_pass = 0;
                int cnt = bb::popcount(m);
                int pick = static_cast<int>(rng.next() % static_cast<uint64_t>(cnt));
                for (int k = 0; k < pick; ++k) m &= (m - 1);
                int sq = bb::ctz(m);
                uint64_t fl = bb::calc_flip(b.P, b.O, sq);
                ev.make_move(b.P, b.O, sq, fl);
                b = apply_move(b, sq, fl);
                ++ply;
            }
        }
    }

    // 2. Recursive depth=4 search tree with make_move/unmake_move/make_pass/unmake_pass
    auto mid_positions = generate_positions(30, 0xCAFEBABE11ULL);
    for (const auto& pos : mid_positions) {
        ev.reset(pos.P, pos.O);
        verify_inc_tree(ev, pos.P, pos.O, 4, pos.ply, checked);
        // After full unmake unwind, state must equal original
        const EvalOutput after_eo = ev.evaluate(pos.P, pos.O, pos.ply);
        const EvalOutput ref_eo   = ev.evaluate_stateless(pos.P, pos.O, pos.ply);
        assert(after_eo.score == ref_eo.score && after_eo.sigma == ref_eo.sigma);
    }

    // 3. Dedicated forced-pass board from test_core
    uint64_t empties2 = (1ULL << 55) | (1ULL << 63);
    uint64_t O_2 = (1ULL << 61) | (1ULL << 39);
    uint64_t P_2 = (~empties2) ^ O_2;
    ev.reset(P_2, O_2);
    verify_inc_tree(ev, P_2, O_2, 3, 56, checked);

    std::printf("[PASS] %s incremental == stateless (%llu nodes across 200 games + trees + passes): 0 error\n",
                name, static_cast<unsigned long long>(checked));
}

template <typename Eval>
static void test_extreme_weights(Eval& ev, const std::vector<SamplePos>& positions, const char* name) {
    assert(positions.size() >= 1000);
    for (size_t i = 0; i < 1000; ++i) {
        const auto& pos = positions[i];
        ev.reset(pos.P, pos.O);
        const EvalOutput ne = ev.evaluate(pos.P, pos.O, pos.ply);
        const EvalOutput sc = ev.evaluate_scalar_ref(pos.P, pos.O, pos.ply);
        assert(ne.score == sc.score && ne.sigma == sc.sigma);
        assert(ne.score >= -SCORE_MAX && ne.score <= SCORE_MAX);
        assert(ne.sigma <= 4096);
    }
    std::printf("[PASS] %s extreme saturated weights (1,000 positions): no overflow/UB, range OK\n", name);
}

} // namespace

int main() {
    // Verify Candidate A pattern state breakdown invariants
    static_assert(FusedNTupleEval::kNumTypes == 16);
    static_assert(FusedNTupleEval::kNumPatterns == 64);
    static_assert(FusedNTupleEval::kKey14States == 91854);
    static_assert(FusedNTupleEval::kCenter10States == 19683);
    static_assert(FusedNTupleEval::kFusedStates == 111537);
    static_assert(FusedNTupleEval::kRest40States == 298485);
    static_assert(FusedNTupleEval::kTotalStates == 410022);

    // Verify Candidate B < 512 KiB Private L2 budget
    std::printf("Info: Candidate A Weights = %.2f MiB (Fused=%.2f MiB, Rest=%.2f MiB, Head=%.2f KiB)\n",
                static_cast<double>(sizeof(FusedNTupleEval::DenseHead)
                    + FusedNTupleEval::kNumEo16Blocks * FusedNTupleEval::kFusedStates * sizeof(FusedNTupleEval::FusedEntry16)
                    + FusedNTupleEval::kNumPlies * FusedNTupleEval::kRest40States * sizeof(int16_t)) / (1024.0 * 1024.0),
                static_cast<double>(FusedNTupleEval::kNumEo16Blocks * FusedNTupleEval::kFusedStates * sizeof(FusedNTupleEval::FusedEntry16)) / (1024.0 * 1024.0),
                static_cast<double>(FusedNTupleEval::kNumPlies * FusedNTupleEval::kRest40States * sizeof(int16_t)) / (1024.0 * 1024.0),
                static_cast<double>(sizeof(FusedNTupleEval::DenseHead)) / 1024.0);
    std::printf("Info: Candidate B (32->8)  Weights = %zu B (%.2f KiB)\n",
                L2HybridEval<8>::Weights::memory_bytes(),
                static_cast<double>(L2HybridEval<8>::Weights::memory_bytes()) / 1024.0);
    std::printf("Info: Candidate B (32->16) Weights = %zu B (%.2f KiB)\n",
                L2HybridEval<16>::Weights::memory_bytes(),
                static_cast<double>(L2HybridEval<16>::Weights::memory_bytes()) / 1024.0);
    assert(L2HybridEval<8>::Weights::memory_bytes()  < 512u * 1024u);
    assert(L2HybridEval<16>::Weights::memory_bytes() < 512u * 1024u);

    const auto positions = generate_positions(100000, 0xE7A12026ULL);

    // Zero-init checks
    {
        FusedNTupleEval ca_lin(nullptr, false);
        FusedNTupleEval ca_full(nullptr, true);
        L2HybridEval<8> cb8;
        L2HybridEval<16> cb16;
        test_zero_init_and_concepts(ca_lin,  "CandA-Linear");
        test_zero_init_and_concepts(ca_full, "CandA-FullSDOT");
        test_zero_init_and_concepts(cb8,     "CandB-32to8");
        test_zero_init_and_concepts(cb16,    "CandB-32to16");
    }

    // Randomized weights tests (Cand A)
    {
        auto w_a = std::make_shared<FusedNTupleEval::Weights>();
        w_a->randomize(0xCA11DA7AULL, false);

        FusedNTupleEval ca_lin(w_a, false);
        FusedNTupleEval ca_full(w_a, true);

        test_16_symmetries(ca_lin,  positions, "CandA-Linear");
        test_16_symmetries(ca_full, positions, "CandA-FullSDOT");
        test_neon_vs_scalar(ca_lin,  positions, "CandA-Linear");
        test_neon_vs_scalar(ca_full, positions, "CandA-FullSDOT");
        test_candidate_a_incremental(w_a, false, "CandA-Linear");
        test_candidate_a_incremental(w_a, true,  "CandA-FullSDOT");

        // .p2z round-trip check
        const std::string p2z_a = "/tmp/p2c_test_cand_a.p2z";
        assert(w_a->save_p2z(p2z_a, true));
        auto w_a2 = std::make_shared<FusedNTupleEval::Weights>();
        bool nonlin_loaded = false;
        assert(w_a2->load_p2z(p2z_a, &nonlin_loaded));
        std::remove(p2z_a.c_str());
        assert(nonlin_loaded == true);
        FusedNTupleEval ca_loaded(w_a2, true);
        for (int i = 0; i < 100; ++i) {
            auto e1 = ca_full.evaluate_stateless(positions[i].P, positions[i].O, positions[i].ply);
            auto e2 = ca_loaded.evaluate_stateless(positions[i].P, positions[i].O, positions[i].ply);
            assert(e1.score == e2.score && e1.sigma == e2.sigma);
        }
        std::printf("[PASS] CandA .p2z save/load round-trip (FNV-1a verified)\n");

        // Extreme saturated weights check
        w_a->randomize(0xE97E3EULL, true);
        FusedNTupleEval ca_lin_ext(w_a, false);
        FusedNTupleEval ca_full_ext(w_a, true);
        test_extreme_weights(ca_lin_ext,  positions, "CandA-Linear");
        test_extreme_weights(ca_full_ext, positions, "CandA-FullSDOT");
    }

    // Randomized weights tests (Cand B 32->8 and 32->16)
    {
        auto w_b8 = std::make_shared<L2HybridEval<8>::Weights>();
        w_b8->randomize(0xCB080808ULL, false);
        L2HybridEval<8> cb8(w_b8);
        test_16_symmetries(cb8,  positions, "CandB-32to8");
        test_neon_vs_scalar(cb8, positions, "CandB-32to8");

        const std::string p2z_b8 = "/tmp/p2c_test_cand_b8.p2z";
        assert(w_b8->save_p2z(p2z_b8));
        auto w_b8_2 = std::make_shared<L2HybridEval<8>::Weights>();
        assert(w_b8_2->load_p2z(p2z_b8));
        std::remove(p2z_b8.c_str());
        L2HybridEval<8> cb8_loaded(w_b8_2);
        for (int i = 0; i < 100; ++i) {
            auto e1 = cb8.evaluate(positions[i].P, positions[i].O, positions[i].ply);
            auto e2 = cb8_loaded.evaluate(positions[i].P, positions[i].O, positions[i].ply);
            assert(e1.score == e2.score && e1.sigma == e2.sigma);
        }
        std::printf("[PASS] CandB-32to8 .p2z save/load round-trip (FNV-1a verified)\n");

        w_b8->randomize(0xE97E3E08ULL, true);
        test_extreme_weights(cb8, positions, "CandB-32to8");
    }

    {
        auto w_b16 = std::make_shared<L2HybridEval<16>::Weights>();
        w_b16->randomize(0xCB161616ULL, false);
        L2HybridEval<16> cb16(w_b16);
        test_16_symmetries(cb16,  positions, "CandB-32to16");
        test_neon_vs_scalar(cb16, positions, "CandB-32to16");

        const std::string p2z_b16 = "/tmp/p2c_test_cand_b16.p2z";
        assert(w_b16->save_p2z(p2z_b16));
        auto w_b16_2 = std::make_shared<L2HybridEval<16>::Weights>();
        assert(w_b16_2->load_p2z(p2z_b16));
        std::remove(p2z_b16.c_str());
        L2HybridEval<16> cb16_loaded(w_b16_2);
        for (int i = 0; i < 100; ++i) {
            auto e1 = cb16.evaluate(positions[i].P, positions[i].O, positions[i].ply);
            auto e2 = cb16_loaded.evaluate(positions[i].P, positions[i].O, positions[i].ply);
            assert(e1.score == e2.score && e1.sigma == e2.sigma);
        }
        std::printf("[PASS] CandB-32to16 .p2z save/load round-trip (FNV-1a verified)\n");

        w_b16->randomize(0xE97E3E16ULL, true);
        test_extreme_weights(cb16, positions, "CandB-32to16");
    }

    std::printf("All test_eval CI checks PASSED!\n");
    return 0;
}
