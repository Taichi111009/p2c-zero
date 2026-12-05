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

    // E0-1: HugePageBuffer alignment / fallback & PRFM bit-exact parity
    {
        HugePageBuffer<int16_t> big(1u << 20); // 2 MiB exact
        assert(big.size() == (1u << 20));
        assert((reinterpret_cast<uintptr_t>(big.data()) & ((2u << 20) - 1u)) == 0u);
#ifdef __linux__
        assert(big.is_hugepage());
#endif
        HugePageBuffer<int16_t> big_copy(big);
        assert(big_copy.size() == big.size());
        HugePageBuffer<int16_t> big_moved(std::move(big_copy));
        assert(big_moved.size() == (1u << 20) && big_copy.empty());

        HugePageBuffer<int16_t> small(1024); // < 2 MiB -> 64B cacheline fallback
        assert((reinterpret_cast<uintptr_t>(small.data()) & 63u) == 0u);
        assert(!small.is_hugepage());
        small.assign(512, 42);
        assert(small.size() == 512 && small[0] == 42 && small[511] == 42);
        small.resize(2048);
        assert(small.size() == 2048 && small[0] == 42 && small[1024] == 0);

        auto w_hp = std::make_shared<FusedNTupleEval::Weights>();
        assert(w_hp->fused.byte_size() >= (2u << 20));
        assert(w_hp->rest.byte_size()  >= (2u << 20));
        assert((reinterpret_cast<uintptr_t>(w_hp->fused.data()) & ((2u << 20) - 1u)) == 0u);
        assert((reinterpret_cast<uintptr_t>(w_hp->rest.data())  & ((2u << 20) - 1u)) == 0u);
        std::printf("[PASS] E0-1 HugePageBuffer 2 MiB align + 64B fallback + move/copy semantics\n");
    }

    // E0-2: PwlCalTable odd symmetry, monotonicity, CSV round-trip, NEON/Scalar & D4xZ2 invariance
    {
        PwlCalTable off_cal{};
        assert(!off_cal.enabled);
        for (int v : {-SCORE_MAX, -1500, -1280, -1, 0, 1, 1280, 1500, SCORE_MAX}) {
            assert(apply_pwl_exact(v, 25, off_cal) == v);
        }

        PwlCalTable cal{};
        cal.enabled = true;
        for (int p = 0; p < 60; ++p) {
            const double s1 = 0.85 + 0.35 * (static_cast<double>(p) / 59.0);
            const double s2 = 0.90 + 0.35 * (static_cast<double>(59 - p) / 59.0);
            cal.m1[static_cast<size_t>(p)] = static_cast<int32_t>(std::lround(s1 * 65536.0));
            cal.m2[static_cast<size_t>(p)] = static_cast<int32_t>(std::lround(s2 * 65536.0));
        }

        for (int ply : {0, 15, 30, 59}) {
            assert(apply_pwl_exact(0, ply, cal) == 0);
            int32_t prev = 0;
            for (int32_t v = 1; v <= SCORE_MAX; ++v) {
                const int32_t fp = apply_pwl_exact(+v, ply, cal);
                const int32_t fn = apply_pwl_exact(-v, ply, cal);
                assert(fn == -fp);
                assert(fp >= prev);
                assert(fp >= 0 && fp <= SCORE_MAX);
                prev = fp;
            }
        }

        const std::string csv_p = "/tmp/p2c_test_pwl.csv";
        assert(cal.save_csv(csv_p));
        PwlCalTable cal2{};
        assert(cal2.load_csv(csv_p));
        std::remove(csv_p.c_str());
        assert(cal2.enabled && cal2.m1 == cal.m1 && cal2.m2 == cal.m2);

        auto w_pwl = std::make_shared<FusedNTupleEval::Weights>();
        w_pwl->randomize(0x9A170001ULL, false);
        FusedNTupleEval ev_raw(w_pwl, true);
        FusedNTupleEval ev_pwl(w_pwl, true);
        ev_pwl.set_pwl(cal2);

        for (size_t i = 0; i < 1000; ++i) {
            const auto& pos = positions[i];
            const EvalOutput er = ev_raw.evaluate_stateless(pos.P, pos.O, pos.ply);
            const EvalOutput ep = ev_pwl.evaluate_stateless(pos.P, pos.O, pos.ply);
            const EvalOutput es = ev_pwl.evaluate_stateless_scalar_ref(pos.P, pos.O, pos.ply);
            const int32_t expected = apply_pwl_exact(er.score, pos.ply, cal2);
            assert(ep.score == expected && ep.sigma == er.sigma);
            assert(es.score == ep.score && es.sigma == ep.sigma);
        }
        test_16_symmetries(ev_pwl, positions, "CandA-FullSDOT+PWL");
        std::printf("[PASS] E0-2 PwlCalTable exact odd-symmetry f(-v)==-f(v), monotonicity & CSV round-trip\n");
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

    // E2-3: Branchless NEON vaddq_u16 / vsubq_u16 incremental update bit-exact test (500 random games)
    {
        auto w_inc = std::make_shared<FusedNTupleEval::Weights>();
        FusedNTupleEval ev(w_inc, true);
        const auto& tbl = FusedNTupleEval::tables();

        uint64_t rng = 0xE23BEEF001ULL;
        auto next_u64 = [&]() -> uint64_t {
            uint64_t z = (rng += 0x9E3779B97F4A7C15ULL);
            z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
            z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
            return z ^ (z >> 31);
        };

        auto check_exact = [&](uint64_t P, uint64_t O) {
            uint16_t exp_idx[FusedNTupleEval::kNumPatterns];
            FusedNTupleEval::compute_indices_rel(P, O, exp_idx);
            const uint16_t* got = ev.raw_indices();
            const uint8_t stm = ev.stm();
            for (int p = 0; p < FusedNTupleEval::kNumPatterns; ++p) {
                const uint16_t ref = stm ? static_cast<uint16_t>(tbl.pats[p].max_idx - exp_idx[p])
                                         : exp_idx[p];
                assert(got[p] == ref);
            }
        };

        uint64_t total_steps = 0;
        for (int g = 0; g < 500; ++g) {
            Board b = Board::initial();
            ev.reset(b.P, b.O);
            check_exact(b.P, b.O);
            int consec_pass = 0;

            while (b.empties() > 0 && consec_pass < 2) {
                uint64_t moves = bb::get_moves(b.P, b.O);
                if (moves == 0ULL) {
                    if (bb::get_moves(b.O, b.P) == 0ULL) break;
                    ev.make_pass();
                    Board bp = apply_pass(b);
                    check_exact(bp.P, bp.O);
                    // Exercise unmake_pass + re-apply make_pass periodically
                    if ((total_steps & 7ULL) == 0ULL) {
                        ev.unmake_pass();
                        check_exact(b.P, b.O);
                        ev.make_pass();
                    }
                    b = bp;
                    ++consec_pass;
                    ++total_steps;
                    continue;
                }
                consec_pass = 0;

                // Periodically probe an alternative move via make_move -> check -> unmake_move
                const int n = bb::popcount(moves);
                if (n >= 2 && (total_steps & 3ULL) == 0ULL) {
                    const int alt_sq = bb::ctz(moves);
                    const uint64_t alt_fl = bb::calc_flip(b.P, b.O, alt_sq);
                    const Board alt_b = apply_move(b, alt_sq, alt_fl);
                    ev.make_move(b.P, b.O, alt_sq, alt_fl);
                    check_exact(alt_b.P, alt_b.O);
                    ev.unmake_move(b.P, b.O, alt_sq, alt_fl);
                    check_exact(b.P, b.O);
                }

                int pick = static_cast<int>(next_u64() % static_cast<uint64_t>(n));
                int sq = MOVE_NONE;
                uint64_t m = moves;
                while (m) {
                    const int s = bb::ctz(m);
                    m &= (m - 1);
                    if (pick-- == 0) { sq = s; break; }
                }
                const uint64_t fl = bb::calc_flip(b.P, b.O, sq);
                ev.make_move(b.P, b.O, sq, fl);
                b = apply_move(b, sq, fl);
                check_exact(b.P, b.O);
                ++total_steps;
            }
        }
        std::printf("[PASS] E2-3 NEON vaddq_u16/vsubq_u16 incremental update (500 games, %llu steps, 64 patterns exact)\n",
                    static_cast<unsigned long long>(total_steps));
    }

    // E1-3B: evaluate_lazy (miss bit-exactness & conservative cuts) + evaluate_stateless_fast == evaluate_fast_score
    {
        auto wf = std::make_shared<FusedNTupleEval::Weights>();
        wf->randomize(0xE13BFA57ULL, false);
        PwlCalTable pwl{};
        pwl.enabled = true;
        for (int p = 0; p < 60; ++p) {
            pwl.m1[static_cast<size_t>(p)] = 65536 + (p % 7) * 512;
            pwl.m2[static_cast<size_t>(p)] = 65536 - (p % 5) * 512;
        }
        FusedNTupleEval ev(wf, true);
        ev.set_pwl(pwl);

        int miss_checked = 0, alpha_cuts = 0, beta_cuts = 0, fast_eq = 0;
        for (size_t i = 0; i < 200u; ++i) {
            const auto& pos = positions[i];
            ev.reset(pos.P, pos.O);
            const EvalOutput full = ev.evaluate(pos.P, pos.O, pos.ply);
            const int16_t f_inc   = ev.evaluate_fast_score(pos.P, pos.O, pos.ply);
            const EvalOutput f_st = ev.evaluate_stateless_fast(pos.P, pos.O, pos.ply);
            assert(f_inc == f_st.score && f_st.sigma == 0);
            ++fast_eq;

            // 1. Wide window -> guaranteed miss, must be bit-exact with evaluate()
            bool lazy_hit = true;
            const EvalOutput miss = ev.evaluate_lazy(pos.P, pos.O, pos.ply, -SCORE_MAX, SCORE_MAX, 384, lazy_hit);
            assert(!lazy_hit);
            assert(miss.score == full.score && miss.sigma == full.sigma);
            ++miss_checked;

            // 2. Alpha cut when alpha >= v_fast + margin
            const int margin = 384;
            if (static_cast<int>(f_inc) + margin <= 7000) {
                const int alpha = static_cast<int>(f_inc) + margin;
                bool hit = false;
                const EvalOutput acut = ev.evaluate_lazy(pos.P, pos.O, pos.ply, alpha, alpha + 1, margin, hit);
                assert(hit);
                assert(acut.score <= alpha);
                assert(acut.score == std::clamp(static_cast<int>(f_inc) + margin, -SCORE_MAX, SCORE_MAX));
                ++alpha_cuts;
            }

            // 3. Beta cut when beta <= v_fast - margin
            if (static_cast<int>(f_inc) - margin >= -7000) {
                const int beta = static_cast<int>(f_inc) - margin;
                bool hit = false;
                const EvalOutput bcut = ev.evaluate_lazy(pos.P, pos.O, pos.ply, beta - 1, beta, margin, hit);
                assert(hit);
                assert(bcut.score >= beta);
                assert(bcut.score == std::clamp(static_cast<int>(f_inc) - margin, -SCORE_MAX, SCORE_MAX));
                ++beta_cuts;
            }
        }
        assert(miss_checked == 200 && alpha_cuts > 150 && beta_cuts > 150 && fast_eq == 200);
        std::printf("[PASS] E1-3B evaluate_lazy (miss=200 bit-exact, alpha_cuts=%d, beta_cuts=%d) & fast_score==stateless_fast\n",
                    alpha_cuts, beta_cuts);
    }

    // E5-A: 100k NEON mob16 parity + 50k eval & depth==1 pre-inverted 0-unmake parity (stm=0/1)
    {
        auto w_e5 = std::make_shared<FusedNTupleEval::Weights>();
        w_e5->randomize(0xE5A00001ULL, false);
        FusedNTupleEval ev_e5(w_e5, true);

        // 1. 100,000 positions: extract_mobility_features_16_neon (with & without mP_known) == scalar
        const size_t n_mob = std::min<size_t>(100000, positions.size());
        for (size_t i = 0; i < n_mob; ++i) {
            const auto& pos = positions[i];
            const uint64_t mP = bb::get_moves(pos.P, pos.O);
            alignas(16) int8_t f_known[16]{};
            alignas(16) int8_t f_auto[16]{};
            alignas(16) int8_t f_ref[16]{};
            extract_mobility_features_16_neon(pos.P, pos.O, f_known, mP);
            extract_mobility_features_16_neon(pos.P, pos.O, f_auto);
            extract_mobility_features_16_scalar(pos.P, pos.O, f_ref);
            for (int k = 0; k < 16; ++k) {
                assert(f_known[k] == f_ref[k]);
                assert(f_auto[k]  == f_ref[k]);
            }
        }

        // 2. 50,000 positions: chunked-PRFM evaluate_with_indices_neon + pre-inverted d1_child/d1_pass (stm=0 & stm=1)
        size_t checked_d1 = 0;
        size_t checked_pass = 0;
        const size_t n_eval = std::min<size_t>(50000, positions.size());
        for (size_t i = 0; i < n_eval; ++i) {
            const auto& pos = positions[i];
            const uint64_t mP = bb::get_moves(pos.P, pos.O);

            // Test both stm==0 and stm==1 by alternating make_pass() on odd indices
            if ((i & 1u) == 0u) {
                ev_e5.reset(pos.P, pos.O);
            } else {
                ev_e5.reset(pos.O, pos.P);
                ev_e5.make_pass();
            }

            const EvalOutput e_base = ev_e5.evaluate(pos.P, pos.O, pos.ply);
            const EvalOutput e_mP   = ev_e5.evaluate_with_moves(pos.P, pos.O, pos.ply, mP);
            const EvalOutput e_ref  = ev_e5.evaluate_scalar_ref(pos.P, pos.O, pos.ply);
            assert(e_base.score == e_ref.score && e_base.sigma == e_ref.sigma);
            assert(e_mP.score   == e_ref.score && e_mP.sigma   == e_ref.sigma);

            FusedNTupleEval::PreInvertedState d1_st{};
            ev_e5.prepare_d1_state(d1_st);

            if (mP != 0ULL) {
                const int sq = bb::ctz(mP);
                const uint64_t fl = bb::calc_flip(pos.P, pos.O, sq);
                const uint64_t cP = pos.O ^ fl;
                const uint64_t cO = pos.P ^ fl ^ (1ULL << sq);
                const int cply = std::min(pos.ply + 1, 59);

                const EvalOutput e_d1 = ev_e5.evaluate_d1_child(
                    d1_st, sq, fl, cP, cO, cply, -SCORE_MAX, SCORE_MAX, 0, false
                );
                const int16_t k14_delta = ev_e5.eval_key14_delta_neon(sq, fl, cply);
                (void)k14_delta;

                const uint8_t saved_stm = ev_e5.stm();
                uint16_t saved_idx[FusedNTupleEval::kNumPatterns];
                std::memcpy(saved_idx, ev_e5.raw_indices(), sizeof(saved_idx));

                ev_e5.make_move(pos.P, pos.O, sq, fl);
                const EvalOutput e_inc = ev_e5.evaluate_scalar_ref(cP, cO, cply);
                ev_e5.unmake_move(pos.P, pos.O, sq, fl);

                assert(e_d1.score == e_inc.score && e_d1.sigma == e_inc.sigma);
                assert(ev_e5.stm() == saved_stm);
                assert(std::memcmp(ev_e5.raw_indices(), saved_idx, sizeof(saved_idx)) == 0);
                ++checked_d1;
            } else {
                const uint64_t opp_m = bb::get_moves(pos.O, pos.P);
                if (opp_m != 0ULL) {
                    const EvalOutput e_pass = ev_e5.evaluate_d1_pass(d1_st, pos.O, pos.P, pos.ply, opp_m);
                    ev_e5.make_pass();
                    const EvalOutput e_ref_p = ev_e5.evaluate_scalar_ref(pos.O, pos.P, pos.ply);
                    ev_e5.unmake_pass();
                    assert(e_pass.score == e_ref_p.score && e_pass.sigma == e_ref_p.sigma);
                    ++checked_pass;
                }
            }
        }
        assert(checked_d1 > 40000);
        std::printf("[PASS] Phase E5-A mob16 (%zu pos) + chunked-PRFM eval & d1 pre-inv 0-unmake (%zu children, %zu passes, stm=0/1 exact)\n",
                    n_mob, checked_d1, checked_pass);
    }

    std::printf("All test_eval CI checks PASSED!\n");
    return 0;
}
