#include <random>
#include "test_common.hpp"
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
#include "eval/eval_common.hpp"
#include "eval/endgame_mo.hpp"
#include "eval/midgame_mo.hpp"
#include "eval/eval_eofm.hpp"
#include "eval/eval_p2core.hpp"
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
    P2C_CHECK(eo.score == 0);
    P2C_CHECK(eo.sigma == 0);
    EvalOutput eo_ref = ev.evaluate_scalar_ref(init.P, init.O, 0);
    P2C_CHECK(eo_ref.score == 0 && eo_ref.sigma == 0);
    std::printf("[PASS] %s zero-init -> score=0, sigma=0\n", name);
}

template <typename Eval>
static void test_16_symmetries(Eval& ev, const std::vector<SamplePos>& positions, const char* name) {
    P2C_CHECK(positions.size() >= 1000);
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
    P2C_CHECK(positions.size() >= 100000);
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
        P2C_CHECK(neon_eo.score >= -SCORE_MAX && neon_eo.score <= SCORE_MAX);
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
            P2C_CHECK(inc_eo.score == stat_eo.score && inc_eo.sigma == stat_eo.sigma);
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
        P2C_CHECK(after_eo.score == ref_eo.score && after_eo.sigma == ref_eo.sigma);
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
    P2C_CHECK(positions.size() >= 1000);
    for (size_t i = 0; i < 1000; ++i) {
        const auto& pos = positions[i];
        ev.reset(pos.P, pos.O);
        const EvalOutput ne = ev.evaluate(pos.P, pos.O, pos.ply);
        const EvalOutput sc = ev.evaluate_scalar_ref(pos.P, pos.O, pos.ply);
        P2C_CHECK(ne.score == sc.score && ne.sigma == sc.sigma);
        P2C_CHECK(ne.score >= -SCORE_MAX && ne.score <= SCORE_MAX);
        P2C_CHECK(ne.sigma <= 4096);
    }
    std::printf("[PASS] %s extreme saturated weights (1,000 positions): no overflow/UB, range OK\n", name);
}

static void test_eofm_all(const std::vector<SamplePos>& positions) {
    // Compile-time checks: size, concept traits, 22-stage schedule, 164025 / 180063 counts
    static_assert(sizeof(EoFmEval::FmEntry16_EO12_Sigma) == 16);
    static_assert(sizeof(EoFmEval::EoFmHeader) == 64);
    static_assert(EoFmEval::kIncremental);
    static_assert(EoFmEval::kHasSigma);
    static_assert(EoFmEval::kHasFastGate);
    static_assert(EoFmEval::kHasRegDiff);
    static_assert(EoFmEval::kHasCascadeFastGate);
    static_assert(EoFmEval::kHasMoDelta);
    static_assert(PLY_TO_STAGE[0] == 0 && PLY_TO_STAGE[1] == 1);
    static_assert(PLY_TO_STAGE[34] == 10 && PLY_TO_STAGE[35] == 11);
    static_assert(PLY_TO_STAGE[36] == 12 && PLY_TO_STAGE[37] == 13);
    static_assert(PLY_TO_STAGE[38] == 14 && PLY_TO_STAGE[39] == 15);
    static_assert(PLY_TO_STAGE[58] == 20 && PLY_TO_STAGE[59] == 21);

    // 0. Check 8x resolution SQRT_LUT (2048 units/disc^2)
    {
        const auto& lut = eofm_sqrt_lut();
        P2C_CHECK(lut[0] == 0);
        P2C_CHECK(lut[8] == 128);
        P2C_CHECK(lut[32] == 256);
        P2C_CHECK(lut[255] == 723);
    }

    // 1. Zero-init -> score=0, sigma=0
    {
        EoFmEval ev_z;
        test_zero_init_and_concepts(ev_z, "EoFmEval(50)");
        for (size_t i = 0; i < 50; ++i) {
            const auto& pos = positions[i];
            const EvalOutput eo = ev_z.evaluate_stateless(pos.P, pos.O, pos.ply);
            P2C_CHECK(eo.score == 0 && eo.sigma == 0);
        }
    }

    // 2. Random symmetrized weights: 16 symmetries (D4 x Z2 color inversion + stm=1) & 100k NEON vs scalar
    auto w = std::make_shared<EoFmEval::Weights>();
    w->randomize(0xE0F50050A1B2C3D4ULL, false);
    EoFmEval ev(w);
    std::printf("[INFO] EoFmEval weights footprint: %.2f MiB (%d stages, S1=%d, S2=%d)\n",
                static_cast<double>(ev.footprint_bytes()) / (1024.0 * 1024.0),
                EoFmEval::kNumStages, EoFmEval::kS1States, EoFmEval::kS2States);

    test_16_symmetries(ev, positions, "EoFmEval(50)");
    bool any_nonzero_tempo_diff = false;
    for (size_t i = 0; i < 1000; ++i) {
        const auto& pos = positions[i];
        const EvalOutput fwd = ev.evaluate_stateless(pos.P, pos.O, pos.ply);
        for (int sym = 0; sym < 8; ++sym) {
            const uint64_t Ps = transform_bb(pos.P, sym);
            const uint64_t Os = transform_bb(pos.O, sym);
            const EvalOutput flip = ev.evaluate_stateless(Os, Ps, pos.ply);
            P2C_CHECK(flip.sigma == fwd.sigma);
            if (flip.score != -fwd.score) any_nonzero_tempo_diff = true;
        }
    }
    P2C_CHECK(any_nonzero_tempo_diff);
    std::printf("[PASS] EoFmEval(50) D4 x Z2 symmetry (stm=0/1 exact, sigma(O,P)==sigma(P,O) exact, free tempo enabled)\n");

    test_neon_vs_scalar(ev, positions, "EoFmEval(50)");

    // 3. Incremental make_move / unmake_move / make_pass == stateless (200 games + depth=4 trees + pass)
    {
        auto verify_eofm_tree = [&](auto&& self, uint64_t P, uint64_t O, int depth, int ply, uint64_t& checked) -> void {
            const EvalOutput inc_eo  = ev.evaluate(P, O, ply);
            const EvalOutput stat_eo = ev.evaluate_stateless(P, O, ply);
            const EvalOutput scal_eo = ev.evaluate_scalar_ref(P, O, ply);
            P2C_CHECK(inc_eo.score == stat_eo.score && inc_eo.sigma == stat_eo.sigma);
            P2C_CHECK(inc_eo.score == scal_eo.score && inc_eo.sigma == scal_eo.sigma);
            ++checked;
            if (depth <= 0) return;

            uint64_t m = bb::get_moves(P, O);
            if (m == 0ULL) {
                if (bb::get_moves(O, P) == 0ULL) return;
                ev.make_pass();
                self(self, O, P, depth, ply, checked);
                ev.unmake_pass();
                return;
            }
            int branch = 0;
            while (m && branch < 3) {
                const int sq = bb::ctz(m);
                m &= (m - 1);
                const uint64_t fl = bb::calc_flip(P, O, sq);
                ev.make_move(P, O, sq, fl);
                self(self, O ^ fl, P ^ fl ^ (1ULL << sq), depth - 1, ply + 1, checked);
                ev.unmake_move(P, O, sq, fl);
                ++branch;
            }
        };

        Rng64 rng(0xE0F512345678ULL);
        uint64_t checked = 0;
        for (int g = 0; g < 200; ++g) {
            Board b = Board::initial();
            ev.reset(b.P, b.O);
            int ply = 0, consec_pass = 0;
            while (ply < 60 && consec_pass < 2) {
                const EvalOutput inc_eo  = ev.evaluate(b.P, b.O, ply);
                const EvalOutput stat_eo = ev.evaluate_stateless(b.P, b.O, ply);
                P2C_CHECK(inc_eo.score == stat_eo.score && inc_eo.sigma == stat_eo.sigma);
                ++checked;

                uint64_t m = bb::get_moves(b.P, b.O);
                if (m == 0ULL) {
                    ev.make_pass();
                    b = apply_pass(b);
                    ++consec_pass;
                } else {
                    consec_pass = 0;
                    int pick = static_cast<int>(rng.next() % static_cast<uint64_t>(bb::popcount(m)));
                    for (int k = 0; k < pick; ++k) m &= (m - 1);
                    const int sq = bb::ctz(m);
                    const uint64_t fl = bb::calc_flip(b.P, b.O, sq);
                    ev.make_move(b.P, b.O, sq, fl);
                    b = apply_move(b, sq, fl);
                    ++ply;
                }
            }
        }

        auto mid_pos = generate_positions(30, 0xE0F5CAFE11ULL);
        for (const auto& pos : mid_pos) {
            ev.reset(pos.P, pos.O);
            verify_eofm_tree(verify_eofm_tree, pos.P, pos.O, 4, pos.ply, checked);
            const EvalOutput after_eo = ev.evaluate(pos.P, pos.O, pos.ply);
            const EvalOutput ref_eo   = ev.evaluate_stateless(pos.P, pos.O, pos.ply);
            P2C_CHECK(after_eo.score == ref_eo.score && after_eo.sigma == ref_eo.sigma);
        }
        std::printf("[PASS] EoFmEval(50) incremental == stateless (%llu nodes across 200 games + trees + passes): 0 error\n",
                    static_cast<unsigned long long>(checked));
    }

    // 4. 50,000 pos: 7Q prepare_d1_state + evaluate_d1_child (stm=0/1, FG OFF/ON) & eval_mo_delta_neon
    {
        auto eval_linear50_scalar_ref = [&](uint64_t P, uint64_t O, int ply) -> int16_t {
            alignas(16) uint16_t lidx[EoFmEval::kPaddedLanes]{};
            EoFmEval::compute_indices_rel(P, O, lidx);
            const auto& tbl = EoFmEval::tables();
            const int st = EoFmEval::stage_for_ply(ply);
            const auto& tab = w->stages[static_cast<size_t>(st)];
            int32_t lin_q4 = tab.linear_bias;
            for (int p = 0; p < EoFmEval::kNumS1Inst; ++p) {
                const uint32_t off = tbl.pats[static_cast<size_t>(p)].table_offset + lidx[p];
                lin_q4 += static_cast<int32_t>(tab.s1[off].w_tilde);
            }
            for (int p = EoFmEval::kNumS1Inst; p < EoFmEval::kNumPatterns; ++p) {
                const uint32_t off = tbl.pats[static_cast<size_t>(p)].table_offset + lidx[p];
                lin_q4 += static_cast<int32_t>(tab.s2[off]);
            }
            return clamp_score_i64(sym_div_pow2_64<4>(static_cast<int64_t>(lin_q4)));
        };

        size_t checked_d1 = 0;
        const size_t n_eval = std::min<size_t>(50000, positions.size());
        for (size_t i = 0; i < n_eval; ++i) {
            const auto& pos = positions[i];
            const uint64_t mP = bb::get_moves(pos.P, pos.O);
            if ((i & 1u) == 0u) {
                ev.reset(pos.P, pos.O);
            } else {
                ev.reset(pos.O, pos.P);
                ev.make_pass();
            }
            const EvalOutput e_base = ev.evaluate_with_moves(pos.P, pos.O, pos.ply, mP);
            const EvalOutput e_ref  = ev.evaluate_scalar_ref(pos.P, pos.O, pos.ply, mP);
            P2C_CHECK(e_base.score == e_ref.score && e_base.sigma == e_ref.sigma);

            if (mP != 0ULL) {
                EoFmEval::PreInvertedState d1_st{};
                ev.prepare_d1_state(d1_st);
                const int sq = bb::ctz(mP);
                const uint64_t fl = bb::calc_flip(pos.P, pos.O, sq);
                const uint64_t cP = pos.O ^ fl;
                const uint64_t cO = pos.P ^ fl ^ (1ULL << sq);
                const uint64_t c_moves = bb::get_moves(cP, cO);
                const int cply = std::min(pos.ply + 1, 59);

                const EvalOutput d1_full = ev.evaluate_d1_child(
                    d1_st, sq, fl, cP, cO, cply, -SCORE_MAX, SCORE_MAX, 0, false, c_moves
                );
                const EvalOutput st_full = ev.evaluate_stateless(cP, cO, cply);
                P2C_CHECK(d1_full.score == st_full.score && d1_full.sigma == st_full.sigma);

                const int alpha = static_cast<int>(st_full.score) - 512;
                const int fg_mode = static_cast<int>(i & 1u);
                const EvalOutput d1_fg = ev.evaluate_d1_child(
                    d1_st, sq, fl, cP, cO, cply, alpha, alpha + 1, fg_mode, true, c_moves
                );
                ev.make_move(pos.P, pos.O, sq, fl);
                bool hit_ref = false;
                const EvalOutput cas_ref = ev.evaluate_cascade_lazy(
                    cP, cO, cply, c_moves, alpha, alpha + 1, fg_mode, hit_ref
                );
                ev.unmake_move(pos.P, pos.O, sq, fl);
                P2C_CHECK(d1_fg.score == cas_ref.score && d1_fg.sigma == cas_ref.sigma);

                const int16_t mo_sc  = ev.eval_mo_delta_neon(d1_st, sq, fl, cply);
                const int16_t mo_ref = eval_linear50_scalar_ref(cP, cO, cply);
                P2C_CHECK(mo_sc == mo_ref);
                if ((checked_d1 & 63u) == 0u) {
                    const EvalOutput fast_eo = ev.evaluate_stateless_fast(cP, cO, cply);
                    int16_t y_s1 = 0, y_g2 = 0, y_full = 0;
                    uint16_t sig_q = 0;
                    ev.make_move(pos.P, pos.O, sq, fl);
                    ev.evaluate_components(cP, cO, cply, c_moves, y_s1, y_g2, y_full, sig_q);
                    ev.unmake_move(pos.P, pos.O, sq, fl);
                    P2C_CHECK(fast_eo.score == y_s1 && fast_eo.sigma == sig_q);
                }
                ++checked_d1;
            }
        }
        P2C_CHECK(checked_d1 > 40000);
        std::printf("[PASS] EoFmEval(50) 7Q d1_child (FG OFF/ON, stm=0/1) & eval_mo_delta_neon (%zu children): 0 error\n",
                    checked_d1);
    }

    // 5. 2-stage Cascade FastGate verification (Gate 1 hit, Gate 2 hit, Stage 3 miss, empties<=20 bypass, MPC_PROBE stricter)
    {
        EoFmEval::FastGateParams fgp;
        for (int st = 0; st < EoFmEval::kNumStages; ++st) {
            fgp.params[static_cast<size_t>(st)][0] = EoFmEval::StageGateParams{256, 256, 128, 128}; // NORMAL_NW
            fgp.params[static_cast<size_t>(st)][1] = EoFmEval::StageGateParams{768, 768, 640, 640}; // MPC_PROBE
        }
        EoFmEval ev_fg(w, fgp);

        int g1_alpha = 0, g1_beta = 0, g2_alpha = 0, g2_beta = 0, s3_miss = 0, emp20_bypass = 0, probe_stricter = 0;
        for (size_t i = 0; i < 600; ++i) {
            const auto& pos = positions[i];
            const int empties = 64 - bb::popcount(pos.P | pos.O);
            ev_fg.reset(pos.P, pos.O);
            const EvalOutput full = ev_fg.evaluate(pos.P, pos.O, pos.ply);

            // Wide non-NWS window never activates FastGate
            bool hit = true;
            uint8_t stage_hit = 0;
            const EvalOutput non_nws = ev_fg.evaluate_cascade_lazy(
                pos.P, pos.O, pos.ply, ~0ULL, -SCORE_MAX, SCORE_MAX, 0, hit, &stage_hit
            );
            P2C_CHECK(!hit && stage_hit == 3u);
            P2C_CHECK(non_nws.score == full.score && non_nws.sigma == full.sigma);

            // Narrow impossible high/low windows probe Gate 1 (empties > 20) vs full Stage-3 bypass (empties <= 20!)
            const int hi_a = 6500;
            bool h_hi = false;
            uint8_t st_hi = 0;
            const EvalOutput r_hi = ev_fg.evaluate_cascade_lazy(
                pos.P, pos.O, pos.ply, ~0ULL, hi_a, hi_a + 1, 0, h_hi, &st_hi
            );
            if (empties <= 20) {
                P2C_CHECK(!h_hi && st_hi == 3u && r_hi.score == full.score && r_hi.sigma == full.sigma);
                ++emp20_bypass;
            } else {
                P2C_CHECK(h_hi && r_hi.score == hi_a);
                if (st_hi == 1u) ++g1_alpha;
            }

            const int lo_a = -6501;
            bool h_lo = false;
            uint8_t st_lo = 0;
            const EvalOutput r_lo = ev_fg.evaluate_cascade_lazy(
                pos.P, pos.O, pos.ply, ~0ULL, lo_a, lo_a + 1, 0, h_lo, &st_lo
            );
            if (empties <= 20) {
                P2C_CHECK(!h_lo && st_lo == 3u && r_lo.score == full.score && r_lo.sigma == full.sigma);
            } else {
                P2C_CHECK(h_lo && r_lo.score == lo_a + 1);
                if (st_lo == 1u) ++g1_beta;
            }

            // Search for windows hitting Gate 2 & Stage 3 miss & MPC_PROBE stricter divergence
            const int center = static_cast<int>(full.score);
            for (int delta = -2048; delta <= 2048; delta += 64) {
                const int a = std::clamp(center + delta, -7000, 7000);
                bool h0 = false, h1 = false, hs = false;
                uint8_t st0 = 0, st1 = 0, sts = 0;
                const EvalOutput c0 = ev_fg.evaluate_cascade_lazy(pos.P, pos.O, pos.ply, ~0ULL, a, a + 1, 0, h0, &st0);
                const EvalOutput c1 = ev_fg.evaluate_cascade_lazy(pos.P, pos.O, pos.ply, ~0ULL, a, a + 1, 1, h1, &st1);
                const EvalOutput cs = ev_fg.evaluate_cascade_scalar_ref(pos.P, pos.O, pos.ply, ~0ULL, a, a + 1, 0, hs, &sts);
                P2C_CHECK(c1.sigma == full.sigma);
                P2C_CHECK(h0 == hs && st0 == sts && c0.score == cs.score && c0.sigma == cs.sigma);
                if (h0 && st0 == 2u && c0.score == a)     ++g2_alpha;
                if (h0 && st0 == 2u && c0.score == a + 1) ++g2_beta;
                if (!h0 && st0 == 3u) {
                    P2C_CHECK(c0.score == full.score && c0.sigma == full.sigma);
                    ++s3_miss;
                }
                if (h0 && !h1) ++probe_stricter;
            }
        }
        P2C_CHECK(g1_alpha > 0 && g1_beta > 0 && g2_alpha > 0 && g2_beta > 0 &&
               s3_miss > 0 && emp20_bypass > 0 && probe_stricter > 0);
        std::printf("[PASS] EoFmEval(50) 2-stage Cascade FastGate (G1=%d/%d, G2=%d/%d, S3_miss=%d, emp<=20_bypass=%d, mpc_probe_stricter=%d)\n",
                    g1_alpha, g1_beta, g2_alpha, g2_beta, s3_miss, emp20_bypass, probe_stricter);

        // CSV round-trip
        const std::string fg_csv = "/tmp/p2c_test_eofm_fg.csv";
        P2C_CHECK(fgp.save_csv(fg_csv));
        EoFmEval::FastGateParams fgp2;
        P2C_CHECK(fgp2.load_csv(fg_csv));
        P2C_CHECK(fgp == fgp2);
        std::remove(fg_csv.c_str());
    }

    // 6. .p2z FNV-1a round-trip + corruption check
    {
        const std::string p2z_path = "/tmp/p2c_test_eofm_50.p2z";
        P2C_CHECK(w->save_p2z(p2z_path));
        auto w2 = std::make_shared<EoFmEval::Weights>();
        P2C_CHECK(w2->load_p2z(p2z_path));
        EoFmEval ev2(w2);
        for (size_t i = 0; i < 500; ++i) {
            const auto& pos = positions[i];
            const EvalOutput a = ev.evaluate_stateless(pos.P, pos.O, pos.ply);
            const EvalOutput b = ev2.evaluate_stateless(pos.P, pos.O, pos.ply);
            P2C_CHECK(a.score == b.score && a.sigma == b.sigma);
        }

        // Flip one byte in payload -> FNV-1a must reject
        {
            std::fstream fs(p2z_path, std::ios::in | std::ios::out | std::ios::binary);
            P2C_CHECK(fs.good());
            fs.seekg(128, std::ios::beg);
            char byte_val = 0;
            fs.read(&byte_val, 1);
            byte_val ^= 0x5A;
            fs.seekp(128, std::ios::beg);
            fs.write(&byte_val, 1);
        }
        auto w_bad = std::make_shared<EoFmEval::Weights>();
        P2C_CHECK(!w_bad->load_p2z(p2z_path));
        std::remove(p2z_path.c_str());
        std::printf("[PASS] EoFmEval(50) .p2z FNV-1a round-trip & corruption rejection\n");
    }

    // 7. Extreme saturated weights (1,000 positions): no overflow/UB, NEON == scalar, 16-symmetry exact
    {
        auto w_ext = std::make_shared<EoFmEval::Weights>();
        w_ext->randomize(0xEEEEEEEE50505050ULL, true);
        EoFmEval ev_ext(w_ext);
        for (size_t i = 0; i < 1000; ++i) {
            const auto& pos = positions[i];
            ev_ext.reset(pos.P, pos.O);
            const EvalOutput eo = ev_ext.evaluate(pos.P, pos.O, pos.ply);
            const EvalOutput sr = ev_ext.evaluate_scalar_ref(pos.P, pos.O, pos.ply);
            const EvalOutput op = ev_ext.evaluate_stateless(pos.O, pos.P, pos.ply);
            P2C_CHECK(eo.score == sr.score && eo.sigma == sr.sigma);
            P2C_CHECK(eo.score >= -SCORE_MAX && eo.score <= SCORE_MAX);
            P2C_CHECK(eo.sigma <= eofm_sqrt_lut()[255]);
            P2C_CHECK(op.sigma == eo.sigma);
        }
        std::printf("[PASS] EoFmEval(50) extreme saturated weights (1,000 pos): 0 overflow / 0 UB / bit-exact\n");
    }
}

void test_egmo_v2(const std::vector<SamplePos>& positions) {
    static_assert(EndgameMoEval::kV2NumTypes == 6);
    static_assert(EndgameMoEval::kV2NumPatterns == 22);
    static_assert(EndgameMoEval::kV2NumStates == 104976);
    static_assert(EndgameMoEval::kV2NumStages == 4);

    EndgameMoEval mo;
    mo.init_v2();
    P2C_CHECK(mo.is_v2());
    P2C_CHECK(mo.weights_v2.byte_size() == 4u * 104976u);

    const auto& tbl2 = EndgameMoEval::tables_v2();
    for (int p = 0; p < EndgameMoEval::kV2NumPatterns; ++p) {
        P2C_CHECK(EndgameMoEval::kV2PatOff[static_cast<size_t>(p)] == tbl2.pat_offset[static_cast<size_t>(p)]);
    }
    const auto& cmap = tbl2.canon_map;
    uint64_t rng = 0xE6302026ULL;
    auto next_u64 = [&]() -> uint64_t {
        uint64_t z = (rng += 0x9E3779B97F4A7C15ULL);
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
        return z ^ (z >> 31);
    };
    for (int st = 0; st < EndgameMoEval::kV2NumStages; ++st) {
        mo.bias_v2[st] = static_cast<int32_t>((next_u64() % 25u)) - 12;
        int8_t* wp = mo.weights_v2.data() + static_cast<size_t>(st) * EndgameMoEval::kV2NumStates;
        for (int s = 0; s < EndgameMoEval::kV2NumStates; ++s) {
            if (cmap[static_cast<size_t>(s)] == static_cast<uint32_t>(s)) {
                wp[s] = static_cast<int8_t>(static_cast<int>(next_u64() % 255u) - 127);
            }
        }
    }
    mo.symmetrize();
    mo.loaded = true;

    // 1. 16-symmetry invariance: 8 D4 on (P, O) and 8 D4 on (O, P) across 1,000 positions
    for (size_t i = 0; i < 1000u; ++i) {
        const auto& pos = positions[i];
        const int emp = 60 - pos.ply;
        const int32_t ref_p = mo.evaluate(pos.P, pos.O, emp);
        const int32_t ref_o = mo.evaluate(pos.O, pos.P, emp);
        for (int sym = 0; sym < 8; ++sym) {
            const uint64_t Ps = transform_bb(pos.P, sym);
            const uint64_t Os = transform_bb(pos.O, sym);
            P2C_CHECK(mo.evaluate(Ps, Os, emp) == ref_p);
            P2C_CHECK(mo.evaluate(Os, Ps, emp) == ref_o);
        }
    }

    // 2. NEON evaluate() == scalar evaluate_scalar_ref() on 10,000 positions
    for (size_t i = 0; i < 10000u; ++i) {
        const auto& pos = positions[i];
        const int emp = 60 - pos.ply;
        P2C_CHECK(mo.evaluate(pos.P, pos.O, emp) == mo.evaluate_scalar_ref(pos.P, pos.O, emp));
    }

    // 3. 1-ply evaluate_d1_child + 2-ply step_d1_state vs stateless evaluate() (0 error)
    size_t d1_checked = 0, d2_checked = 0;
    for (size_t i = 0; i < 3000u; ++i) {
        const auto& pos = positions[i];
        const int emp = 60 - pos.ply;
        if (emp < 3) continue;
        EndgameMoEval::D1State st1{};
        EndgameMoEval::prepare_d1_state(pos.P, pos.O, st1);
        uint64_t m1 = bb::get_moves(pos.P, pos.O);
        while (m1) {
            const int sq1 = bb::ctz(m1);
            m1 &= (m1 - 1);
            const uint64_t fl1 = bb::calc_flip(pos.P, pos.O, sq1);
            const uint64_t cP1 = pos.O ^ fl1;
            const uint64_t cO1 = pos.P ^ fl1 ^ (1ULL << sq1);
            const int32_t got1 = mo.evaluate_d1_child(st1, sq1, fl1, emp - 1);
            const int32_t ref1 = mo.evaluate(cP1, cO1, emp - 1);
            P2C_CHECK(got1 == ref1);
            ++d1_checked;

            if (d1_checked % 4u == 0u && cP1 != 0ULL) {
                EndgameMoEval::D1State st2{};
                EndgameMoEval::step_d1_state(st1, sq1, fl1, st2);
                uint64_t m2 = bb::get_moves(cP1, cO1);
                while (m2) {
                    const int sq2 = bb::ctz(m2);
                    m2 &= (m2 - 1);
                    const uint64_t fl2 = bb::calc_flip(cP1, cO1, sq2);
                    const uint64_t cP2 = cO1 ^ fl2;
                    const uint64_t cO2 = cP1 ^ fl2 ^ (1ULL << sq2);
                    const int32_t got2 = mo.evaluate_d1_child(st2, sq2, fl2, emp - 2);
                    const int32_t ref2 = mo.evaluate(cP2, cO2, emp - 2);
                    P2C_CHECK(got2 == ref2);
                    ++d2_checked;
                }
            }
        }
    }
    P2C_CHECK(d1_checked > 5000u && d2_checked > 5000u);

    // 4. EGMO2 save/load round-trip, corruption rejection & v1 P2CEGMO backward compat
    const std::string v2_p = "/tmp/p2c_test_egmo_v2.egmo";
    P2C_CHECK(mo.save(v2_p));
    EndgameMoEval mo_reload;
    P2C_CHECK(mo_reload.load(v2_p) && mo_reload.is_v2() && mo_reload.loaded);
    for (size_t i = 0; i < 200u; ++i) {
        const auto& pos = positions[i];
        const int emp = 60 - pos.ply;
        P2C_CHECK(mo_reload.evaluate(pos.P, pos.O, emp) == mo.evaluate(pos.P, pos.O, emp));
    }
    {
        std::fstream fs(v2_p, std::ios::in | std::ios::out | std::ios::binary);
        P2C_CHECK(static_cast<bool>(fs));
        fs.seekg(64);
        char c = 0;
        fs.read(&c, 1);
        c ^= 0x3C;
        fs.seekp(64);
        fs.write(&c, 1);
        fs.flush();
    }
    EndgameMoEval mo_bad;
    P2C_CHECK(!mo_bad.load(v2_p));
    std::remove(v2_p.c_str());

    {
        auto mo_v1 = std::make_unique<EndgameMoEval>();
        mo_v1->bias[0] = 64;
        mo_v1->bias[1] = -64;
        mo_v1->weights[0][100] = 512;
        mo_v1->weights[1][200] = -512;
        mo_v1->symmetrize();
        mo_v1->loaded = true;
        const std::string v1_p = "/tmp/p2c_test_egmo_v1.egmo";
        P2C_CHECK(mo_v1->save(v1_p));
        auto mo_v1_rel = std::make_unique<EndgameMoEval>();
        P2C_CHECK(mo_v1_rel->load(v1_p) && !mo_v1_rel->is_v2() && mo_v1_rel->loaded);
        P2C_CHECK(mo_v1_rel->evaluate(positions[0].P, positions[0].O, 20) ==
               mo_v1->evaluate(positions[0].P, positions[0].O, 20));
        std::remove(v1_p.c_str());
    }

    std::printf("[PASS] EndgameMoEval v2 (EGMO2 410.1 KiB, 16-sym, NEON delta 1-ply=%zu 2-ply=%zu, v1+v2 compat)\n",
                d1_checked, d2_checked);
}


static void test_mid_mo_v1(const std::vector<SamplePos>& positions) {
    using p2c::eval::EndgameMoEval;
    using p2c::eval::MidMoEval;

    MidMoEval mo;
    mo.init();
    Rng64 rng(0xE18B0001ULL);
    for (int st = 0; st < MidMoEval::kNumStages; ++st) {
        mo.bias[st][0] = static_cast<int32_t>((st - 3) * 7 + 3);
        mo.bias[st][1] = static_cast<int32_t>((st - 3) * 5 - 4);
        int8_t* w = mo.weights.data() + static_cast<size_t>(st) * static_cast<size_t>(MidMoEval::kNumStates);
        for (int k = 0; k < 2048; ++k) {
            const uint32_t idx = static_cast<uint32_t>(rng.next() % MidMoEval::kNumStates);
            w[idx] = static_cast<int8_t>(static_cast<int64_t>(rng.next() % 121ULL) - 60);
        }
    }
    mo.symmetrize();
    mo.loaded = true;
    P2C_CHECK(mo.is_valid());

    // 1. 2,000 random boards across all 6 stages (ply=0..59): evaluate_state(init_state_v3) == evaluate_scalar_ref
    const size_t n_chk = std::min<size_t>(2000u, positions.size());
    P2C_CHECK(n_chk >= 2000u);
    size_t inc_checks = 0;
    for (size_t i = 0; i < n_chk; ++i) {
        const auto& pos = positions[i];
        const int test_ply = static_cast<int>(i % 60u);
        const auto st0 = EndgameMoEval::init_state_v3(pos.P, pos.O);
        const int32_t s_fast = mo.evaluate_state(st0, test_ply);
        const int32_t s_eval = mo.evaluate(pos.P, pos.O, test_ply);
        const int32_t s_ref  = mo.evaluate_scalar_ref(pos.P, pos.O, test_ply);
        P2C_CHECK(s_fast == s_ref);
        P2C_CHECK(s_eval == s_ref);

        // 2. invert_v3 (pass) + step_from_inv_v3 (1-ply & 2-ply) incremental bit-exact match
        const auto inv0 = EndgameMoEval::invert_v3(st0);
        P2C_CHECK(mo.evaluate_state(inv0, test_ply) == mo.evaluate_scalar_ref(pos.O, pos.P, test_ply));
        ++inc_checks;

        if (i < 400u) {
            const uint64_t m1 = bb::get_moves(pos.P, pos.O);
            uint64_t mm = m1;
            int lim1 = 0;
            while (mm && lim1 < 4) {
                const int sq1 = bb::ctz(mm);
                mm &= (mm - 1ULL);
                const uint64_t fl1 = bb::calc_flip(pos.P, pos.O, sq1);
                const uint64_t cP = pos.O ^ fl1;
                const uint64_t cO = pos.P ^ fl1 ^ (1ULL << sq1);
                const int ply1 = std::min(59, test_ply + 1);
                const auto st1 = EndgameMoEval::step_from_inv_v3(inv0, sq1, fl1);
                P2C_CHECK(mo.evaluate_state(st1, ply1) == mo.evaluate_scalar_ref(cP, cO, ply1));
                ++inc_checks;

                const auto inv1 = EndgameMoEval::invert_v3(st1);
                const uint64_t m2 = bb::get_moves(cP, cO);
                if (m2 != 0ULL) {
                    const int sq2 = bb::ctz(m2);
                    const uint64_t fl2 = bb::calc_flip(cP, cO, sq2);
                    const uint64_t gcP = cO ^ fl2;
                    const uint64_t gcO = cP ^ fl2 ^ (1ULL << sq2);
                    const int ply2 = std::min(59, ply1 + 1);
                    const auto st2 = EndgameMoEval::step_from_inv_v3(inv1, sq2, fl2);
                    P2C_CHECK(mo.evaluate_state(st2, ply2) == mo.evaluate_scalar_ref(gcP, gcO, ply2));
                    ++inc_checks;
                }
                ++lim1;
            }
        }
    }

    // 3. D4 symmetry (all 8 symmetries) across all 6 stages
    for (size_t i = 0; i < 120u && i < positions.size(); ++i) {
        const auto& pos = positions[i];
        const int test_ply = static_cast<int>((i * 7u) % 60u);
        const int32_t ref0 = mo.evaluate(pos.P, pos.O, test_ply);
        for (int sym = 1; sym < 8; ++sym) {
            const uint64_t sP = transform_bb(pos.P, sym);
            const uint64_t sO = transform_bb(pos.O, sym);
            P2C_CHECK(mo.evaluate(sP, sO, test_ply) == ref0);
        }
    }

    // 4. save() / load() round-trip + corrupted checksum & bad magic rejection
    const std::string p_ok = "/tmp/p2c_test_midmo_v1.midmo";
    P2C_CHECK(mo.save(p_ok));
    MidMoEval mo_rel;
    P2C_CHECK(mo_rel.load(p_ok));
    P2C_CHECK(mo_rel.is_valid());
    for (size_t i = 0; i < 200u; ++i) {
        const auto& pos = positions[i];
        const int test_ply = static_cast<int>(i % 60u);
        P2C_CHECK(mo_rel.evaluate(pos.P, pos.O, test_ply) == mo.evaluate(pos.P, pos.O, test_ply));
    }
    // Corrupt one payload byte -> load must reject
    {
        std::fstream fs(p_ok, std::ios::in | std::ios::out | std::ios::binary);
        P2C_CHECK(static_cast<bool>(fs));
        fs.seekg(64);
        char c = 0;
        fs.get(c);
        fs.seekp(64);
        c = static_cast<char>(c ^ 0x55);
        fs.put(c);
        fs.flush();
    }
    {
        MidMoEval mo_bad;
        P2C_CHECK(!mo_bad.load(p_ok));
    }
    // Corrupt magic -> load must reject
    {
        std::fstream fs(p_ok, std::ios::in | std::ios::out | std::ios::binary);
        P2C_CHECK(static_cast<bool>(fs));
        fs.seekp(0);
        fs.write("BADMAGIC", 8);
        fs.flush();
    }
    {
        MidMoEval mo_bad2;
        P2C_CHECK(!mo_bad2.load(p_ok));
    }
    std::remove(p_ok.c_str());

    std::printf("[PASS] Phase E18-B MidMoEval v1 (6-stage, %zu boards, %zu inc checks, D4 sym, save/load & checksum)\n",
                n_chk, inc_checks);
}

void test_egmo_v3(const std::vector<SamplePos>& positions) {
    static_assert(EndgameMoEval::kV3NumTypes == 4);
    static_assert(EndgameMoEval::kV3NumPatterns == 14);
    static_assert(EndgameMoEval::kV3PaddedLanes == 16);
    static_assert(EndgameMoEval::kV3NumStates == 91854);
    static_assert(EndgameMoEval::kV3Scale == 8);

    const auto& tbl3 = EndgameMoEval::tables_v3();
    for (int p = 0; p < EndgameMoEval::kV3NumPatterns; ++p) {
        P2C_CHECK(EndgameMoEval::kV3PatOff[static_cast<size_t>(p)] == tbl3.pat_offset[static_cast<size_t>(p)]);
    }
    const auto& cmap = tbl3.canon_map;
    uint64_t rng = 0xE6303026ULL;
    auto next_u64 = [&]() -> uint64_t {
        uint64_t z = (rng += 0x9E3779B97F4A7C15ULL);
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
        return z ^ (z >> 31);
    };

    size_t d1_tot = 0, d2_tot = 0, pass_tot = 0;
    for (int stages : {1, 2}) {
        EndgameMoEval mo;
        mo.init_v3(stages);
        P2C_CHECK(mo.is_v3() && !mo.is_v2());
        P2C_CHECK(mo.num_stages_v3 == stages);
        P2C_CHECK(mo.weights_v3.byte_size() == static_cast<size_t>(stages) * 91854u);

        mo.bias_v3[0] = static_cast<int32_t>(next_u64() % 25u) - 12;
        mo.bias_v3[1] = static_cast<int32_t>(next_u64() % 25u) - 12;
        for (int st = 0; st < stages; ++st) {
            int8_t* wp = mo.weights_v3.data() + static_cast<size_t>(st) * EndgameMoEval::kV3NumStates;
            for (int s = 0; s < EndgameMoEval::kV3NumStates; ++s) {
                if (cmap[static_cast<size_t>(s)] == static_cast<uint32_t>(s)) {
                    wp[s] = static_cast<int8_t>(static_cast<int>(next_u64() % 255u) - 127);
                }
            }
        }
        mo.symmetrize();
        mo.loaded = true;

        // 1. 16-symmetry invariance: 8 D4 on (P, O) and 8 D4 on (O, P) across 1,000 positions
        for (size_t i = 0; i < 1000u; ++i) {
            const auto& pos = positions[i];
            const int emp = 60 - pos.ply;
            const int32_t ref_p = mo.evaluate(pos.P, pos.O, emp);
            const int32_t ref_o = mo.evaluate(pos.O, pos.P, emp);
            for (int sym = 0; sym < 8; ++sym) {
                const uint64_t Ps = transform_bb(pos.P, sym);
                const uint64_t Os = transform_bb(pos.O, sym);
                P2C_CHECK(mo.evaluate(Ps, Os, emp) == ref_p);
                P2C_CHECK(mo.evaluate(Os, Ps, emp) == ref_o);
            }
        }

        // 2. evaluate() == evaluate_scalar_ref() on 10,000 positions
        for (size_t i = 0; i < 10000u; ++i) {
            const auto& pos = positions[i];
            const int emp = 60 - pos.ply;
            P2C_CHECK(mo.evaluate(pos.P, pos.O, emp) == mo.evaluate_scalar_ref(pos.P, pos.O, emp));
        }

        // 3. 2-Q tree-incremental init_state_v3 / invert_v3 / step_from_inv_v3 (1-ply, 2-ply, pass) vs stateless
        for (size_t i = 0; i < 2000u; ++i) {
            const auto& pos = positions[i];
            const int emp = 60 - pos.ply;
            if (emp < 3) continue;
            const auto st0 = EndgameMoEval::init_state_v3(pos.P, pos.O);
            P2C_CHECK(mo.evaluate_state_v3(st0, emp) == mo.evaluate(pos.P, pos.O, emp));
            const auto inv0 = EndgameMoEval::invert_v3(st0);
            P2C_CHECK(mo.evaluate_state_v3(inv0, emp) == mo.evaluate(pos.O, pos.P, emp));
            ++pass_tot;

            uint64_t m1 = bb::get_moves(pos.P, pos.O);
            while (m1) {
                const int sq1 = bb::ctz(m1);
                m1 &= (m1 - 1);
                const uint64_t fl1 = bb::calc_flip(pos.P, pos.O, sq1);
                const uint64_t cP1 = pos.O ^ fl1;
                const uint64_t cO1 = pos.P ^ fl1 ^ (1ULL << sq1);
                const auto st1 = EndgameMoEval::step_from_inv_v3(inv0, sq1, fl1);
                P2C_CHECK(mo.evaluate_state_v3(st1, emp - 1) == mo.evaluate(cP1, cO1, emp - 1));
                ++d1_tot;

                if (d1_tot % 4u == 0u && cP1 != 0ULL) {
                    const auto inv1 = EndgameMoEval::invert_v3(st1);
                    uint64_t m2 = bb::get_moves(cP1, cO1);
                    while (m2) {
                        const int sq2 = bb::ctz(m2);
                        m2 &= (m2 - 1);
                        const uint64_t fl2 = bb::calc_flip(cP1, cO1, sq2);
                        const uint64_t cP2 = cO1 ^ fl2;
                        const uint64_t cO2 = cP1 ^ fl2 ^ (1ULL << sq2);
                        const auto st2 = EndgameMoEval::step_from_inv_v3(inv1, sq2, fl2);
                        P2C_CHECK(mo.evaluate_state_v3(st2, emp - 2) == mo.evaluate(cP2, cO2, emp - 2));
                        ++d2_tot;
                    }
                }
            }
        }

        // 4. EGMO3 save/load round-trip (auto-detect stages) & FNV-1a corruption rejection
        const std::string v3_p = (stages == 1) ? "/tmp/p2c_test_egmo_v3_1s.egmo" : "/tmp/p2c_test_egmo_v3_2s.egmo";
        P2C_CHECK(mo.save(v3_p));
        EndgameMoEval mo_reload;
        P2C_CHECK(mo_reload.load(v3_p) && mo_reload.is_v3() && mo_reload.num_stages_v3 == stages && mo_reload.loaded);
        P2C_CHECK(mo_reload.bias_v3[0] == mo.bias_v3[0] && mo_reload.bias_v3[1] == mo.bias_v3[1]);
        for (size_t i = 0; i < 200u; ++i) {
            const auto& pos = positions[i];
            const int emp = 60 - pos.ply;
            P2C_CHECK(mo_reload.evaluate(pos.P, pos.O, emp) == mo.evaluate(pos.P, pos.O, emp));
        }
        {
            std::fstream fs(v3_p, std::ios::in | std::ios::out | std::ios::binary);
            P2C_CHECK(static_cast<bool>(fs));
            fs.seekg(64);
            char c = 0;
            fs.read(&c, 1);
            c ^= 0x5A;
            fs.seekp(64);
            fs.write(&c, 1);
            fs.flush();
        }
        EndgameMoEval mo_bad;
        P2C_CHECK(!mo_bad.load(v3_p));
        std::remove(v3_p.c_str());
    }
    P2C_CHECK(d1_tot > 5000u && d2_tot > 5000u && pass_tot > 3000u);
    std::printf("[PASS] EndgameMoEval v3 (EGMO3 1-stage 89.7 KiB + 2-parity 179.4 KiB, 16-sym, 2-Q tree delta 1p=%zu 2p=%zu, FNV-1a)\n",
                d1_tot, d2_tot);
}

} // namespace


static void test_p2core_eval(const std::vector<SamplePos>& positions) {
    using p2c::eval::P2CoreEval;
    using p2c::eval::EvalOutput;

    static_assert(sizeof(P2CoreEval::StageTable) < 1024u * 1024u, "StageTable must fit in 1 MiB L2");
    static_assert(offsetof(P2CoreEval::StageTable, var) < 750u * 1024u, "Hot linear+NL block must fit in 750 KiB");

    auto w = std::make_shared<P2CoreEval::Weights>();
    std::mt19937 rng(0x52C06401u);
    std::uniform_int_distribution<int> wdist(-800, 800);
    std::uniform_int_distribution<int> vdist(0, 120);
    std::uniform_int_distribution<int> w1dist(-160, 160);
    std::uniform_int_distribution<int> w2dist(-40, 40);

    for (int st = 0; st < P2CoreEval::kNumStages; ++st) {
        auto& tab = w->stages[static_cast<size_t>(st)];
        tab.linear_bias = wdist(rng);
        for (int i = 0; i < P2CoreEval::kTotalStates; ++i) {
            tab.w[i] = static_cast<int16_t>(wdist(rng));
        }
        for (int i = 0; i < P2CoreEval::kVarStates; ++i) {
            tab.var[i] = static_cast<uint8_t>(vdist(rng));
        }
        tab.nl_enabled = 1u;
        for (int j = 0; j < P2CoreEval::kNlHidden; ++j) {
            tab.nl_b1[j] = wdist(rng);
            tab.nl_w2[j] = static_cast<int16_t>(w2dist(rng));
            for (int k = 0; k < P2CoreEval::kNumGroups; ++k) {
                tab.nl_w1[j][k] = static_cast<int16_t>(w1dist(rng));
            }
        }
    }
    w->symmetrize();

    // Save / load round-trip with FNV-1a64 checksum verification + 1-byte corruption rejection
    const std::string tmp_path = p2c_test_tmp_path("p2core_v1.p2z");
    P2C_CHECK(w->save(tmp_path));
    auto w2 = std::make_shared<P2CoreEval::Weights>();
    P2C_CHECK(w2->load(tmp_path));
    {
        std::fstream fs(tmp_path, std::ios::in | std::ios::out | std::ios::binary);
        P2C_CHECK(static_cast<bool>(fs));
        fs.seekg(128);
        char c = 0;
        fs.read(&c, 1);
        c ^= 0x5Au;
        fs.seekp(128);
        fs.write(&c, 1);
        fs.flush();
    }
    auto w_bad = std::make_shared<P2CoreEval::Weights>();
    P2C_CHECK(!w_bad->load(tmp_path));
    std::remove(tmp_path.c_str());

    P2CoreEval ev_full(w2, true, true);
    P2CoreEval ev_lin(w2, false, false);
    size_t checked = 0;
    size_t nl_diff_cnt = 0;
    size_t sig_nz_cnt = 0;

    const size_t limit = std::min<size_t>(positions.size(), 400u);
    for (size_t idx = 0; idx < limit; ++idx) {
        const auto& pos = positions[idx];
        const uint64_t mP = p2c::bb::get_moves(pos.P, pos.O);
        if (!mP) continue;

        for (int pass_toggle = 0; pass_toggle < 2; ++pass_toggle) {
            ev_full.reset(pos.P, pos.O);
            ev_lin.reset(pos.P, pos.O);
            if (pass_toggle == 1) {
                // Exercise stm=1 path via make_pass / unmake_pass around a virtual parent
                ev_full.reset(pos.O, pos.P);
                ev_full.make_pass();
                ev_lin.reset(pos.O, pos.P);
                ev_lin.make_pass();
            }

            const EvalOutput e_full = ev_full.evaluate(pos.P, pos.O, pos.ply);
            const EvalOutput e_stat = ev_full.evaluate_stateless(pos.P, pos.O, pos.ply);
            P2C_CHECK(e_full.score == e_stat.score && e_full.sigma == e_stat.sigma);
            if (e_full.sigma > 0u) ++sig_nz_cnt;

            const EvalOutput e_lin = ev_lin.evaluate(pos.P, pos.O, pos.ply);
            const EvalOutput e_lin_fast = ev_lin.evaluate_stateless_fast(pos.P, pos.O, pos.ply);
            P2C_CHECK(e_lin.score == e_lin_fast.score);
            P2C_CHECK(e_lin.sigma == 0u);
            if (e_full.score != e_lin.score) ++nl_diff_cnt;

            P2CoreEval::PreInvertedState d1_st{};
            ev_full.prepare_d1_state(d1_st);

            const int sq = p2c::bb::ctz(mP);
            const uint64_t fl = p2c::bb::calc_flip_unchecked(pos.P, pos.O, sq);
            const uint64_t cP = pos.O ^ fl;
            const uint64_t cO = pos.P ^ fl ^ (1ULL << sq);
            const int cply = std::min(pos.ply + 1, 59);

            const EvalOutput e_d1 = ev_full.evaluate_d1_child(
                d1_st, sq, fl, cP, cO, cply, -p2c::SCORE_MAX, p2c::SCORE_MAX, 0, false, ~0ULL
            );
            const int16_t mo_sc = ev_full.eval_mo_delta_neon(d1_st, sq, fl, cply);

            ev_full.make_move(pos.P, pos.O, sq, fl);
            const EvalOutput e_child_inc = ev_full.evaluate(cP, cO, cply);
            P2CoreEval::PreInvertedState d1_after_make{};
            ev_full.prepare_d1_state(d1_after_make);
            ev_full.unmake_move(pos.P, pos.O, sq, fl);

            // Verify zero-make d=2 -> d=1 state chaining matches make_move + prepare_d1_state bit-exact
            P2CoreEval::PreInvertedState e2_st{};
            P2CoreEval::PreInvertedState d1_from_d2{};
            ev_full.prepare_d2_state(e2_st);
            ev_full.compute_d2_to_d1_state(e2_st, sq, fl, d1_from_d2);
            P2C_CHECK(std::memcmp(&d1_from_d2, &d1_after_make, sizeof(d1_from_d2)) == 0);

            ev_lin.make_move(pos.P, pos.O, sq, fl);
            const EvalOutput e_child_lin = ev_lin.evaluate(cP, cO, cply);
            ev_lin.unmake_move(pos.P, pos.O, sq, fl);

            const EvalOutput e_d1_lin = ev_lin.evaluate_d1_child(
                d1_st, sq, fl, cP, cO, cply, -p2c::SCORE_MAX, p2c::SCORE_MAX, 0, false, ~0ULL
            );
            P2C_CHECK(e_d1_lin.score == e_child_lin.score && e_d1_lin.sigma == 0u);
            P2C_CHECK(e_d1.score == e_child_inc.score);
            P2C_CHECK(e_d1.sigma == 0u); // d=1 leaf MUST NOT touch cold var[]
            P2C_CHECK(mo_sc == e_child_lin.score);

            // Verify unmake restored exact parent evaluation
            const EvalOutput e_after = ev_full.evaluate(pos.P, pos.O, pos.ply);
            P2C_CHECK(e_after.score == e_full.score && e_after.sigma == e_full.sigma);
            ++checked;
        }
    }
    P2C_CHECK(checked > 400);
    P2C_CHECK(nl_diff_cnt > 0);
    P2C_CHECK(sig_nz_cnt == checked);

    // 8-way D4 symmetry + 10,000-position pure-scalar reference bit-exactness for P2CoreEval v1
    {
        for (size_t i = 0; i < 200u && i < positions.size(); ++i) {
            const auto& pos = positions[i];
            const EvalOutput rf = ev_full.evaluate_stateless(pos.P, pos.O, pos.ply);
            const EvalOutput rl = ev_lin.evaluate_stateless(pos.P, pos.O, pos.ply);
            for (int sym = 1; sym < 8; ++sym) {
                const uint64_t sP = transform_bb(pos.P, sym);
                const uint64_t sO = transform_bb(pos.O, sym);
                const EvalOutput ef = ev_full.evaluate_stateless(sP, sO, pos.ply);
                const EvalOutput el = ev_lin.evaluate_stateless(sP, sO, pos.ply);
                P2C_CHECK(ef.score == rf.score && ef.sigma == rf.sigma);
                P2C_CHECK(el.score == rl.score && el.sigma == rl.sigma);
            }
        }
        uint64_t srng = 0x51A10001ULL;
        for (size_t i = 0; i < 10000u; ++i) {
            uint64_t bP = 0ULL, bO = 0ULL;
            int ply = 0;
            if (i < positions.size()) {
                bP = positions[i].P; bO = positions[i].O; ply = positions[i].ply;
            } else {
                srng = srng * 6364136223846793005ULL + 1442695040888963407ULL;
                const uint64_t r1 = srng;
                srng = srng * 6364136223846793005ULL + 1442695040888963407ULL;
                const uint64_t r2 = srng;
                bP = r1 & r2;
                bO = (~r1) & r2;
                ply = std::clamp(60 - (64 - bb::popcount(bP | bO)), 0, 59);
            }
            const EvalOutput ef = ev_full.evaluate_stateless(bP, bO, ply);
            const EvalOutput sf = ev_full.evaluate_scalar_ref(bP, bO, ply);
            P2C_CHECK(ef.score == sf.score && ef.sigma == sf.sigma);
            const EvalOutput el = ev_lin.evaluate_stateless(bP, bO, ply);
            const EvalOutput sl = ev_lin.evaluate_scalar_ref(bP, bO, ply);
            P2C_CHECK(el.score == sl.score && el.sigma == sl.sigma);
        }
    }
    std::printf("[PASS] P2CoreEval L2-resident (%.1f KiB/stage, hot=%.1f KiB): inc/d1/MO/NL/sigma/save-load exact (%zu checks)\n",
                static_cast<double>(sizeof(P2CoreEval::StageTable)) / 1024.0,
                static_cast<double>(offsetof(P2CoreEval::StageTable, var)) / 1024.0,
                checked);
}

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
    P2C_CHECK(L2HybridEval<8>::Weights::memory_bytes()  < 512u * 1024u);
    P2C_CHECK(L2HybridEval<16>::Weights::memory_bytes() < 512u * 1024u);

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
        P2C_CHECK(w_a->save_p2z(p2z_a, true));
        auto w_a2 = std::make_shared<FusedNTupleEval::Weights>();
        bool nonlin_loaded = false;
        P2C_CHECK(w_a2->load_p2z(p2z_a, &nonlin_loaded));
        std::remove(p2z_a.c_str());
        P2C_CHECK(nonlin_loaded == true);
        FusedNTupleEval ca_loaded(w_a2, true);
        for (int i = 0; i < 100; ++i) {
            auto e1 = ca_full.evaluate_stateless(positions[i].P, positions[i].O, positions[i].ply);
            auto e2 = ca_loaded.evaluate_stateless(positions[i].P, positions[i].O, positions[i].ply);
            P2C_CHECK(e1.score == e2.score && e1.sigma == e2.sigma);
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
        P2C_CHECK(big.size() == (1u << 20));
        P2C_CHECK((reinterpret_cast<uintptr_t>(big.data()) & ((2u << 20) - 1u)) == 0u);
#ifdef __linux__
        P2C_CHECK(big.is_hugepage());
#endif
        HugePageBuffer<int16_t> big_copy(big);
        P2C_CHECK(big_copy.size() == big.size());
        HugePageBuffer<int16_t> big_moved(std::move(big_copy));
        P2C_CHECK(big_moved.size() == (1u << 20) && big_copy.empty());

        // Phase E35-A: 531 KiB >= 256 KiB THP threshold -> 2 MiB hugepage promotion
        HugePageBuffer<uint8_t> med(531u << 10);
        P2C_CHECK(med.size() == (531u << 10));
        P2C_CHECK((reinterpret_cast<uintptr_t>(med.data()) & ((2u << 20) - 1u)) == 0u);
#ifdef __linux__
        P2C_CHECK(med.is_hugepage());
#endif

        HugePageBuffer<int16_t> small(1024); // < 256 KiB -> 64B cacheline fallback
        P2C_CHECK((reinterpret_cast<uintptr_t>(small.data()) & 63u) == 0u);
        P2C_CHECK(!small.is_hugepage());
        small.assign(512, 42);
        P2C_CHECK(small.size() == 512 && small[0] == 42 && small[511] == 42);
        small.resize(2048);
        P2C_CHECK(small.size() == 2048 && small[0] == 42 && small[1024] == 0);
        // P1-6: self-reference assign() safety & strong exception safety
        small.assign(8, small[0]);
        P2C_CHECK(small.size() == 8);
        for (size_t i = 0; i < 8; ++i) P2C_CHECK(small[i] == 42);

        static int g_live_cnt = 0;
        static int g_countdown = -1;
        struct ThrowOnNth {
            int val = 0;
            ThrowOnNth() : val(7) {
                if (g_countdown == 0) throw std::runtime_error("ctor");
                if (g_countdown > 0) --g_countdown;
                ++g_live_cnt;
            }
            explicit ThrowOnNth(int v) : val(v) {
                if (g_countdown == 0) throw std::runtime_error("val_ctor");
                if (g_countdown > 0) --g_countdown;
                ++g_live_cnt;
            }
            ThrowOnNth(const ThrowOnNth& o) : val(o.val) {
                if (g_countdown == 0) throw std::runtime_error("copy");
                if (g_countdown > 0) --g_countdown;
                ++g_live_cnt;
            }
            ThrowOnNth(ThrowOnNth&& o) noexcept : val(o.val) { ++g_live_cnt; }
            ThrowOnNth& operator=(const ThrowOnNth&) = default;
            ThrowOnNth& operator=(ThrowOnNth&&) noexcept = default;
            ~ThrowOnNth() { --g_live_cnt; }
        };
        const int live_before = g_live_cnt;
        {
            HugePageBuffer<ThrowOnNth> hb(4);
            P2C_CHECK(hb.size() == 4 && g_live_cnt == live_before + 4);
            g_countdown = 2;
            bool threw = false;
            try {
                HugePageBuffer<ThrowOnNth> hb_copy(hb);
            } catch (const std::runtime_error&) {
                threw = true;
            }
            P2C_CHECK(threw && g_live_cnt == live_before + 4);
            g_countdown = -1;

            ThrowOnNth seed(99);
            g_countdown = 3;
            threw = false;
            try {
                hb.assign(6, seed);
            } catch (const std::runtime_error&) {
                threw = true;
            }
            P2C_CHECK(threw && hb.size() == 4 && hb[0].val == 7 && hb[3].val == 7);
            g_countdown = -1;

            g_countdown = 2;
            threw = false;
            try {
                hb.resize(8);
            } catch (const std::runtime_error&) {
                threw = true;
            }
            P2C_CHECK(threw && hb.size() == 4 && hb[0].val == 7 && hb[3].val == 7);
            g_countdown = -1;
        }
        P2C_CHECK(g_live_cnt == live_before);

        auto w_hp = std::make_shared<FusedNTupleEval::Weights>();
        P2C_CHECK(w_hp->fused.byte_size() >= (2u << 20));
        P2C_CHECK(w_hp->rest.byte_size()  >= (2u << 20));
        P2C_CHECK((reinterpret_cast<uintptr_t>(w_hp->fused.data()) & ((2u << 20) - 1u)) == 0u);
        P2C_CHECK((reinterpret_cast<uintptr_t>(w_hp->rest.data())  & ((2u << 20) - 1u)) == 0u);
        std::printf("[PASS] E0-1 HugePageBuffer 2 MiB align + 64B fallback + move/copy semantics\n");
    }

    // E0-2: PwlCalTable odd symmetry, monotonicity, CSV round-trip, NEON/Scalar & D4xZ2 invariance
    {
        PwlCalTable off_cal{};
        P2C_CHECK(!off_cal.enabled);
        for (int v : {-SCORE_MAX, -1500, -1280, -1, 0, 1, 1280, 1500, SCORE_MAX}) {
            P2C_CHECK(apply_pwl_exact(v, 25, off_cal) == v);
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
            P2C_CHECK(apply_pwl_exact(0, ply, cal) == 0);
            int32_t prev = 0;
            for (int32_t v = 1; v <= SCORE_MAX; ++v) {
                const int32_t fp = apply_pwl_exact(+v, ply, cal);
                const int32_t fn = apply_pwl_exact(-v, ply, cal);
                P2C_CHECK(fn == -fp);
                P2C_CHECK(fp >= prev);
                P2C_CHECK(fp >= 0 && fp <= SCORE_MAX);
                prev = fp;
            }
        }

        const std::string csv_p = "/tmp/p2c_test_pwl.csv";
        P2C_CHECK(cal.save_csv(csv_p));
        PwlCalTable cal2{};
        P2C_CHECK(cal2.load_csv(csv_p));
        std::remove(csv_p.c_str());
        P2C_CHECK(cal2.enabled && cal2.m1 == cal.m1 && cal2.m2 == cal.m2);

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
            P2C_CHECK(ep.score == expected && ep.sigma == er.sigma);
            P2C_CHECK(es.score == ep.score && es.sigma == ep.sigma);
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
        P2C_CHECK(w_b8->save_p2z(p2z_b8));
        auto w_b8_2 = std::make_shared<L2HybridEval<8>::Weights>();
        P2C_CHECK(w_b8_2->load_p2z(p2z_b8));
        std::remove(p2z_b8.c_str());
        L2HybridEval<8> cb8_loaded(w_b8_2);
        for (int i = 0; i < 100; ++i) {
            auto e1 = cb8.evaluate(positions[i].P, positions[i].O, positions[i].ply);
            auto e2 = cb8_loaded.evaluate(positions[i].P, positions[i].O, positions[i].ply);
            P2C_CHECK(e1.score == e2.score && e1.sigma == e2.sigma);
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
        P2C_CHECK(w_b16->save_p2z(p2z_b16));
        auto w_b16_2 = std::make_shared<L2HybridEval<16>::Weights>();
        P2C_CHECK(w_b16_2->load_p2z(p2z_b16));
        std::remove(p2z_b16.c_str());
        L2HybridEval<16> cb16_loaded(w_b16_2);
        for (int i = 0; i < 100; ++i) {
            auto e1 = cb16.evaluate(positions[i].P, positions[i].O, positions[i].ply);
            auto e2 = cb16_loaded.evaluate(positions[i].P, positions[i].O, positions[i].ply);
            P2C_CHECK(e1.score == e2.score && e1.sigma == e2.sigma);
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
                P2C_CHECK(got[p] == ref);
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
            P2C_CHECK(f_inc == f_st.score && f_st.sigma == 0);
            ++fast_eq;

            // 1. Wide window -> guaranteed miss, must be bit-exact with evaluate()
            bool lazy_hit = true;
            const EvalOutput miss = ev.evaluate_lazy(pos.P, pos.O, pos.ply, -SCORE_MAX, SCORE_MAX, 384, lazy_hit);
            P2C_CHECK(!lazy_hit);
            P2C_CHECK(miss.score == full.score && miss.sigma == full.sigma);
            ++miss_checked;

            // 2. Alpha cut when alpha >= v_fast + margin
            const int margin = 384;
            if (static_cast<int>(f_inc) + margin <= 7000) {
                const int alpha = static_cast<int>(f_inc) + margin;
                bool hit = false;
                const EvalOutput acut = ev.evaluate_lazy(pos.P, pos.O, pos.ply, alpha, alpha + 1, margin, hit);
                P2C_CHECK(hit);
                P2C_CHECK(acut.score <= alpha);
                P2C_CHECK(acut.score == std::clamp(static_cast<int>(f_inc) + margin, -SCORE_MAX, SCORE_MAX));
                ++alpha_cuts;
            }

            // 3. Beta cut when beta <= v_fast - margin
            if (static_cast<int>(f_inc) - margin >= -7000) {
                const int beta = static_cast<int>(f_inc) - margin;
                bool hit = false;
                const EvalOutput bcut = ev.evaluate_lazy(pos.P, pos.O, pos.ply, beta - 1, beta, margin, hit);
                P2C_CHECK(hit);
                P2C_CHECK(bcut.score >= beta);
                P2C_CHECK(bcut.score == std::clamp(static_cast<int>(f_inc) - margin, -SCORE_MAX, SCORE_MAX));
                ++beta_cuts;
            }
        }
        P2C_CHECK(miss_checked == 200 && alpha_cuts > 150 && beta_cuts > 150 && fast_eq == 200);
        std::printf("[PASS] E1-3B evaluate_lazy (miss=200 bit-exact, alpha_cuts=%d, beta_cuts=%d) & fast_score==stateless_fast\n",
                    alpha_cuts, beta_cuts);
    }

    // E5-A: 100k NEON mob16 parity + 50k eval, d1 pre-inv 0-unmake, & linear64 delta MO parity (stm=0/1)
    {
        auto w_e5 = std::make_shared<FusedNTupleEval::Weights>();
        w_e5->randomize(0xE5A00001ULL, false);
        FusedNTupleEval ev_e5(w_e5, true);
        FusedNTupleEval ev_e5_lin(w_e5, false);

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
                P2C_CHECK(f_known[k] == f_ref[k]);
                P2C_CHECK(f_auto[k]  == f_ref[k]);
            }
        }

        // 2. 50,000 positions: chunked-PRFM eval + pre-inverted d1_child(c_moves) + linear64 delta MO (stm=0/1)
        size_t checked_d1 = 0;
        const size_t n_eval = std::min<size_t>(50000, positions.size());
        for (size_t i = 0; i < n_eval; ++i) {
            const auto& pos = positions[i];
            const uint64_t mP = bb::get_moves(pos.P, pos.O);

            if ((i & 1u) == 0u) {
                ev_e5.reset(pos.P, pos.O);
                ev_e5_lin.reset(pos.P, pos.O);
            } else {
                ev_e5.reset(pos.O, pos.P);
                ev_e5.make_pass();
                ev_e5_lin.reset(pos.O, pos.P);
                ev_e5_lin.make_pass();
            }

            const EvalOutput e_base = ev_e5.evaluate(pos.P, pos.O, pos.ply);
            const EvalOutput e_mP   = ev_e5.evaluate_with_moves(pos.P, pos.O, pos.ply, mP);
            const EvalOutput e_ref  = ev_e5.evaluate_scalar_ref(pos.P, pos.O, pos.ply);
            P2C_CHECK(e_base.score == e_ref.score && e_base.sigma == e_ref.sigma);
            P2C_CHECK(e_mP.score   == e_ref.score && e_mP.sigma   == e_ref.sigma);

            if (mP != 0ULL) {
                FusedNTupleEval::PreInvertedState d1_st{};
                ev_e5.prepare_d1_state(d1_st);

                const int sq = bb::ctz(mP);
                const uint64_t fl = bb::calc_flip(pos.P, pos.O, sq);
                const uint64_t cP = pos.O ^ fl;
                const uint64_t cO = pos.P ^ fl ^ (1ULL << sq);
                const uint64_t c_moves = bb::get_moves(cP, cO);
                const int cply = std::min(pos.ply + 1, 59);

                const EvalOutput e_d1 = ev_e5.evaluate_d1_child(
                    d1_st, sq, fl, cP, cO, cply, -SCORE_MAX, SCORE_MAX, 0, false, c_moves
                );
                const int16_t lin64 = ev_e5.eval_linear64_delta_neon(d1_st, sq, fl, cply);

                const uint8_t saved_stm = ev_e5.stm();
                uint16_t saved_idx[FusedNTupleEval::kNumPatterns];
                std::memcpy(saved_idx, ev_e5.raw_indices(), sizeof(saved_idx));

                ev_e5.make_move(pos.P, pos.O, sq, fl);
                const EvalOutput e_inc = ev_e5.evaluate_scalar_ref(cP, cO, cply);
                ev_e5.unmake_move(pos.P, pos.O, sq, fl);

                ev_e5_lin.make_move(pos.P, pos.O, sq, fl);
                const EvalOutput e_lin_ref = ev_e5_lin.evaluate_scalar_ref(cP, cO, cply);
                ev_e5_lin.unmake_move(pos.P, pos.O, sq, fl);

                P2C_CHECK(e_d1.score == e_inc.score && e_d1.sigma == e_inc.sigma);
                P2C_CHECK(lin64 == e_lin_ref.score);
                P2C_CHECK(ev_e5.stm() == saved_stm);
                P2C_CHECK(std::memcmp(ev_e5.raw_indices(), saved_idx, sizeof(saved_idx)) == 0);
                ++checked_d1;
            }
        }
        P2C_CHECK(checked_d1 > 40000);
        std::printf("[PASS] Phase E5-A mob16 (%zu pos) + chunked-PRFM eval, d1 pre-inv & linear64 delta MO (%zu children, stm=0/1 exact)\n",
                    n_mob, checked_d1);
    }

    test_eofm_all(positions);
    test_egmo_v2(positions);
    test_egmo_v3(positions);
    test_mid_mo_v1(positions);
    test_p2core_eval(positions);

    // P2Core-60 (60-stage) init, symmetrize, save/load, NEON vs scalar, and d=2->d=1 exact match
    {
        auto w60 = std::make_shared<P2CoreEval::Weights>(P2CoreEval::kMaxStages);
        P2C_CHECK(w60->num_stages() == 60);
        Rng64 rng60(0x6060C0DEULL);
        for (int st = 0; st < 60; ++st) {
            auto& tab = w60->stages[static_cast<size_t>(st)];
            tab.linear_bias = static_cast<int32_t>((st - 30) * 16);
            for (int k = 0; k < 256; ++k) {
                const uint32_t idx = static_cast<uint32_t>(rng60.next() % P2CoreEval::kTotalStates);
                tab.w[idx] = static_cast<int16_t>(static_cast<int64_t>(rng60.next() % 1025ULL) - 512);
            }
        }
        w60->symmetrize();
        const std::string p60 = "/tmp/p2c_test_p2core60.p2z";
        P2C_CHECK(w60->save(p60));
        auto w60_rel = std::make_shared<P2CoreEval::Weights>();
        P2C_CHECK(w60_rel->load(p60) && w60_rel->num_stages() == 60);
        std::remove(p60.c_str());

        P2CoreEval ev60(w60_rel, false, false);
        P2CoreEval ev60_ref(w60, false, false);
        for (size_t i = 0; i < 200u && i < positions.size(); ++i) {
            const auto& pos = positions[i];
            ev60.reset(pos.P, pos.O);
            const EvalOutput eo_inc = ev60.evaluate(pos.P, pos.O, pos.ply);
            const EvalOutput eo_ref = ev60_ref.evaluate_stateless_fast(pos.P, pos.O, pos.ply);
            P2C_CHECK(eo_inc.score == eo_ref.score);

            const uint64_t mP = bb::get_moves(pos.P, pos.O);
            if (mP != 0ULL) {
                P2CoreEval::PreInvertedState e2{};
                ev60.prepare_d2_state(e2);
                const int sq = bb::ctz(mP);
                const uint64_t fl = bb::calc_flip(pos.P, pos.O, sq);
                const uint64_t cP = pos.O ^ fl;
                const uint64_t cO = pos.P ^ fl ^ (1ULL << sq);
                const int cply = std::min(pos.ply + 1, 59);
                P2CoreEval::PreInvertedState d1_st{};
                ev60.compute_d2_to_d1_state(e2, sq, fl, d1_st);
                const uint64_t cm = bb::get_moves(cP, cO);
                if (cm != 0ULL) {
                    const int sq2 = bb::ctz(cm);
                    const uint64_t fl2 = bb::calc_flip(cP, cO, sq2);
                    const uint64_t gcP = cO ^ fl2;
                    const uint64_t gcO = cP ^ fl2 ^ (1ULL << sq2);
                    const int gcply = std::min(cply + 1, 59);
                    const int16_t d1_sc = ev60.evaluate_d1_child(
                        d1_st, sq2, fl2, gcP, gcO, gcply, -SCORE_MAX, SCORE_MAX, 0, false
                    ).score;
                    const int16_t ref_sc = ev60_ref.evaluate_stateless_fast(gcP, gcO, gcply).score;
                    P2C_CHECK(d1_sc == ref_sc);
                }
            }
        }
        std::printf("[PASS] P2Core-60 (60-stage init, symmetrize, save/load, NEON==scalar, d2->d1 exact)\n");
    }


    // Phase E14-A: P2CoreV2Eval (60st, CornerCross10 + MidWedge10 + Surplus[65] + split VarStageTable)
    {
        using p2c::eval::P2CoreV2Eval;
        static_assert(sizeof(P2CoreV2Eval::StageTable) % 64u == 0u, "P2CoreV2 StageTable 64B align");
        static_assert(sizeof(P2CoreV2Eval::StageTable) < 960u * 1024u, "P2CoreV2 StageTable < 960 KiB L2");
        static_assert(sizeof(P2CoreV2Eval::VarStageTable) % 64u == 0u, "P2CoreV2 VarStageTable 64B align");

        auto wv2 = std::make_shared<P2CoreV2Eval::Weights>(P2CoreV2Eval::kMaxStages);
        P2C_CHECK(wv2->num_stages() == 60);
        P2C_CHECK(wv2->var_stages.size() == 60u);
        Rng64 rngv2(0xE14A0002ULL);
        for (int st = 0; st < 60; ++st) {
            auto& tab = wv2->stages[static_cast<size_t>(st)];
            tab.linear_bias = static_cast<int32_t>((st - 30) * 19);
            for (int dp = 0; dp < P2CoreV2Eval::kSurplusStates; ++dp) {
                tab.surplus[dp] = static_cast<int16_t>((dp - 32) * 37 + (st - 30) * 5);
            }
            for (int k = 0; k < 512; ++k) {
                const uint32_t idx = static_cast<uint32_t>(rngv2.next() % P2CoreV2Eval::kTotalStates);
                tab.w[idx] = static_cast<int16_t>(static_cast<int64_t>(rngv2.next() % 1025ULL) - 512);
            }
            tab.nl_enabled = 1u;
            for (int j = 0; j < P2CoreV2Eval::kNlHidden; ++j) {
                tab.nl_b1[j] = static_cast<int32_t>(static_cast<int64_t>(rngv2.next() % 1025ULL) - 512);
                tab.nl_w2[j] = static_cast<int16_t>(static_cast<int64_t>(rngv2.next() % 257ULL) - 128);
                for (int g = 0; g < P2CoreV2Eval::kNumGroups; ++g) {
                    tab.nl_w1[j][g] = static_cast<int16_t>(static_cast<int64_t>(rngv2.next() % 257ULL) - 128);
                }
            }
            auto& vtab = wv2->var_stages[static_cast<size_t>(st)];
            for (int k = 0; k < 256; ++k) {
                const uint32_t vi = static_cast<uint32_t>(rngv2.next() % P2CoreV2Eval::kVarStates);
                vtab.var[vi] = static_cast<uint8_t>(1u + (rngv2.next() % 120u));
            }
        }
        wv2->symmetrize();

        // Save/load version=2 round-trip + cross-version rejection (v1 <-> v2)
        const std::string pv2 = "/tmp/p2c_test_p2core_v2_60.p2z";
        const std::string pv1 = "/tmp/p2c_test_p2core_v1_tmp.p2z";
        P2C_CHECK(wv2->save(pv2));
        auto wv2_rel = std::make_shared<P2CoreV2Eval::Weights>();
        P2C_CHECK(wv2_rel->load(pv2) && wv2_rel->num_stages() == 60);
        // v1 must reject v2 file
        {
            auto wv1_bad = std::make_shared<P2CoreEval::Weights>();
            P2C_CHECK(!wv1_bad->load(pv2));
            auto wv1_ok = std::make_shared<P2CoreEval::Weights>();
            P2C_CHECK(wv1_ok->save(pv1));
            auto wv2_bad = std::make_shared<P2CoreV2Eval::Weights>();
            P2C_CHECK(!wv2_bad->load(pv1));
        }
        std::remove(pv2.c_str());
        std::remove(pv1.c_str());

        // D4 symmetry check (8 rotations/reflections) with non-zero surplus[65]
        P2CoreV2Eval ev_full(wv2_rel, true, true);
        P2CoreV2Eval ev_lin(wv2_rel, false, false);
        for (size_t i = 0; i < 200u && i < positions.size(); ++i) {
            const auto& pos = positions[i];
            const EvalOutput ref0 = ev_full.evaluate_stateless(pos.P, pos.O, pos.ply);
            for (int sym = 1; sym < 8; ++sym) {
                const uint64_t sP = transform_bb(pos.P, sym);
                const uint64_t sO = transform_bb(pos.O, sym);
                const EvalOutput eo = ev_full.evaluate_stateless(sP, sO, pos.ply);
                P2C_CHECK(eo.score == ref0.score && eo.sigma == ref0.sigma);
            }
        }

        // 1,000 random boards: all legal moves, pass, d=2->d=1 chain, bit-exact across all paths
        size_t v2_checks = 0;
        const size_t n_pos = std::min<size_t>(1000u, positions.size());
        for (size_t i = 0; i < n_pos; ++i) {
            const auto& pos = positions[i];
            ev_full.reset(pos.P, pos.O);
            ev_lin.reset(pos.P, pos.O);

            const EvalOutput eo_f_inc  = ev_full.evaluate(pos.P, pos.O, pos.ply);
            const EvalOutput eo_f_stat = ev_full.evaluate_stateless(pos.P, pos.O, pos.ply);
            const EvalOutput eo_l_inc  = ev_lin.evaluate(pos.P, pos.O, pos.ply);
            const EvalOutput eo_l_fast = ev_lin.evaluate_stateless_fast(pos.P, pos.O, pos.ply);
            P2C_CHECK(eo_f_inc.score == eo_f_stat.score && eo_f_inc.sigma == eo_f_stat.sigma);
            P2C_CHECK(eo_l_inc.score == eo_l_fast.score);
            ++v2_checks;

            // Pass / unmake_pass exactness
            ev_full.make_pass();
            const EvalOutput eo_pass = ev_full.evaluate(pos.O, pos.P, pos.ply);
            const EvalOutput eo_pass_ref = ev_full.evaluate_stateless(pos.O, pos.P, pos.ply);
            P2C_CHECK(eo_pass.score == eo_pass_ref.score && eo_pass.sigma == eo_pass_ref.sigma);
            ev_full.unmake_pass();
            P2C_CHECK(ev_full.evaluate(pos.P, pos.O, pos.ply).score == eo_f_inc.score);

            // All legal moves: d1_child, eval_mo_delta_neon, make_move/unmake_move, and d2->d1 chain
            const uint64_t mP = bb::get_moves(pos.P, pos.O);
            if (mP != 0ULL) {
                P2CoreV2Eval::PreInvertedState d1_f{}, d1_l{}, e2_l{};
                ev_full.prepare_d1_state(d1_f);
                ev_lin.prepare_d1_state(d1_l);
                ev_lin.prepare_d2_state(e2_l);

                uint64_t mm = mP;
                int child_tested_d2 = 0;
                while (mm) {
                    const int sq = bb::ctz(mm);
                    mm &= (mm - 1ULL);
                    const uint64_t fl = bb::calc_flip(pos.P, pos.O, sq);
                    const uint64_t cP = pos.O ^ fl;
                    const uint64_t cO = pos.P ^ fl ^ (1ULL << sq);
                    const int cply = std::min(pos.ply + 1, 59);

                    const int16_t d1_sc_f = ev_full.evaluate_d1_child(d1_f, sq, fl, cP, cO, cply, -SCORE_MAX, SCORE_MAX, 0, false).score;
                    const int16_t ref_f   = ev_full.evaluate_stateless(cP, cO, cply).score;
                    P2C_CHECK(d1_sc_f == ref_f);

                    const int16_t d1_sc_l = ev_lin.evaluate_d1_child(d1_l, sq, fl, cP, cO, cply, -SCORE_MAX, SCORE_MAX, 0, false).score;
                    const int16_t mo_sc   = ev_lin.eval_mo_delta_neon(d1_l, sq, fl, cply);
                    const int16_t ref_l   = ev_lin.evaluate_stateless_fast(cP, cO, cply).score;
                    P2C_CHECK(d1_sc_l == ref_l);
                    P2C_CHECK(mo_sc   == ref_l);

                    ev_full.make_move(pos.P, pos.O, sq, fl);
                    const EvalOutput inc_c = ev_full.evaluate(cP, cO, cply);
                    const EvalOutput ref_c = ev_full.evaluate_stateless(cP, cO, cply);
                    P2C_CHECK(inc_c.score == ref_c.score && inc_c.sigma == ref_c.sigma);
                    ev_full.unmake_move(pos.P, pos.O, sq, fl);
                    ++v2_checks;

                    if (child_tested_d2 < 2) {
                        ++child_tested_d2;
                        P2CoreV2Eval::PreInvertedState d1_from_d2{};
                        ev_lin.compute_d2_to_d1_state(e2_l, sq, fl, d1_from_d2);
                        const uint64_t cm = bb::get_moves(cP, cO);
                        if (cm != 0ULL) {
                            const int sq2 = bb::ctz(cm);
                            const uint64_t fl2 = bb::calc_flip(cP, cO, sq2);
                            const uint64_t gcP = cO ^ fl2;
                            const uint64_t gcO = cP ^ fl2 ^ (1ULL << sq2);
                            const int gcply = std::min(cply + 1, 59);
                            const int16_t d2d1_sc = ev_lin.evaluate_d1_child(d1_from_d2, sq2, fl2, gcP, gcO, gcply, -SCORE_MAX, SCORE_MAX, 0, false).score;
                            const int16_t gc_ref  = ev_lin.evaluate_stateless_fast(gcP, gcO, gcply).score;
                            P2C_CHECK(d2d1_sc == gc_ref);
                            ++v2_checks;
                        }
                    }
                }
                P2C_CHECK(ev_full.evaluate(pos.P, pos.O, pos.ply).score == eo_f_inc.score);
            }
        }
        std::printf("[PASS] P2CoreV2-60 (%.2f KiB/stage hot, split var, CornerCross10+MidWedge10+Surplus[65], D4/save-load/d1/d2->d1/MO exact, %zu checks)\n",
                    static_cast<double>(sizeof(P2CoreV2Eval::StageTable)) / 1024.0, v2_checks);
        {
            uint64_t srng2 = 0x51A20002ULL;
            for (size_t i = 0; i < 10000u; ++i) {
                uint64_t bP = 0ULL, bO = 0ULL;
                int ply = 0;
                if (i < positions.size()) {
                    bP = positions[i].P; bO = positions[i].O; ply = positions[i].ply;
                } else {
                    srng2 = srng2 * 6364136223846793005ULL + 1442695040888963407ULL;
                    const uint64_t r1 = srng2;
                    srng2 = srng2 * 6364136223846793005ULL + 1442695040888963407ULL;
                    const uint64_t r2 = srng2;
                    bP = r1 & r2;
                    bO = (~r1) & r2;
                    ply = std::clamp(60 - (64 - bb::popcount(bP | bO)), 0, 59);
                }
                const EvalOutput ef = ev_full.evaluate_stateless(bP, bO, ply);
                const EvalOutput sf = ev_full.evaluate_scalar_ref(bP, bO, ply);
                P2C_CHECK(ef.score == sf.score && ef.sigma == sf.sigma);
                const EvalOutput el = ev_lin.evaluate_stateless(bP, bO, ply);
                const EvalOutput sl = ev_lin.evaluate_scalar_ref(bP, bO, ply);
                P2C_CHECK(el.score == sl.score && el.sigma == sl.sigma);
            }
        }
    }

    // Phase E18-A: Copy-on-Make 8-Q ply stack (6-ply make/pass/unmake), fused out_nf,
    // evaluate_score_only, eval_score_from_d2_state, EGMO v2/v3 direct lane extract, popcount_corners
    {
        auto w2 = std::make_shared<P2CoreV2Eval::Weights>(P2CoreV2Eval::kMaxStages);
        Rng64 mrng(0xE18A0001ULL);
        for (int st = 0; st < P2CoreV2Eval::kMaxStages; ++st) {
            auto& tab = w2->stages[static_cast<size_t>(st)];
            tab.linear_bias = static_cast<int32_t>((st - 30) * 13);
            for (int dp = 0; dp < P2CoreV2Eval::kSurplusStates; ++dp) {
                tab.surplus[dp] = static_cast<int16_t>((dp - 32) * 29 + (st - 30) * 3);
            }
            for (int k = 0; k < 512; ++k) {
                const uint32_t idx = static_cast<uint32_t>(mrng.next() % P2CoreV2Eval::kTotalStates);
                tab.w[idx] = static_cast<int16_t>(static_cast<int64_t>(mrng.next() % 1025ULL) - 512);
            }
            tab.nl_enabled = 1u;
            for (int j = 0; j < P2CoreV2Eval::kNlHidden; ++j) {
                tab.nl_b1[j] = static_cast<int32_t>(static_cast<int64_t>(mrng.next() % 1025ULL) - 512);
                tab.nl_w2[j] = static_cast<int16_t>(static_cast<int64_t>(mrng.next() % 257ULL) - 128);
                for (int g = 0; g < P2CoreV2Eval::kNumGroups; ++g) {
                    tab.nl_w1[j][g] = static_cast<int16_t>(static_cast<int64_t>(mrng.next() % 257ULL) - 128);
                }
            }
            auto& vtab = w2->var_stages[static_cast<size_t>(st)];
            for (int k = 0; k < 256; ++k) {
                const uint32_t vi = static_cast<uint32_t>(mrng.next() % P2CoreV2Eval::kVarStates);
                vtab.var[vi] = static_cast<uint8_t>(1u + (mrng.next() % 120u));
            }
        }
        w2->symmetrize();
        P2CoreV2Eval ev_sig(w2, true, true);
        P2CoreV2Eval ev_nosig(w2, true, false);
        P2CoreV2Eval ev_lin(w2, false, false);

        EndgameMoEval mo_v2;
        mo_v2.version = 2;
        mo_v2.weights_v2.resize(static_cast<size_t>(EndgameMoEval::kV2NumStages) * EndgameMoEval::kV2NumStates);
        for (auto& v : mo_v2.weights_v2) v = static_cast<int8_t>(static_cast<int>(mrng.next() % 121) - 60);
        for (int s = 0; s < EndgameMoEval::kV2NumStages; ++s) mo_v2.bias_v2[s] = static_cast<int32_t>(s * 5 - 10);

        EndgameMoEval mo_v3;
        mo_v3.version = 3;
        mo_v3.num_stages_v3 = 2;
        mo_v3.weights_v3.resize(static_cast<size_t>(2) * EndgameMoEval::kV3NumStates);
        for (auto& v : mo_v3.weights_v3) v = static_cast<int8_t>(static_cast<int>(mrng.next() % 121) - 60);
        mo_v3.bias_v3[0] = -7;
        mo_v3.bias_v3[1] = 11;

        size_t e18a_checks = 0;
        const size_t n_boards = std::min<size_t>(500, positions.size());
        for (size_t i = 0; i < n_boards; ++i) {
            const auto& pos = positions[i];
            // popcount_corners & get_weighted_potential_mobility bit-exact
            constexpr uint64_t kC = 0x8100000000000081ULL;
            P2C_CHECK(bb::popcount_corners(pos.P) == __builtin_popcountll(pos.P & kC));
            P2C_CHECK(bb::popcount_corners(pos.O) == __builtin_popcountll(pos.O & kC));
            const uint64_t pot = bb::get_potential_mobility_bb(pos.P, pos.O);
            P2C_CHECK(bb::get_weighted_potential_mobility(pos.P, pos.O) ==
                   __builtin_popcountll(pot) + __builtin_popcountll(pot & kC));

            ev_sig.reset(pos.P, pos.O);
            ev_nosig.reset(pos.P, pos.O);
            ev_lin.reset(pos.P, pos.O);

            const EvalOutput ref_sig = ev_sig.evaluate_stateless(pos.P, pos.O, pos.ply);
            const EvalOutput ref_nos = ev_nosig.evaluate_stateless(pos.P, pos.O, pos.ply);
            P2C_CHECK(ref_sig.score == ref_nos.score);
            P2C_CHECK(ev_sig.evaluate_score_only(pos.ply) == ref_sig.score);
            P2C_CHECK(ev_nosig.evaluate(pos.P, pos.O, pos.ply).score == ref_nos.score);
            P2C_CHECK(ev_nosig.evaluate(pos.P, pos.O, pos.ply).sigma == 0u);

            P2CoreV2Eval::PreInvertedState d2_st{};
            ev_sig.prepare_d2_state(d2_st);
            P2C_CHECK(ev_sig.eval_score_from_d2_state(pos.ply, d2_st) == ref_sig.score);
            ++e18a_checks;

            // 6-ply make_move / make_pass / unmake_pass / unmake_move stack round-trip
            struct StepRec { uint64_t P, O, fl; int sq; bool is_pass; };
            std::vector<StepRec> path;
            uint64_t curP = pos.P, curO = pos.O;
            int cur_ply = pos.ply;
            for (int depth = 0; depth < 6; ++depth) {
                const uint64_t m = bb::get_moves(curP, curO);
                if (m == 0ULL) {
                    if (bb::get_moves(curO, curP) == 0ULL) break;
                    ev_sig.make_pass();
                    ev_nosig.make_pass();
                    path.push_back(StepRec{curP, curO, 0ULL, -1, true});
                    std::swap(curP, curO);
                } else {
                    const int sq = bb::ctz(m);
                    const uint64_t fl = bb::calc_flip(curP, curO, sq);
                    ev_sig.make_move(curP, curO, sq, fl);
                    ev_nosig.make_move(curP, curO, sq, fl);
                    path.push_back(StepRec{curP, curO, fl, sq, false});
                    const uint64_t nP = curO ^ fl;
                    const uint64_t nO = curP ^ fl ^ (1ULL << sq);
                    curP = nP;
                    curO = nO;
                    cur_ply = std::min(59, cur_ply + 1);
                }
                const EvalOutput inc_s = ev_sig.evaluate(curP, curO, cur_ply);
                const EvalOutput ref_s = ev_sig.evaluate_stateless(curP, curO, cur_ply);
                P2C_CHECK(inc_s.score == ref_s.score && inc_s.sigma == ref_s.sigma);
                P2C_CHECK(ev_nosig.evaluate_score_only(cur_ply) == ref_s.score);
                ++e18a_checks;
            }
            for (auto it = path.rbegin(); it != path.rend(); ++it) {
                if (it->is_pass) {
                    ev_sig.unmake_pass();
                    ev_nosig.unmake_pass();
                } else {
                    ev_sig.unmake_move(it->P, it->O, it->sq, it->fl);
                    ev_nosig.unmake_move(it->P, it->O, it->sq, it->fl);
                }
            }
            const EvalOutput unwound = ev_sig.evaluate(pos.P, pos.O, pos.ply);
            P2C_CHECK(unwound.score == ref_sig.score && unwound.sigma == ref_sig.sigma);
            P2C_CHECK(ev_nosig.evaluate_score_only(pos.ply) == ref_sig.score);

            // EGMO v2 & v3 direct register extraction bit-exact check
            const uint64_t mP = bb::get_moves(pos.P, pos.O);
            if (mP != 0ULL) {
                const int emp = 64 - bb::popcount(pos.P | pos.O);
                EndgameMoEval::D1State v2_st{};
                EndgameMoEval::prepare_d1_state(pos.P, pos.O, v2_st);
                const auto v3_inv = EndgameMoEval::invert_v3(EndgameMoEval::init_state_v3(pos.P, pos.O));
                uint64_t mm = mP;
                while (mm) {
                    const int sq = bb::ctz(mm);
                    mm &= (mm - 1ULL);
                    const uint64_t fl = bb::calc_flip(pos.P, pos.O, sq);
                    const uint64_t cP = pos.O ^ fl;
                    const uint64_t cO = pos.P ^ fl ^ (1ULL << sq);
                    const int cemp = emp - 1;
                    P2C_CHECK(mo_v2.evaluate_d1_child(v2_st, sq, fl, cemp) == mo_v2.evaluate(cP, cO, cemp));
                    const auto c_v3 = EndgameMoEval::step_from_inv_v3(v3_inv, sq, fl);
                    P2C_CHECK(mo_v3.evaluate_state_v3(c_v3, cemp) == mo_v3.evaluate(cP, cO, cemp));
                    ++e18a_checks;
                }
            }
        }
        std::printf("[PASS] Phase E18-A bit-exact (500 boards, 6-ply stack, fused out_nf, score_only, d2_state, EGMO v2/v3, %zu checks)\n",
                    e18a_checks);
    }


    // Phase E20: P2CoreV3Eval (16 types / 64 inst / 800,442 states / mixed i8+i16 814.125 KiB L2,
    // 3 global features + D4-equivariant 4-quadrant bilinear residual head)
    {
        using p2c::eval::P2CoreV3Eval;
        using p2c::eval::EvalOutput;
        static_assert(sizeof(P2CoreV3Eval::StageTable) == 833664u, "StageTableV3 must be 833,664 B (814.125 KiB)");
        static_assert(alignof(P2CoreV3Eval::StageTable) >= 64u, "StageTableV3 must be 64B aligned");
        static_assert(P2CoreV3Eval::kNumTypes == 16);
        static_assert(P2CoreV3Eval::kNumPatterns == 64);
        static_assert(P2CoreV3Eval::kTotalStates == 800442);
        static_assert(P2CoreV3Eval::kV3NumI8States == 767637);
        static_assert(P2CoreV3Eval::kV3NumI16States == 32805);

        auto w3 = std::make_shared<P2CoreV3Eval::Weights>(P2CoreV3Eval::kMaxStages);
        Rng64 mrng(0xE2000001ULL);
        for (int st = 0; st < P2CoreV3Eval::kMaxStages; ++st) {
            auto& tab = w3->stages[static_cast<size_t>(st)];
            tab.linear_bias = static_cast<int32_t>((st - 30) * 17);
            for (int dp = 0; dp < P2CoreV3Eval::kSurplusStates; ++dp) {
                tab.surplus[dp] = static_cast<int16_t>((dp - 32) * 23 + (st - 30) * 2);
            }
            for (int pm = 0; pm < P2CoreV3Eval::kParityStates; ++pm) {
                tab.parity_lut[pm] = static_cast<int16_t>(static_cast<int64_t>(mrng.next() % 401ULL) - 200);
            }
            for (int m = 0; m < P2CoreV3Eval::kPotMobStates; ++m) {
                tab.potmob_diff[m] = static_cast<int16_t>((m - 32) * 19 + (st & 3) * 5);
            }
            for (int e = 0; e < P2CoreV3Eval::kEdgeStabStates; ++e) {
                tab.edge_stab_diff[e] = static_cast<int16_t>((e - 16) * 31 - (st & 3) * 3);
            }
            for (int idx = 0; idx < P2CoreV3Eval::kV3NumI8States; ++idx) {
                tab.w_i8[idx] = static_cast<int8_t>(static_cast<int>((static_cast<uint32_t>(idx * 2654435761u + st * 97u) >> 24) % 121u) - 60);
            }
            for (int idx = 0; idx < P2CoreV3Eval::kV3NumI16States; ++idx) {
                tab.w_i16[idx] = static_cast<int16_t>(static_cast<int>((static_cast<uint32_t>(idx * 2246822519u + st * 131u) >> 20) % 1025u) - 512);
            }
            tab.qb_enabled = 1u;
            for (int k = 0; k < P2CoreV3Eval::kQuadBilinearDim; ++k) {
                tab.qb_w[k] = static_cast<float>(static_cast<int64_t>(mrng.next() % 81ULL) - 40) * 0.001f;
            }
            auto& vtab = w3->var_stages[static_cast<size_t>(st)];
            for (int k = 0; k < 512; ++k) {
                const uint32_t vi = static_cast<uint32_t>(mrng.next() % P2CoreV3Eval::kVarStates);
                vtab.var[vi] = static_cast<uint8_t>(1u + (mrng.next() % 120u));
            }
        }
        w3->symmetrize();

        // Save / load round-trip + FNV-1a corruption rejection
        const std::string p2z_v3 = "/tmp/p2c_test_p2core_v3.p2z";
        P2C_CHECK(w3->save(p2z_v3));
        auto w3_rel = std::make_shared<P2CoreV3Eval::Weights>();
        P2C_CHECK(w3_rel->load(p2z_v3));
        P2C_CHECK(w3_rel->num_stages() == P2CoreV3Eval::kMaxStages);
        for (int st = 0; st < P2CoreV3Eval::kMaxStages; ++st) {
            P2C_CHECK(std::memcmp(&w3->stages[static_cast<size_t>(st)],
                               &w3_rel->stages[static_cast<size_t>(st)],
                               sizeof(P2CoreV3Eval::StageTable)) == 0);
            P2C_CHECK(std::memcmp(w3->var_ptr(st), w3_rel->var_ptr(st), P2CoreV3Eval::kVarStates) == 0);
        }
        {
            std::fstream fs(p2z_v3, std::ios::in | std::ios::out | std::ios::binary);
            P2C_CHECK(static_cast<bool>(fs));
            fs.seekg(128);
            char c = 0;
            fs.read(&c, 1);
            c ^= 0x3C;
            fs.seekp(128);
            fs.write(&c, 1);
            fs.flush();
        }
        auto w3_bad = std::make_shared<P2CoreV3Eval::Weights>();
        P2C_CHECK(!w3_bad->load(p2z_v3));
        std::remove(p2z_v3.c_str());

        P2CoreV3Eval ev_full(w3_rel, true, false);
        P2CoreV3Eval ev_lin(w3_rel, false, false);
        P2CoreV3Eval ev_sig(w3_rel, true, true);

        size_t v3_checks = 0;
        size_t qb_diff_cnt = 0;
        const size_t n_boards = std::min<size_t>(500u, positions.size());
        for (size_t i = 0; i < n_boards; ++i) {
            const auto& pos = positions[i];
            const EvalOutput ref_f    = ev_full.evaluate_stateless(pos.P, pos.O, pos.ply);
            const EvalOutput ref_l    = ev_lin.evaluate_stateless(pos.P, pos.O, pos.ply);
            const EvalOutput ref_fast = ev_lin.evaluate_stateless_fast(pos.P, pos.O, pos.ply);
            const EvalOutput ref_s    = ev_sig.evaluate_stateless(pos.P, pos.O, pos.ply);
            P2C_CHECK(ref_f.score == ref_s.score);
            P2C_CHECK(ref_f.sigma == 0u);
            if (ref_f.score != ref_l.score) ++qb_diff_cnt;

            // Exact 8-way D4 invariance (linear + global features + 4-quadrant bilinear + sigma)
            for (int sym = 0; sym < 8; ++sym) {
                const uint64_t Ps = transform_bb(pos.P, sym);
                const uint64_t Os = transform_bb(pos.O, sym);
                const EvalOutput ef    = ev_full.evaluate_stateless(Ps, Os, pos.ply);
                const EvalOutput el    = ev_lin.evaluate_stateless(Ps, Os, pos.ply);
                const EvalOutput efast = ev_lin.evaluate_stateless_fast(Ps, Os, pos.ply);
                const EvalOutput es    = ev_sig.evaluate_stateless(Ps, Os, pos.ply);
                P2C_CHECK(ef.score == ref_f.score && ef.sigma == 0u);
                P2C_CHECK(el.score == ref_l.score && el.sigma == 0u);
                P2C_CHECK(efast.score == ref_fast.score && efast.sigma == 0u);
                P2C_CHECK(es.score == ref_s.score && es.sigma == ref_s.sigma);
                ++v3_checks;
            }

            // Incremental / d1 / d2->d1 / MO / score_only / 6-ply make/pass/unmake bit-exactness
            ev_full.reset(pos.P, pos.O);
            ev_lin.reset(pos.P, pos.O);
            ev_sig.reset(pos.P, pos.O);
            P2C_CHECK(ev_full.evaluate(pos.P, pos.O, pos.ply).score == ref_f.score);
            P2C_CHECK(ev_full.evaluate_score_only(pos.ply) == ref_f.score);
            P2C_CHECK(ev_lin.evaluate(pos.P, pos.O, pos.ply).score == ref_l.score);
            P2C_CHECK(ev_sig.evaluate(pos.P, pos.O, pos.ply).score == ref_s.score);
            P2C_CHECK(ev_sig.evaluate(pos.P, pos.O, pos.ply).sigma == ref_s.sigma);

            P2CoreV3Eval::PreInvertedState d2_st{};
            ev_full.prepare_d2_state(d2_st);
            P2C_CHECK(ev_full.eval_score_from_d2_state(pos.ply, d2_st) == ref_f.score);

            const uint64_t mP = bb::get_moves(pos.P, pos.O);
            if (mP != 0ULL) {
                P2CoreV3Eval::PreInvertedState d1_st{};
                ev_full.prepare_d1_state(d1_st);
                const int sq = bb::ctz(mP);
                const uint64_t fl = bb::calc_flip(pos.P, pos.O, sq);
                const uint64_t cP = pos.O ^ fl;
                const uint64_t cO = pos.P ^ fl ^ (1ULL << sq);
                const int cply = std::min(59, pos.ply + 1);

                const EvalOutput e_d1_f = ev_full.evaluate_d1_child(d1_st, sq, fl, cP, cO, cply, -SCORE_MAX, SCORE_MAX, 0, false);
                const EvalOutput e_d1_l = ev_lin.evaluate_d1_child(d1_st, sq, fl, cP, cO, cply, -SCORE_MAX, SCORE_MAX, 0, false);
                const int16_t mo_sc = ev_full.eval_mo_delta_neon(d1_st, sq, fl, cply);
                P2C_CHECK(e_d1_f.score == ev_full.evaluate_stateless(cP, cO, cply).score && e_d1_f.sigma == 0u);
                P2C_CHECK(e_d1_l.score == ev_lin.evaluate_stateless(cP, cO, cply).score && e_d1_l.sigma == 0u);
                P2C_CHECK(mo_sc == ev_full.evaluate_stateless_fast(cP, cO, cply).score);

                P2CoreV3Eval::PreInvertedState d1_from_d2{};
                ev_full.compute_d2_to_d1_state(d2_st, sq, fl, d1_from_d2);
                const uint64_t cm = bb::get_moves(cP, cO);
                if (cm != 0ULL) {
                    const int sq2 = bb::ctz(cm);
                    const uint64_t fl2 = bb::calc_flip(cP, cO, sq2);
                    const uint64_t gcP = cO ^ fl2;
                    const uint64_t gcO = cP ^ fl2 ^ (1ULL << sq2);
                    const int gcply = std::min(59, cply + 1);
                    const EvalOutput e_gc = ev_full.evaluate_d1_child(d1_from_d2, sq2, fl2, gcP, gcO, gcply, -SCORE_MAX, SCORE_MAX, 0, false);
                    P2C_CHECK(e_gc.score == ev_full.evaluate_stateless(gcP, gcO, gcply).score);
                    ++v3_checks;
                }
            }

            // 6-ply make/pass/unmake stack round-trip
            struct StepRec { uint64_t P, O, fl; int sq; bool is_pass; };
            std::vector<StepRec> path;
            uint64_t curP = pos.P, curO = pos.O;
            int cur_ply = pos.ply;
            for (int depth = 0; depth < 6; ++depth) {
                const uint64_t m = bb::get_moves(curP, curO);
                if (m == 0ULL) {
                    if (bb::get_moves(curO, curP) == 0ULL) break;
                    ev_full.make_pass();
                    ev_sig.make_pass();
                    path.push_back(StepRec{curP, curO, 0ULL, -1, true});
                    std::swap(curP, curO);
                } else {
                    const int sq = bb::ctz(m);
                    const uint64_t fl = bb::calc_flip(curP, curO, sq);
                    ev_full.make_move(curP, curO, sq, fl);
                    ev_sig.make_move(curP, curO, sq, fl);
                    path.push_back(StepRec{curP, curO, fl, sq, false});
                    const uint64_t nP = curO ^ fl;
                    const uint64_t nO = curP ^ fl ^ (1ULL << sq);
                    curP = nP;
                    curO = nO;
                    cur_ply = std::min(59, cur_ply + 1);
                }
                const EvalOutput inc_f = ev_full.evaluate(curP, curO, cur_ply);
                const EvalOutput st_f  = ev_full.evaluate_stateless(curP, curO, cur_ply);
                const EvalOutput inc_s = ev_sig.evaluate(curP, curO, cur_ply);
                const EvalOutput st_s  = ev_sig.evaluate_stateless(curP, curO, cur_ply);
                P2C_CHECK(inc_f.score == st_f.score && ev_full.evaluate_score_only(cur_ply) == st_f.score);
                P2C_CHECK(inc_s.score == st_s.score && inc_s.sigma == st_s.sigma);
                ++v3_checks;
            }
            for (auto it = path.rbegin(); it != path.rend(); ++it) {
                if (it->is_pass) { ev_full.unmake_pass(); ev_sig.unmake_pass(); }
                else { ev_full.unmake_move(it->P, it->O, it->sq, it->fl); ev_sig.unmake_move(it->P, it->O, it->sq, it->fl); }
            }
            P2C_CHECK(ev_full.evaluate_score_only(pos.ply) == ref_f.score);
            const EvalOutput unw = ev_sig.evaluate(pos.P, pos.O, pos.ply);
            P2C_CHECK(unw.score == ref_s.score && unw.sigma == ref_s.sigma);
        }
        P2C_CHECK(qb_diff_cnt > 100u);

        // 10,000-position pure-scalar reference bit-exactness + unsaturated QB verification for P2CoreV3Eval
        {
            uint64_t srng3 = 0x51A30003ULL;
            size_t unsat_qb = 0u, diff_fl = 0u;
            for (size_t i = 0; i < 10000u; ++i) {
                uint64_t bP = 0ULL, bO = 0ULL;
                int ply = 0;
                if (i < positions.size()) {
                    bP = positions[i].P; bO = positions[i].O; ply = positions[i].ply;
                } else {
                    srng3 = srng3 * 6364136223846793005ULL + 1442695040888963407ULL;
                    const uint64_t r1 = srng3;
                    srng3 = srng3 * 6364136223846793005ULL + 1442695040888963407ULL;
                    const uint64_t r2 = srng3;
                    bP = r1 & r2;
                    bO = (~r1) & r2;
                    ply = std::clamp(60 - (64 - bb::popcount(bP | bO)), 0, 59);
                }
                const EvalOutput ef = ev_full.evaluate_stateless(bP, bO, ply);
                const EvalOutput sf = ev_full.evaluate_scalar_ref(bP, bO, ply);
                P2C_CHECK(ef.score == sf.score && ef.sigma == sf.sigma);
                const EvalOutput el = ev_lin.evaluate_stateless(bP, bO, ply);
                const EvalOutput sl = ev_lin.evaluate_scalar_ref(bP, bO, ply);
                P2C_CHECK(el.score == sl.score && el.sigma == sl.sigma);
                const EvalOutput es = ev_sig.evaluate_stateless(bP, bO, ply);
                const EvalOutput ss = ev_sig.evaluate_scalar_ref(bP, bO, ply);
                P2C_CHECK(es.score == ss.score && es.sigma == ss.sigma);

                // Incremental reset + evaluate + evaluate_sigma_only + d1_child + 8-way D4 symmetry
                ev_full.reset(bP, bO);
                ev_sig.reset(bP, bO);
                const EvalOutput inc_f10k = ev_full.evaluate(bP, bO, ply);
                const EvalOutput inc_s10k = ev_sig.evaluate(bP, bO, ply);
                P2C_CHECK(inc_f10k.score == sf.score && inc_f10k.sigma == 0u);
                P2C_CHECK(inc_s10k.score == ss.score && inc_s10k.sigma == ss.sigma);
                P2C_CHECK(ev_sig.evaluate_sigma_only(ply) == ss.sigma);
                const uint64_t m10k = bb::get_moves(bP, bO);
                if (m10k != 0ULL) {
                    P2CoreV3Eval::PreInvertedState d1_f10k{}, d1_s10k{};
                    ev_full.prepare_d1_state(d1_f10k);
                    ev_sig.prepare_d1_state(d1_s10k);
                    const int sq = bb::ctz(m10k);
                    const uint64_t fl = bb::calc_flip(bP, bO, sq);
                    const uint64_t cP = bO ^ fl;
                    const uint64_t cO = bP ^ fl ^ (1ULL << sq);
                    const int cply = std::min(59, ply + 1);
                    const EvalOutput d1_ef = ev_full.evaluate_d1_child(d1_f10k, sq, fl, cP, cO, cply, -SCORE_MAX, SCORE_MAX, 0, false);
                    const EvalOutput d1_es = ev_sig.evaluate_d1_child(d1_s10k, sq, fl, cP, cO, cply, -SCORE_MAX, SCORE_MAX, 0, false);
                    const EvalOutput d1_ref = ev_sig.evaluate_scalar_ref(cP, cO, cply);
                    P2C_CHECK(d1_ef.score == d1_ref.score && d1_ef.sigma == 0u);
                    P2C_CHECK(d1_es.score == d1_ref.score && d1_es.sigma == 0u);
                }
                for (int sym = 0; sym < 8; ++sym) {
                    const uint64_t Ps = transform_bb(bP, sym);
                    const uint64_t Os = transform_bb(bO, sym);
                    const EvalOutput df = ev_full.evaluate_stateless(Ps, Os, ply);
                    const EvalOutput ds = ev_sig.evaluate_stateless(Ps, Os, ply);
                    P2C_CHECK(df.score == sf.score && df.sigma == 0u);
                    P2C_CHECK(ds.score == ss.score && ds.sigma == ss.sigma);
                }
                if (ef.score != el.score) ++diff_fl;
                uint16_t eff3[P2CoreV3Eval::kNumPatterns];
                P2CoreV3Eval::extract_indices(bP, bO, eff3);
                const auto& t3 = w3_rel->stages[static_cast<size_t>(ev_full.stage_idx(ply))];
                const int32_t qb_q3 = P2CoreV3Eval::eval_quad_bilinear_q3(
                    t3, eff3, P2CoreV3Eval::quad_parity_mask(bP, bO),
                    static_cast<uint8_t>(bb::popcount(bP)), static_cast<uint8_t>(bb::popcount(bO)));
                if (std::abs(qb_q3) < 12 * 1024) ++unsat_qb;
            }
            P2C_CHECK(unsat_qb > 5000u);
            P2C_CHECK(diff_fl > 1000u);
        }

        // Phase E22-B: 50,000 random non-overlapping boards exactness verification
        // for 9-op GPR quad_parity_mask, separable potmob_diff_idx, and 1 KiB LUT / NEON edge_stab_diff_idx
        {
            auto ref_quad_parity = [](uint64_t P, uint64_t O) noexcept -> uint8_t {
                constexpr uint64_t kQ0 = 0x000000000F0F0F0FULL;
                constexpr uint64_t kQ1 = 0x00000000F0F0F0F0ULL;
                constexpr uint64_t kQ2 = 0xF0F0F0F000000000ULL;
                constexpr uint64_t kQ3 = 0x0F0F0F0F00000000ULL;
                const uint64_t emp = ~(P | O);
                return static_cast<uint8_t>(
                    (bb::popcount(emp & kQ0) & 1)
                  | ((bb::popcount(emp & kQ1) & 1) << 1)
                  | ((bb::popcount(emp & kQ2) & 1) << 2)
                  | ((bb::popcount(emp & kQ3) & 1) << 3));
            };
            auto ref_potmob_diff = [](uint64_t P, uint64_t O) noexcept -> uint8_t {
                const int cnt_P = bb::popcount(bb::get_potential_mobility_bb(P, O));
                const int cnt_O = bb::popcount(bb::get_potential_mobility_bb(O, P));
                return static_cast<uint8_t>(std::clamp(cnt_P - cnt_O + 32, 0, 64));
            };
            auto ref_edge_cnt_side = [](uint64_t P, uint64_t O) noexcept -> int {
                auto edge_line = [](uint8_t pe, uint8_t oe) noexcept -> int {
                    if (static_cast<uint8_t>(pe | oe) == 0xFFu) {
                        return __builtin_popcount(static_cast<unsigned>(pe));
                    }
                    uint8_t pre = 0u, suf = 0u;
                    for (int i = 0; i < 8 && ((pe >> i) & 1); ++i) pre |= static_cast<uint8_t>(1u << i);
                    for (int i = 7; i >= 0 && ((pe >> i) & 1); --i) suf |= static_cast<uint8_t>(1u << i);
                    return __builtin_popcount(static_cast<unsigned>(pre | suf));
                };
                const uint8_t p_top = static_cast<uint8_t>(P & 0xFFULL);
                const uint8_t o_top = static_cast<uint8_t>(O & 0xFFULL);
                const uint8_t p_bot = static_cast<uint8_t>(P >> 56);
                const uint8_t o_bot = static_cast<uint8_t>(O >> 56);
                uint8_t p_lft = 0u, o_lft = 0u, p_rgt = 0u, o_rgt = 0u;
                for (int r = 0; r < 8; ++r) {
                    if ((P >> (r * 8)) & 1ULL)     p_lft |= static_cast<uint8_t>(1u << r);
                    if ((O >> (r * 8)) & 1ULL)     o_lft |= static_cast<uint8_t>(1u << r);
                    if ((P >> (r * 8 + 7)) & 1ULL) p_rgt |= static_cast<uint8_t>(1u << r);
                    if ((O >> (r * 8 + 7)) & 1ULL) o_rgt |= static_cast<uint8_t>(1u << r);
                }
                const int raw = edge_line(p_top, o_top) + edge_line(p_bot, o_bot)
                              + edge_line(p_lft, o_lft) + edge_line(p_rgt, o_rgt);
                return raw - bb::popcount_corners(P);
            };
            auto ref_edge_stab_diff = [&](uint64_t P, uint64_t O) noexcept -> uint8_t {
                const int sP = ref_edge_cnt_side(P, O);
                const int sO = ref_edge_cnt_side(O, P);
                return static_cast<uint8_t>(std::clamp(sP - sO + 16, 0, 32));
            };

            uint64_t grng = 0xE22B50000ULL;
            auto gnext = [&]() -> uint64_t {
                uint64_t z = (grng += 0x9E3779B97F4A7C15ULL);
                z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
                z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
                return z ^ (z >> 31);
            };
            for (int i = 0; i < 50000; ++i) {
                const uint64_t a = gnext();
                const uint64_t b = gnext();
                const uint64_t P = a & b;
                const uint64_t O = (~a) & gnext();
                P2C_CHECK((P & O) == 0ULL);
                P2C_CHECK(P2CoreV3Eval::quad_parity_mask(P, O) == ref_quad_parity(P, O));
                P2C_CHECK(P2CoreV3Eval::potmob_diff_idx(P, O) == ref_potmob_diff(P, O));
                P2C_CHECK(P2CoreV3Eval::edge_stab_diff_idx(P, O) == ref_edge_stab_diff(P, O));
            }
            // Edge cases: empty, full-P, full-O, full edges mixed
            const uint64_t edges_cases[][2] = {
                {0ULL, 0ULL},
                {~0ULL, 0ULL},
                {0ULL, ~0ULL},
                {0xFF000000000000FFULL, 0x0081818181818100ULL},
                {0x8181818181818181ULL, 0x7E0000000000007EULL},
                {0x01010101010101FFULL, 0xFE80808080808000ULL}
            };
            for (const auto& ec : edges_cases) {
                P2C_CHECK(P2CoreV3Eval::quad_parity_mask(ec[0], ec[1]) == ref_quad_parity(ec[0], ec[1]));
                P2C_CHECK(P2CoreV3Eval::potmob_diff_idx(ec[0], ec[1]) == ref_potmob_diff(ec[0], ec[1]));
                P2C_CHECK(P2CoreV3Eval::edge_stab_diff_idx(ec[0], ec[1]) == ref_edge_stab_diff(ec[0], ec[1]));
            }
        }

        // Phase E22-A: StageTableV3 3-group power-of-2 stage shifts (833,664 B + legacy compat + validation)
        {
            static_assert(sizeof(P2CoreV3Eval::StageTable) == 833664u, "StageTableV3 exact size 833,664 B");
            auto ws = std::make_shared<P2CoreV3Eval::Weights>(*w3_rel);
            const uint8_t shift_triples[3][3] = {
                {4u, 5u, 6u},
                {5u, 5u, 4u},
                {7u, 6u, 5u}
            };
            for (int st = 0; st < 60; ++st) {
                auto& tab = ws->stages[static_cast<size_t>(st)];
                tab.stage_shift_a = shift_triples[st % 3][0];
                tab.stage_shift_b = shift_triples[st % 3][1];
                tab.stage_shift_c = shift_triples[st % 3][2];
            }

            // Save / Load round-trip with kV3FlagStageShifts
            const std::string p_sh = "/tmp/p2c_test_e22a_shifts.p2z";
            P2C_CHECK(ws->save(p_sh));
            auto ws_rel = std::make_shared<P2CoreV3Eval::Weights>();
            P2C_CHECK(ws_rel->load(p_sh) && ws_rel->num_stages() == 60);
            for (int st = 0; st < 60; ++st) {
                P2C_CHECK(ws_rel->stages[static_cast<size_t>(st)].stage_shift_a == shift_triples[st % 3][0]);
                P2C_CHECK(ws_rel->stages[static_cast<size_t>(st)].stage_shift_b == shift_triples[st % 3][1]);
                P2C_CHECK(ws_rel->stages[static_cast<size_t>(st)].stage_shift_c == shift_triples[st % 3][2]);
            }

            // Bit-exact across evaluate_stateless, evaluate, evaluate_d1_child, eval_score_from_d2_state (nl=true & false)
            P2CoreV3Eval ev_sh_f(ws_rel, true, true);
            P2CoreV3Eval ev_sh_l(ws_rel, false, false);
            const size_t n_sh = std::min<size_t>(200u, positions.size());
            for (size_t i = 0; i < n_sh; ++i) {
                const auto& pos = positions[i];
                ev_sh_f.reset(pos.P, pos.O);
                ev_sh_l.reset(pos.P, pos.O);
                const EvalOutput f_st  = ev_sh_f.evaluate_stateless(pos.P, pos.O, pos.ply);
                const EvalOutput f_inc = ev_sh_f.evaluate(pos.P, pos.O, pos.ply);
                const EvalOutput l_st  = ev_sh_l.evaluate_stateless(pos.P, pos.O, pos.ply);
                const EvalOutput l_inc = ev_sh_l.evaluate(pos.P, pos.O, pos.ply);
                P2C_CHECK(f_st.score == f_inc.score && f_st.sigma == f_inc.sigma);
                P2C_CHECK(l_st.score == l_inc.score);

                const uint64_t mP = bb::get_moves(pos.P, pos.O);
                if (mP != 0ULL) {
                    P2CoreV3Eval::PreInvertedState d1_f{}, d1_l{}, e2_f{}, e2_l{};
                    ev_sh_f.prepare_d1_state(d1_f);
                    ev_sh_l.prepare_d1_state(d1_l);
                    ev_sh_f.prepare_d2_state(e2_f);
                    ev_sh_l.prepare_d2_state(e2_l);
                    P2C_CHECK(ev_sh_f.eval_score_from_d2_state(pos.ply, e2_f) == f_st.score);
                    P2C_CHECK(ev_sh_l.eval_score_from_d2_state(pos.ply, e2_l) == l_st.score);
                    uint64_t mm = mP;
                    while (mm) {
                        const int sq = bb::ctz(mm);
                        mm &= (mm - 1ULL);
                        const uint64_t fl = bb::calc_flip(pos.P, pos.O, sq);
                        const uint64_t cP = pos.O ^ fl;
                        const uint64_t cO = pos.P ^ fl ^ (1ULL << sq);
                        const int cply = std::min(pos.ply + 1, 59);
                        P2C_CHECK(ev_sh_f.evaluate_d1_child(d1_f, sq, fl, cP, cO, cply, -SCORE_MAX, SCORE_MAX, 0, false).score
                               == ev_sh_f.evaluate_stateless(cP, cO, cply).score);
                        P2C_CHECK(ev_sh_l.evaluate_d1_child(d1_l, sq, fl, cP, cO, cply, -SCORE_MAX, SCORE_MAX, 0, false).score
                               == ev_sh_l.evaluate_stateless(cP, cO, cply).score);
                    }
                }
            }

            // Legacy .p2z compatibility: reserved[0]==0 & shift bytes zeroed -> auto-fill {7, 6, 6}
            {
                std::vector<uint8_t> raw;
                {
                    FILE* fp = std::fopen(p_sh.c_str(), "rb");
                    P2C_CHECK(fp != nullptr);
                    std::fseek(fp, 0, SEEK_END);
                    const long sz = std::ftell(fp);
                    P2C_CHECK(sz > 64);
                    std::fseek(fp, 0, SEEK_SET);
                    raw.resize(static_cast<size_t>(sz));
                    P2C_CHECK(std::fread(raw.data(), 1, raw.size(), fp) == raw.size());
                    std::fclose(fp);
                }
                auto write_rehashed = [](const std::string& path, std::vector<uint8_t> buf) {
                    P2CoreV3Eval::P2CoreHeader hdr{};
                    std::memcpy(&hdr, buf.data(), sizeof(hdr));
                    uint64_t csum = 0xCBF29CE484222325ULL;
                    for (size_t i = sizeof(hdr); i < buf.size(); ++i) {
                        csum ^= static_cast<uint64_t>(buf[i]);
                        csum *= 0x100000001B3ULL;
                    }
                    hdr.checksum_fnv1a64 = csum;
                    std::memcpy(buf.data(), &hdr, sizeof(hdr));
                    FILE* fp = std::fopen(path.c_str(), "wb");
                    P2C_CHECK(fp != nullptr);
                    P2C_CHECK(std::fwrite(buf.data(), 1, buf.size(), fp) == buf.size());
                    std::fclose(fp);
                };

                // 1) Legacy header: reserved[0] = 0 and stage_shift_{a,b,c} = 0
                std::vector<uint8_t> leg = raw;
                P2CoreV3Eval::P2CoreHeader hdr_leg{};
                std::memcpy(&hdr_leg, leg.data(), sizeof(hdr_leg));
                hdr_leg.reserved[0] = 0u;
                std::memcpy(leg.data(), &hdr_leg, sizeof(hdr_leg));
                const size_t off_a = offsetof(P2CoreV3Eval::StageTable, stage_shift_a);
                for (int st = 0; st < 60; ++st) {
                    const size_t base = sizeof(hdr_leg) + static_cast<size_t>(st) * sizeof(P2CoreV3Eval::StageTable);
                    leg[base + off_a + 0] = 0u;
                    leg[base + off_a + 1] = 0u;
                    leg[base + off_a + 2] = 0u;
                }
                const std::string p_leg = "/tmp/p2c_test_e22a_legacy.p2z";
                write_rehashed(p_leg, leg);
                auto w_leg = std::make_shared<P2CoreV3Eval::Weights>();
                P2C_CHECK(w_leg->load(p_leg));
                for (int st = 0; st < 60; ++st) {
                    P2C_CHECK(w_leg->stages[static_cast<size_t>(st)].stage_shift_a == 7u);
                    P2C_CHECK(w_leg->stages[static_cast<size_t>(st)].stage_shift_b == 6u);
                    P2C_CHECK(w_leg->stages[static_cast<size_t>(st)].stage_shift_c == 6u);
                }
                std::remove(p_leg.c_str());

                // 2) Corrupt shifts (3 or 8) with kV3FlagStageShifts set -> load() must reject
                const std::string p_bad = "/tmp/p2c_test_e22a_bad_shift.p2z";
                for (uint8_t bad_val : {uint8_t{3u}, uint8_t{8u}}) {
                    std::vector<uint8_t> bad = raw;
                    const size_t base = sizeof(P2CoreV3Eval::P2CoreHeader) + 5u * sizeof(P2CoreV3Eval::StageTable);
                    bad[base + off_a + 1] = bad_val;
                    write_rehashed(p_bad, bad);
                    auto w_bad = std::make_shared<P2CoreV3Eval::Weights>();
                    P2C_CHECK(!w_bad->load(p_bad));
                }
                std::remove(p_bad.c_str());
            }
            std::remove(p_sh.c_str());
            std::printf("[PASS] Phase E22-A StageTableV3 3-group shifts (833,664 B, (4,5,6)/(5,5,4)/(7,6,5) exact, legacy {7,6,6}, corrupt shift reject)\n");
        }

        std::printf("[PASS] Phase E20/E22-B P2CoreV3Eval (%.3f KiB/stage, 16 types/64 inst, 50k global-feat + 500x8 D4 + 6-ply stack + d1/d2->d1/MO + FNV-1a, %zu checks)\n",
                    static_cast<double>(sizeof(P2CoreV3Eval::StageTable)) / 1024.0, v3_checks);
    }

    // Infra safety regressions: P2CoreV3 qb_w isfinite reject & FastGate negative margin clamp
    {
        const std::string p_qb = "/tmp/p2c_test_v3_qb_finite.p2z";
        auto w_ok = std::make_shared<P2CoreV3Eval::Weights>(P2CoreV3Eval::kMaxStages);
        w_ok->stages[0].qb_w[0] = 0.25f;
        P2C_CHECK(w_ok->save(p_qb));
        auto w_chk = std::make_shared<P2CoreV3Eval::Weights>();
        P2C_CHECK(w_chk->load(p_qb));

        for (float bad_f : {std::numeric_limits<float>::quiet_NaN(),
                            std::numeric_limits<float>::infinity(),
                            -std::numeric_limits<float>::infinity()}) {
            auto w_bad_src = std::make_shared<P2CoreV3Eval::Weights>(P2CoreV3Eval::kMaxStages);
            w_bad_src->stages[0].qb_w[0] = bad_f;
            P2C_CHECK(w_bad_src->save(p_qb));
            auto w_bad_dst = std::make_shared<P2CoreV3Eval::Weights>();
            P2C_CHECK(!w_bad_dst->load(p_qb));
        }
        std::remove(p_qb.c_str());

        const std::string p_fg = "/tmp/p2c_test_fg_neg_margin.csv";
        {
            std::FILE* fp = std::fopen(p_fg.c_str(), "wb");
            P2C_CHECK(fp != nullptr);
            std::fprintf(fp, "# stage,mode,c1_q8,b1,c2_q8,b2\n0,0,512,-50,384,-10\n");
            std::fclose(fp);
        }
        EoFmEval::FastGateParams fgp;
        P2C_CHECK(fgp.load_csv(p_fg));
        P2C_CHECK(fgp.params[0][0].b1 == 0);
        P2C_CHECK(fgp.params[0][0].b2 == 0);
        P2C_CHECK(fgp.params[0][0].c1_q8 == 512);
        P2C_CHECK(fgp.params[0][0].c2_q8 == 384);
        std::remove(p_fg.c_str());
        std::printf("[PASS] Infra safety: P2CoreV3 qb_w isfinite reject & FastGate negative margin clamp\n");
    }

    // Phase E28: 5-type 8-cell + 4-global Folded-FM (k=16)
    {
        static_assert(sizeof(P2CoreV3Eval::StageTable) == 833664u, "StageTableV3 size must remain 833,664 B");
        static_assert(sizeof(P2CoreV3Eval::FoldedFmTable) == 531648u, "FoldedFmTable size must be 531,648 B");
        static_assert(sizeof(P2CoreV3Eval::FoldedFmTable) % 64u == 0u, "FoldedFmTable must be 64B aligned");

        // 1. Exhaustive fast_mod_6561 check for [0..59048]
        for (uint32_t x = 0; x < 59049u; ++x) {
            P2C_CHECK(P2CoreV3Eval::fast_mod_6561(static_cast<uint16_t>(x)) == (x % 6561u));
        }

        // 2. Verify first 8 cells of kFmSrcType are closed under stab_perms
        const auto& pt = P2CoreV3Eval::tables();
        for (int ft = 0; ft < P2CoreV3Eval::kFmNumTypes; ++ft) {
            const auto& ts = pt.types[static_cast<size_t>(P2CoreV3Eval::kFmSrcType[static_cast<size_t>(ft)])];
            for (int si = 0; si < ts.num_stab; ++si) {
                for (int i = 0; i < 8; ++i) {
                    P2C_CHECK(ts.stab_perms[si][i] < 8u);
                }
            }
        }

        // 3. Random FoldedFmTable + D4 symmetry (500 boards x 8 syms = 4000) + NEON == Scalar + all eval entrypoints
        auto w_fm = std::make_shared<P2CoreV3Eval::Weights>(P2CoreV3Eval::kDefaultStages);
        w_fm->fm_table.resize(1);
        auto& fm = w_fm->fm_table[0];
        fm.enabled = 1u;
        for (int st = 0; st < P2CoreV3Eval::kMaxStages; ++st) fm.stage_enabled[st] = 1u;

        std::mt19937_64 rng_fm(0xE2800001ULL);
        auto rand_i = [&](int lo, int hi) -> int {
            return lo + static_cast<int>(rng_fm() % static_cast<uint64_t>(hi - lo + 1));
        };
        for (int ft = 0; ft < P2CoreV3Eval::kFmNumTypes; ++ft) {
            for (int s = 0; s < P2CoreV3Eval::kFmStatesPerType; ++s) {
                for (int f = 0; f < P2CoreV3Eval::kFmRank; ++f) {
                    fm.v_pat[ft][s][f] = static_cast<int8_t>(rand_i(-32, 32));
                }
            }
        }
        for (int s = 0; s < P2CoreV3Eval::kSurplusStates; ++s)
            for (int f = 0; f < P2CoreV3Eval::kFmRank; ++f) fm.v_surplus[s][f] = static_cast<int8_t>(rand_i(-20, 20));
        for (int s = 0; s < P2CoreV3Eval::kParityStates; ++s)
            for (int f = 0; f < P2CoreV3Eval::kFmRank; ++f) fm.v_parity[s][f] = static_cast<int8_t>(rand_i(-20, 20));
        for (int s = 0; s < P2CoreV3Eval::kPotMobStates; ++s)
            for (int f = 0; f < P2CoreV3Eval::kFmRank; ++f) fm.v_potmob[s][f] = static_cast<int8_t>(rand_i(-20, 20));
        for (int s = 0; s < P2CoreV3Eval::kEdgeStabStates; ++s)
            for (int f = 0; f < P2CoreV3Eval::kFmRank; ++f) fm.v_estab[s][f] = static_cast<int8_t>(rand_i(-20, 20));
        for (int st = 0; st < P2CoreV3Eval::kMaxStages; ++st) {
            for (int f = 0; f < P2CoreV3Eval::kFmRank; ++f) {
                fm.alpha[st][f]   = static_cast<int16_t>(rand_i(-1500, 1500));
                fm.fm_bias[st][f] = static_cast<int16_t>(rand_i(-128, 128));
            }
        }
        w_fm->symmetrize();

        P2CoreV3Eval ev_fm(w_fm, true, true);
        std::vector<Board> fboards;
        fboards.reserve(500);
        for (int i = 0; i < 500; ++i) {
            Board b = Board::initial();
            const int steps = static_cast<int>(rng_fm() % 40ULL) + 4;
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
                const int sq = cands[rng_fm() % static_cast<uint64_t>(nc)];
                b = apply_move(b, sq, bb::calc_flip(b.P, b.O, sq));
            }
            fboards.push_back(b);
        }
        for (const auto& b : fboards) {
            const int ply = std::clamp(bb::popcount(b.P | b.O) - 4, 0, 59);
            const EvalOutput ref0 = ev_fm.evaluate_scalar_ref(b.P, b.O, ply);
            ev_fm.reset(b.P, b.O);
            const EvalOutput eo_inc = ev_fm.evaluate(b.P, b.O, ply);
            const EvalOutput eo_stl = ev_fm.evaluate_stateless(b.P, b.O, ply);
            const int16_t sc_only   = ev_fm.evaluate_score_only(ply);
            P2C_CHECK(eo_inc.score == ref0.score && eo_inc.sigma == ref0.sigma);
            P2C_CHECK(eo_stl.score == ref0.score && eo_stl.sigma == ref0.sigma);
            P2C_CHECK(sc_only == ref0.score);

            // D4 symmetry check
            for (int sym = 0; sym < 8; ++sym) {
                const uint64_t tP = transform_bb(b.P, sym);
                const uint64_t tO = transform_bb(b.O, sym);
                const EvalOutput eo_sym = ev_fm.evaluate_stateless(tP, tO, ply);
                P2C_CHECK(eo_sym.score == ref0.score);
            }

            // d1 child + d2 state check on a legal move
            const uint64_t mv = bb::get_moves(b.P, b.O);
            if (mv != 0ULL) {
                const int sq = bb::ctz(mv);
                const uint64_t fl = bb::calc_flip(b.P, b.O, sq);
                const uint64_t cP = b.O ^ fl;
                const uint64_t cO = b.P ^ (fl | (1ULL << sq));
                const int cply = std::min(ply + 1, 59);
                const EvalOutput cref = ev_fm.evaluate_scalar_ref(cP, cO, cply);
                P2CoreV3Eval::PreInvertedState pst{};
                ev_fm.prepare_d1_state(pst);
                const EvalOutput cd1 = ev_fm.evaluate_d1_child(
                    pst, sq, fl, cP, cO, cply, -p2c::SCORE_MAX, p2c::SCORE_MAX, 0, false, ~0ULL);
                P2C_CHECK(cd1.score == cref.score);

                P2CoreV3Eval::PreInvertedState d2st{};
                ev_fm.prepare_d2_state(d2st);
                const int16_t d2_sc = ev_fm.eval_score_from_d2_state(ply, d2st);
                P2C_CHECK(d2_sc == ref0.score);
            }
        }

        // 4. Extreme saturated weights (overflow / UB check, NEON == Scalar)
        auto w_ext = std::make_shared<P2CoreV3Eval::Weights>(P2CoreV3Eval::kDefaultStages);
        w_ext->fm_table.resize(1);
        auto& fm_ext = w_ext->fm_table[0];
        fm_ext.enabled = 1u;
        for (int st = 0; st < P2CoreV3Eval::kMaxStages; ++st) {
            fm_ext.stage_enabled[st] = 1u;
            for (int f = 0; f < P2CoreV3Eval::kFmRank; ++f) {
                fm_ext.alpha[st][f]   = (f & 1) ? 4096 : -4096;
                fm_ext.fm_bias[st][f] = (f & 1) ? 1024 : -1024;
            }
        }
        for (int ft = 0; ft < P2CoreV3Eval::kFmNumTypes; ++ft)
            for (int s = 0; s < P2CoreV3Eval::kFmStatesPerType; ++s)
                for (int f = 0; f < P2CoreV3Eval::kFmRank; ++f)
                    fm_ext.v_pat[ft][s][f] = (f & 1) ? 127 : -127;
        P2CoreV3Eval ev_ext(w_ext, true, false);
        for (int i = 0; i < 32; ++i) {
            const Board& b = fboards[static_cast<size_t>(i)];
            const int ply = std::clamp(bb::popcount(b.P | b.O) - 4, 0, 59);
            const EvalOutput er = ev_ext.evaluate_scalar_ref(b.P, b.O, ply);
            const EvalOutput es = ev_ext.evaluate_stateless(b.P, b.O, ply);
            P2C_CHECK(es.score == er.score);
        }

        // 5. .p2z save/load round-trip, corruption rejection, legacy compat, copy ctor
        const std::string p_fm = "/tmp/p2c_test_e28_fm.p2z";
        P2C_CHECK(w_fm->save(p_fm));
        auto w_fm_ld = std::make_shared<P2CoreV3Eval::Weights>();
        P2C_CHECK(w_fm_ld->load(p_fm));
        P2C_CHECK(w_fm_ld->has_folded_fm());
        P2C_CHECK(std::memcmp(w_fm->fm_table.data(), w_fm_ld->fm_table.data(),
                              sizeof(P2CoreV3Eval::FoldedFmTable)) == 0);

        // Copy constructor independence
        P2CoreV3Eval::Weights w_copy(*w_fm_ld);
        P2C_CHECK(w_copy.has_folded_fm());
        const int16_t orig_a00 = w_fm_ld->fm_table[0].alpha[0][0];
        w_copy.fm_table[0].alpha[0][0] = static_cast<int16_t>(orig_a00 ^ 1);
        P2C_CHECK(w_fm_ld->fm_table[0].alpha[0][0] == orig_a00);

        // Corrupt payload byte -> checksum reject
        {
            std::FILE* fp = std::fopen(p_fm.c_str(), "r+b");
            P2C_CHECK(fp != nullptr);
            P2C_CHECK(std::fseek(fp, -16, SEEK_END) == 0);
            uint8_t b0 = 0;
            P2C_CHECK(std::fread(&b0, 1, 1, fp) == 1);
            b0 ^= 0x5Au;
            P2C_CHECK(std::fseek(fp, -16, SEEK_END) == 0);
            P2C_CHECK(std::fwrite(&b0, 1, 1, fp) == 1);
            std::fclose(fp);
            auto w_cor = std::make_shared<P2CoreV3Eval::Weights>();
            P2C_CHECK(!w_cor->load(p_fm));
        }

        // Legacy .p2z without fm_table -> loads with fm_table empty
        auto w_leg = std::make_shared<P2CoreV3Eval::Weights>(P2CoreV3Eval::kDefaultStages);
        P2C_CHECK(w_leg->save(p_fm));
        P2C_CHECK(w_fm_ld->load(p_fm));
        P2C_CHECK(!w_fm_ld->has_folded_fm() && w_fm_ld->fm_table.empty());
        std::remove(p_fm.c_str());

        std::printf("[PASS] Phase E28 Folded-FM (k=16, fast_mod_6561, 4k D4 sym, NEON==Scalar bit-exact, extreme sat, .p2z round-trip)\n");
    }

    // Folded-FM k=8 (Private-L2 fit): 265,856 B, 4k D4 sym, NEON==Scalar bit-exact, saturation, .p2z & dual-flag reject
    {
        static_assert(sizeof(P2CoreV3Eval::FoldedFmTable8) == 265856u, "FoldedFmTable8 size must be 265,856 B");
        static_assert(sizeof(P2CoreV3Eval::FoldedFmTable8) % 64u == 0u, "FoldedFmTable8 must be 64B aligned");

        auto w_fm8 = std::make_shared<P2CoreV3Eval::Weights>(P2CoreV3Eval::kDefaultStages);
        w_fm8->fm_table8.resize(1);
        auto& fm8 = w_fm8->fm_table8[0];
        fm8.enabled = 1u;
        for (int st = 0; st < P2CoreV3Eval::kMaxStages; ++st) fm8.stage_enabled[st] = 1u;

        std::mt19937_64 rng_fm8(0xE2880008ULL);
        auto rand_i8 = [&](int lo, int hi) -> int {
            return lo + static_cast<int>(rng_fm8() % static_cast<uint64_t>(hi - lo + 1));
        };
        for (int ft = 0; ft < P2CoreV3Eval::kFmNumTypes; ++ft) {
            for (int s = 0; s < P2CoreV3Eval::kFmStatesPerType; ++s) {
                for (int f = 0; f < 8; ++f) fm8.v_pat[ft][s][f] = static_cast<int8_t>(rand_i8(-32, 32));
            }
        }
        for (int s = 0; s < P2CoreV3Eval::kSurplusStates; ++s)
            for (int f = 0; f < 8; ++f) fm8.v_surplus[s][f] = static_cast<int8_t>(rand_i8(-20, 20));
        for (int s = 0; s < P2CoreV3Eval::kParityStates; ++s)
            for (int f = 0; f < 8; ++f) fm8.v_parity[s][f] = static_cast<int8_t>(rand_i8(-20, 20));
        for (int s = 0; s < P2CoreV3Eval::kPotMobStates; ++s)
            for (int f = 0; f < 8; ++f) fm8.v_potmob[s][f] = static_cast<int8_t>(rand_i8(-20, 20));
        for (int s = 0; s < P2CoreV3Eval::kEdgeStabStates; ++s)
            for (int f = 0; f < 8; ++f) fm8.v_estab[s][f] = static_cast<int8_t>(rand_i8(-20, 20));
        for (int st = 0; st < P2CoreV3Eval::kMaxStages; ++st) {
            for (int f = 0; f < 8; ++f) {
                fm8.alpha[st][f]   = static_cast<int16_t>(rand_i8(-1500, 1500));
                fm8.fm_bias[st][f] = static_cast<int16_t>(rand_i8(-128, 128));
            }
        }
        w_fm8->symmetrize();
        P2C_CHECK(w_fm8->has_folded_fm8() && w_fm8->has_folded_fm() && !w_fm8->has_folded_fm16());
        P2C_CHECK(w_fm8->fm_rank() == 8);

        P2CoreV3Eval ev_fm8(w_fm8, true, true);
        std::vector<Board> fboards;
        fboards.reserve(500);
        for (int i = 0; i < 500; ++i) {
            Board b = Board::initial();
            const int steps = static_cast<int>(rng_fm8() % 40ULL) + 4;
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
                const int sq = cands[rng_fm8() % static_cast<uint64_t>(nc)];
                b = apply_move(b, sq, bb::calc_flip(b.P, b.O, sq));
            }
            fboards.push_back(b);
        }
        for (const auto& b : fboards) {
            const int ply = std::clamp(bb::popcount(b.P | b.O) - 4, 0, 59);
            const EvalOutput ref0 = ev_fm8.evaluate_scalar_ref(b.P, b.O, ply);
            ev_fm8.reset(b.P, b.O);
            const EvalOutput eo_inc = ev_fm8.evaluate(b.P, b.O, ply);
            const EvalOutput eo_stl = ev_fm8.evaluate_stateless(b.P, b.O, ply);
            const int16_t sc_only   = ev_fm8.evaluate_score_only(ply);
            P2C_CHECK(eo_inc.score == ref0.score && eo_inc.sigma == ref0.sigma);
            P2C_CHECK(eo_stl.score == ref0.score && eo_stl.sigma == ref0.sigma);
            P2C_CHECK(sc_only == ref0.score);

            for (int sym = 0; sym < 8; ++sym) {
                const uint64_t tP = transform_bb(b.P, sym);
                const uint64_t tO = transform_bb(b.O, sym);
                const EvalOutput eo_sym = ev_fm8.evaluate_stateless(tP, tO, ply);
                P2C_CHECK(eo_sym.score == ref0.score);
            }

            const uint64_t mv = bb::get_moves(b.P, b.O);
            if (mv != 0ULL) {
                const int sq = bb::ctz(mv);
                const uint64_t fl = bb::calc_flip(b.P, b.O, sq);
                const uint64_t cP = b.O ^ fl;
                const uint64_t cO = b.P ^ (fl | (1ULL << sq));
                const int cply = std::min(ply + 1, 59);
                const EvalOutput cref = ev_fm8.evaluate_scalar_ref(cP, cO, cply);
                P2CoreV3Eval::PreInvertedState pst{};
                ev_fm8.prepare_d1_state(pst);
                const EvalOutput cd1 = ev_fm8.evaluate_d1_child(
                    pst, sq, fl, cP, cO, cply, -p2c::SCORE_MAX, p2c::SCORE_MAX, 0, false, ~0ULL);
                P2C_CHECK(cd1.score == cref.score);

                P2CoreV3Eval::PreInvertedState d2st{};
                ev_fm8.prepare_d2_state(d2st);
                const int16_t d2_sc = ev_fm8.eval_score_from_d2_state(ply, d2st);
                P2C_CHECK(d2_sc == ref0.score);
            }
        }

        // Extreme saturated weights (k=8)
        auto w_ext8 = std::make_shared<P2CoreV3Eval::Weights>(P2CoreV3Eval::kDefaultStages);
        w_ext8->fm_table8.resize(1);
        auto& fm_ext8 = w_ext8->fm_table8[0];
        fm_ext8.enabled = 1u;
        for (int st = 0; st < P2CoreV3Eval::kMaxStages; ++st) {
            fm_ext8.stage_enabled[st] = 1u;
            for (int f = 0; f < 8; ++f) {
                fm_ext8.alpha[st][f]   = (f & 1) ? 4096 : -4096;
                fm_ext8.fm_bias[st][f] = (f & 1) ? 1024 : -1024;
            }
        }
        for (int ft = 0; ft < P2CoreV3Eval::kFmNumTypes; ++ft)
            for (int s = 0; s < P2CoreV3Eval::kFmStatesPerType; ++s)
                for (int f = 0; f < 8; ++f)
                    fm_ext8.v_pat[ft][s][f] = (f & 1) ? 127 : -127;
        P2CoreV3Eval ev_ext8(w_ext8, true, false);
        for (int i = 0; i < 32; ++i) {
            const Board& b = fboards[static_cast<size_t>(i)];
            const int ply = std::clamp(bb::popcount(b.P | b.O) - 4, 0, 59);
            const EvalOutput er = ev_ext8.evaluate_scalar_ref(b.P, b.O, ply);
            const EvalOutput es = ev_ext8.evaluate_stateless(b.P, b.O, ply);
            P2C_CHECK(es.score == er.score);
        }

        // .p2z round-trip, corruption rejection, and dual-flag (kV3FlagFoldedFm | kV3FlagFoldedFm8) rejection
        const std::string p_fm8 = "/tmp/p2c_test_e28_fm8.p2z";
        P2C_CHECK(w_fm8->save(p_fm8));
        auto w_fm8_ld = std::make_shared<P2CoreV3Eval::Weights>();
        P2C_CHECK(w_fm8_ld->load(p_fm8));
        P2C_CHECK(w_fm8_ld->has_folded_fm8() && w_fm8_ld->fm_rank() == 8 && !w_fm8_ld->has_folded_fm16());
        P2C_CHECK(std::memcmp(w_fm8->fm_table8.data(), w_fm8_ld->fm_table8.data(),
                              sizeof(P2CoreV3Eval::FoldedFmTable8)) == 0);

        {
            std::FILE* fp = std::fopen(p_fm8.c_str(), "r+b");
            P2C_CHECK(fp != nullptr);
            P2C_CHECK(std::fseek(fp, -16, SEEK_END) == 0);
            uint8_t b0 = 0;
            P2C_CHECK(std::fread(&b0, 1, 1, fp) == 1);
            b0 ^= 0x5Au;
            P2C_CHECK(std::fseek(fp, -16, SEEK_END) == 0);
            P2C_CHECK(std::fwrite(&b0, 1, 1, fp) == 1);
            std::fclose(fp);
            auto w_cor8 = std::make_shared<P2CoreV3Eval::Weights>();
            P2C_CHECK(!w_cor8->load(p_fm8));
        }
        {
            P2C_CHECK(w_fm8->save(p_fm8));
            std::FILE* fp = std::fopen(p_fm8.c_str(), "r+b");
            P2C_CHECK(fp != nullptr);
            P2CoreV3Eval::P2CoreHeader hdr{};
            P2C_CHECK(std::fread(&hdr, sizeof(hdr), 1, fp) == 1);
            hdr.reserved[0] |= (P2CoreV3Eval::kV3FlagFoldedFm | P2CoreV3Eval::kV3FlagFoldedFm8);
            P2C_CHECK(std::fseek(fp, 0, SEEK_SET) == 0);
            P2C_CHECK(std::fwrite(&hdr, sizeof(hdr), 1, fp) == 1);
            std::fclose(fp);
            auto w_dual = std::make_shared<P2CoreV3Eval::Weights>();
            P2C_CHECK(!w_dual->load(p_fm8));
        }
        std::remove(p_fm8.c_str());
        std::printf("[PASS] Phase E28 Folded-FM (k=8, 265,856 B, 4k D4 sym, NEON==Scalar bit-exact, extreme sat, .p2z & dual-flag reject)\n");
    }

    // Phase E30-B: Folded-FM v2 (k=16 & k=8) — 3904 B StageV2, NEON==Scalar bit-exact, extreme sat, .p2z & orphan-flag reject
    {
        static_assert(sizeof(P2CoreV3Eval::FoldedFmV2Head)  == 3904u, "FoldedFmV2Head size");
        static_assert(sizeof(P2CoreV3Eval::FoldedFmV2Head8) == 3904u, "FoldedFmV2Head8 size");

        std::mt19937_64 rng_v2(0xE30B0001ULL);
        std::vector<Board> v2_boards;
        v2_boards.reserve(300);
        for (int i = 0; i < 300; ++i) {
            Board b = Board::initial();
            const int steps = static_cast<int>(rng_v2() % 40ULL) + 4;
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
                const int sq = cands[rng_v2() % static_cast<uint64_t>(nc)];
                b = apply_move(b, sq, bb::calc_flip(b.P, b.O, sq));
            }
            v2_boards.push_back(b);
        }

        auto run_v2_eval_suite = [&](auto rank_tag) {
            constexpr int kRank = decltype(rank_tag)::value;
            constexpr int kHalf = kRank / 2;
            auto w = std::make_shared<P2CoreV3Eval::Weights>(60);
            for (int st = 0; st < 60; ++st) {
                w->stages[static_cast<size_t>(st)].linear_bias = static_cast<int32_t>((st - 30) * 19);
                w->stages[static_cast<size_t>(st)].surplus[32] = 110;
            }
            auto fill_fm = [&](auto& fm, auto& v2h) {
                fm.enabled = 1u;
                v2h.enabled = 1u;
                for (int st = 0; st < 60; ++st) fm.stage_enabled[st] = 1u;
                for (int ft = 0; ft < P2CoreV3Eval::kFmNumTypes; ++ft) {
                    for (int s = 0; s < P2CoreV3Eval::kFmStatesPerType; ++s) {
                        for (int f = 0; f < kRank; ++f) {
                            fm.v_pat[ft][s][f] = static_cast<int8_t>(static_cast<int>(rng_v2() % 65ULL) - 32);
                        }
                    }
                }
                for (int f = 0; f < kRank; ++f) {
                    for (int k = 0; k < 65; ++k) fm.v_surplus[k][f] = static_cast<int8_t>(static_cast<int>(rng_v2() % 41ULL) - 20);
                    for (int k = 0; k < 16; ++k) fm.v_parity[k][f]  = static_cast<int8_t>(static_cast<int>(rng_v2() % 41ULL) - 20);
                    for (int k = 0; k < 65; ++k) fm.v_potmob[k][f]  = static_cast<int8_t>(static_cast<int>(rng_v2() % 41ULL) - 20);
                    for (int k = 0; k < 33; ++k) fm.v_estab[k][f]   = static_cast<int8_t>(static_cast<int>(rng_v2() % 41ULL) - 20);
                }
                for (int st = 0; st < 60; ++st) {
                    for (int f = 0; f < kRank; ++f) {
                        fm.alpha[st][f]   = static_cast<int16_t>(static_cast<int>(rng_v2() % 2049ULL) - 1024);
                        fm.fm_bias[st][f] = static_cast<int16_t>(static_cast<int>(rng_v2() % 513ULL) - 256);
                        v2h.stages[st].beta[f] = static_cast<int16_t>(static_cast<int>(rng_v2() % 4097ULL) - 2048);
                    }
                    for (int j = 0; j < kHalf; ++j) {
                        v2h.stages[st].gamma[j] = static_cast<int16_t>(static_cast<int>(rng_v2() % 4097ULL) - 2048);
                    }
                }
            };
            if constexpr (kRank == 8) {
                w->fm_table8.resize(1);
                w->fm_v2_head8.resize(1);
                fill_fm(w->fm_table8[0], w->fm_v2_head8[0]);
                P2C_CHECK(w->has_folded_fm8_v2() && w->has_folded_fm_v2() && !w->has_folded_fm16_v2());
            } else {
                w->fm_table.resize(1);
                w->fm_v2_head.resize(1);
                fill_fm(w->fm_table[0], w->fm_v2_head[0]);
                P2C_CHECK(w->has_folded_fm16_v2() && w->has_folded_fm_v2() && !w->has_folded_fm8_v2());
            }
            w->symmetrize();

            P2CoreV3Eval ev(w, true, false);
            for (const auto& b : v2_boards) {
                const int ply = std::clamp(bb::popcount(b.P | b.O) - 4, 0, 59);
                const EvalOutput ref0 = ev.evaluate_scalar_ref(b.P, b.O, ply);
                ev.reset(b.P, b.O);
                const EvalOutput eo_inc = ev.evaluate(b.P, b.O, ply);
                const EvalOutput eo_stl = ev.evaluate_stateless(b.P, b.O, ply);
                const int16_t sc_only   = ev.evaluate_score_only(ply);
                P2C_CHECK(eo_inc.score == ref0.score && eo_inc.sigma == ref0.sigma);
                P2C_CHECK(eo_stl.score == ref0.score && eo_stl.sigma == ref0.sigma);
                P2C_CHECK(sc_only == ref0.score);

                for (int sym = 0; sym < 8; ++sym) {
                    const uint64_t tP = transform_bb(b.P, sym);
                    const uint64_t tO = transform_bb(b.O, sym);
                    const EvalOutput eo_sym = ev.evaluate_stateless(tP, tO, ply);
                    P2C_CHECK(eo_sym.score == ref0.score);
                }

                const uint64_t mv = bb::get_moves(b.P, b.O);
                if (mv != 0ULL) {
                    const int sq = bb::ctz(mv);
                    const uint64_t fl = bb::calc_flip(b.P, b.O, sq);
                    const uint64_t cP = b.O ^ fl;
                    const uint64_t cO = b.P ^ (fl | (1ULL << sq));
                    const int cply = std::min(ply + 1, 59);
                    const EvalOutput cref = ev.evaluate_scalar_ref(cP, cO, cply);
                    P2CoreV3Eval::PreInvertedState pst{};
                    ev.prepare_d1_state(pst);
                    const EvalOutput cd1 = ev.evaluate_d1_child(
                        pst, sq, fl, cP, cO, cply, -p2c::SCORE_MAX, p2c::SCORE_MAX, 0, false, ~0ULL);
                    P2C_CHECK(cd1.score == cref.score);

                    P2CoreV3Eval::PreInvertedState d2st{};
                    ev.prepare_d2_state(d2st);
                    const int16_t d2_sc = ev.eval_score_from_d2_state(ply, d2st);
                    P2C_CHECK(d2_sc == ref0.score);
                }
            }

            // Extreme saturation check (all-positive and alternating signs)
            for (int mode = 0; mode < 2; ++mode) {
                auto ws = std::make_shared<P2CoreV3Eval::Weights>(60);
                auto fill_sat = [&](auto& fm, auto& v2h) {
                    fm.enabled = 1u;
                    v2h.enabled = 1u;
                    for (int st = 0; st < 60; ++st) fm.stage_enabled[st] = 1u;
                    for (int f = 0; f < kRank; ++f) {
                        const int sgn = (mode == 0) ? 1 : ((f & 1) ? -1 : 1);
                        const int8_t vv = static_cast<int8_t>(127 * sgn);
                        for (int ft = 0; ft < P2CoreV3Eval::kFmNumTypes; ++ft) {
                            for (int s = 0; s < P2CoreV3Eval::kFmStatesPerType; ++s) fm.v_pat[ft][s][f] = vv;
                        }
                        for (int k = 0; k < 65; ++k) fm.v_surplus[k][f] = vv;
                        for (int k = 0; k < 16; ++k) fm.v_parity[k][f]  = vv;
                        for (int k = 0; k < 65; ++k) fm.v_potmob[k][f]  = vv;
                        for (int k = 0; k < 33; ++k) fm.v_estab[k][f]   = vv;
                        for (int st = 0; st < 60; ++st) {
                            fm.alpha[st][f]        = static_cast<int16_t>(4096 * sgn);
                            fm.fm_bias[st][f]      = static_cast<int16_t>(1024 * sgn);
                            v2h.stages[st].beta[f] = static_cast<int16_t>(4096 * sgn);
                        }
                    }
                    for (int st = 0; st < 60; ++st) {
                        for (int j = 0; j < kHalf; ++j) {
                            const int sgn = (mode == 0) ? 1 : ((j & 1) ? -1 : 1);
                            v2h.stages[st].gamma[j] = static_cast<int16_t>(4096 * sgn);
                        }
                    }
                };
                if constexpr (kRank == 8) {
                    ws->fm_table8.resize(1);
                    ws->fm_v2_head8.resize(1);
                    fill_sat(ws->fm_table8[0], ws->fm_v2_head8[0]);
                } else {
                    ws->fm_table.resize(1);
                    ws->fm_v2_head.resize(1);
                    fill_sat(ws->fm_table[0], ws->fm_v2_head[0]);
                }
                P2CoreV3Eval evs(ws, true, false);
                for (int idx = 0; idx < 20; ++idx) {
                    const auto& b = v2_boards[static_cast<size_t>(idx)];
                    const int ply = std::clamp(bb::popcount(b.P | b.O) - 4, 0, 59);
                    const EvalOutput r0 = evs.evaluate_scalar_ref(b.P, b.O, ply);
                    evs.reset(b.P, b.O);
                    const EvalOutput r1 = evs.evaluate(b.P, b.O, ply);
                    const EvalOutput r2 = evs.evaluate_stateless(b.P, b.O, ply);
                    P2C_CHECK(r0.score == r1.score && r0.score == r2.score);
                }
            }

            // .p2z round-trip, tail corruption, orphan v2 flag reject, and gamma=beta=0 equivalence to v1
            const std::string p_v2 = (kRank == 8) ? "/tmp/p2c_test_e30b_v2_k8.p2z" : "/tmp/p2c_test_e30b_v2_k16.p2z";
            P2C_CHECK(w->save(p_v2));
            auto w_ld = std::make_shared<P2CoreV3Eval::Weights>();
            P2C_CHECK(w_ld->load(p_v2));
            if constexpr (kRank == 8) {
                P2C_CHECK(w_ld->has_folded_fm8_v2() && w_ld->has_folded_fm_v2() && !w_ld->has_folded_fm16_v2());
                P2C_CHECK(std::memcmp(w->fm_v2_head8.data(), w_ld->fm_v2_head8.data(),
                                      sizeof(P2CoreV3Eval::FoldedFmV2Head8)) == 0);
            } else {
                P2C_CHECK(w_ld->has_folded_fm16_v2() && w_ld->has_folded_fm_v2() && !w_ld->has_folded_fm8_v2());
                P2C_CHECK(std::memcmp(w->fm_v2_head.data(), w_ld->fm_v2_head.data(),
                                      sizeof(P2CoreV3Eval::FoldedFmV2Head)) == 0);
            }

            // Tail corruption
            {
                std::FILE* fp = std::fopen(p_v2.c_str(), "r+b");
                P2C_CHECK(fp != nullptr);
                P2C_CHECK(std::fseek(fp, -16, SEEK_END) == 0);
                uint8_t b0 = 0;
                P2C_CHECK(std::fread(&b0, 1, 1, fp) == 1);
                b0 ^= 0x3Cu;
                P2C_CHECK(std::fseek(fp, -16, SEEK_END) == 0);
                P2C_CHECK(std::fwrite(&b0, 1, 1, fp) == 1);
                std::fclose(fp);
                auto w_cor = std::make_shared<P2CoreV3Eval::Weights>();
                P2C_CHECK(!w_cor->load(p_v2));
            }
            // Orphan kV3FlagFoldedFmV2 (without kV3FlagFoldedFm / kV3FlagFoldedFm8)
            {
                P2C_CHECK(w->save(p_v2));
                std::FILE* fp = std::fopen(p_v2.c_str(), "r+b");
                P2C_CHECK(fp != nullptr);
                P2CoreV3Eval::P2CoreHeader hdr{};
                P2C_CHECK(std::fread(&hdr, sizeof(hdr), 1, fp) == 1);
                hdr.reserved[0] = static_cast<uint8_t>((hdr.reserved[0] & ~(P2CoreV3Eval::kV3FlagFoldedFm | P2CoreV3Eval::kV3FlagFoldedFm8)) | P2CoreV3Eval::kV3FlagFoldedFmV2);
                P2C_CHECK(std::fseek(fp, 0, SEEK_SET) == 0);
                P2C_CHECK(std::fwrite(&hdr, sizeof(hdr), 1, fp) == 1);
                std::fclose(fp);
                auto w_orph = std::make_shared<P2CoreV3Eval::Weights>();
                P2C_CHECK(!w_orph->load(p_v2));
            }
            // Zero gamma/beta equivalence to v1
            {
                auto w_zero = std::make_shared<P2CoreV3Eval::Weights>(*w);
                auto w_v1   = std::make_shared<P2CoreV3Eval::Weights>(*w);
                if constexpr (kRank == 8) {
                    std::fill(std::begin(w_zero->fm_v2_head8[0].stages), std::end(w_zero->fm_v2_head8[0].stages),
                              P2CoreV3Eval::FoldedFmV2Head8::StageV2{});
                    w_v1->fm_v2_head8.clear();
                } else {
                    std::fill(std::begin(w_zero->fm_v2_head[0].stages), std::end(w_zero->fm_v2_head[0].stages),
                              P2CoreV3Eval::FoldedFmV2Head::StageV2{});
                    w_v1->fm_v2_head.clear();
                }
                P2CoreV3Eval ez(w_zero, true, false), ev1(w_v1, true, false);
                for (int idx = 0; idx < 40; ++idx) {
                    const auto& b = v2_boards[static_cast<size_t>(idx)];
                    const int ply = std::clamp(bb::popcount(b.P | b.O) - 4, 0, 59);
                    P2C_CHECK(ez.evaluate_stateless(b.P, b.O, ply).score == ev1.evaluate_stateless(b.P, b.O, ply).score);
                    P2C_CHECK(ez.evaluate_scalar_ref(b.P, b.O, ply).score == ev1.evaluate_scalar_ref(b.P, b.O, ply).score);
                }
            }
            std::remove(p_v2.c_str());
        };

        run_v2_eval_suite(std::integral_constant<int, 16>{});
        run_v2_eval_suite(std::integral_constant<int, 8>{});
        std::printf("[PASS] Phase E30-B Folded-FM v2 (k=16 & k=8, 3904 B, NEON==Scalar bit-exact, sat, .p2z & orphan-flag reject)\n");
    }

    // Phase E32-A: H=16 Dual-SCReLU Zero-L2 NNUE residual head + toggleable Exact Mobility
    {
        static_assert(sizeof(P2CoreV3Eval::DualScreluTable) == 551872u, "DualScreluTable size");

        std::mt19937_64 rng_ds(0xE32A0001ULL);
        std::vector<Board> ds_boards;
        ds_boards.reserve(300);
        for (int i = 0; i < 300; ++i) {
            Board b = Board::initial();
            const int steps = static_cast<int>(rng_ds() % 40ULL) + 4;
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
                const int sq = cands[rng_ds() % static_cast<uint64_t>(nc)];
                b = apply_move(b, sq, bb::calc_flip(b.P, b.O, sq));
            }
            ds_boards.push_back(b);
        }

        auto make_random_ds_weights = [&](uint8_t use_mob_flag) {
            auto w = std::make_shared<P2CoreV3Eval::Weights>(60);
            for (int st = 0; st < 60; ++st) {
                w->stages[static_cast<size_t>(st)].linear_bias = static_cast<int32_t>((st - 30) * 17);
                w->stages[static_cast<size_t>(st)].surplus[32] = 95;
            }
            w->ds_table.resize(1);
            auto& ds = w->ds_table[0];
            ds.enabled       = 1u;
            ds.use_exact_mob = use_mob_flag;
            for (int st = 0; st < 60; ++st) ds.stage_enabled[st] = (st == 59) ? 0u : 1u;
            for (int ft = 0; ft < P2CoreV3Eval::kFmNumTypes; ++ft) {
                for (int s = 0; s < P2CoreV3Eval::kFmStatesPerType; ++s) {
                    for (int f = 0; f < 16; ++f) {
                        ds.v_pat[ft][s][f] = static_cast<int8_t>(static_cast<int>(rng_ds() % 65ULL) - 32);
                    }
                }
            }
            for (int f = 0; f < 16; ++f) {
                for (int k = 0; k < 65; ++k) ds.v_surplus[k][f] = static_cast<int8_t>(static_cast<int>(rng_ds() % 41ULL) - 20);
                for (int k = 0; k < 16; ++k) ds.v_parity[k][f]  = static_cast<int8_t>(static_cast<int>(rng_ds() % 41ULL) - 20);
                for (int k = 0; k < 65; ++k) ds.v_potmob[k][f]  = static_cast<int8_t>(static_cast<int>(rng_ds() % 41ULL) - 20);
                for (int k = 0; k < 33; ++k) ds.v_estab[k][f]   = static_cast<int8_t>(static_cast<int>(rng_ds() % 41ULL) - 20);
                for (int k = 0; k < 32; ++k) ds.v_mymob[k][f]   = static_cast<int8_t>(static_cast<int>(rng_ds() % 41ULL) - 20);
                for (int k = 0; k < 32; ++k) ds.v_oppmob[k][f]  = static_cast<int8_t>(static_cast<int>(rng_ds() % 41ULL) - 20);
            }
            for (int st = 0; st < 60; ++st) {
                auto& sd = ds.stages[st];
                for (int f = 0; f < 16; ++f) {
                    sd.bias[f]  = static_cast<int16_t>(static_cast<int>(rng_ds() % 513ULL) - 256);
                    sd.w_pos[f] = static_cast<int16_t>(static_cast<int>(rng_ds() % 2049ULL) - 1024);
                    sd.w_neg[f] = static_cast<int16_t>(static_cast<int>(rng_ds() % 2049ULL) - 1024);
                }
                for (int m = 0; m < 32; ++m) {
                    sd.lin_mymob[m]  = static_cast<int16_t>(static_cast<int>(rng_ds() % 1025ULL) - 512);
                    sd.lin_oppmob[m] = static_cast<int16_t>(static_cast<int>(rng_ds() % 1025ULL) - 512);
                }
                for (int d = 0; d < 65; ++d) {
                    sd.lin_mob_diff[d] = static_cast<int16_t>(static_cast<int>(rng_ds() % 1025ULL) - 512);
                }
            }
            w->symmetrize();
            P2C_CHECK(w->has_dual_screlu() && !w->has_folded_fm());
            return w;
        };

        for (uint8_t mob_mode : {uint8_t{1u}, uint8_t{0u}}) {
            auto w = make_random_ds_weights(mob_mode);
            P2CoreV3Eval ev(w, true, false);
            for (const auto& b : ds_boards) {
                const int ply = std::clamp(bb::popcount(b.P | b.O) - 4, 0, 59);
                const EvalOutput ref0 = ev.evaluate_scalar_ref(b.P, b.O, ply);
                ev.reset(b.P, b.O);
                const EvalOutput eo_inc = ev.evaluate(b.P, b.O, ply);
                const EvalOutput eo_stl = ev.evaluate_stateless(b.P, b.O, ply);
                const int16_t sc_only   = ev.evaluate_score_only(ply);
                const uint64_t mv = bb::get_moves(b.P, b.O);
                const EvalOutput eo_wm  = ev.evaluate_with_moves(b.P, b.O, ply, mv);
                P2C_CHECK(eo_inc.score == ref0.score && eo_inc.sigma == ref0.sigma);
                P2C_CHECK(eo_stl.score == ref0.score && eo_stl.sigma == ref0.sigma);
                P2C_CHECK(sc_only == ref0.score);
                P2C_CHECK(eo_wm.score == ref0.score && eo_wm.sigma == ref0.sigma);

                for (int sym = 0; sym < 8; ++sym) {
                    const uint64_t tP = transform_bb(b.P, sym);
                    const uint64_t tO = transform_bb(b.O, sym);
                    P2C_CHECK(ev.evaluate_stateless(tP, tO, ply).score == ref0.score);
                }

                if (mv != 0ULL) {
                    const int sq = bb::ctz(mv);
                    const uint64_t fl = bb::calc_flip(b.P, b.O, sq);
                    const uint64_t cP = b.O ^ fl;
                    const uint64_t cO = b.P ^ (fl | (1ULL << sq));
                    const int cply = std::min(ply + 1, 59);
                    const EvalOutput cref = ev.evaluate_scalar_ref(cP, cO, cply);
                    P2CoreV3Eval::PreInvertedState pst{};
                    ev.prepare_d1_state(pst);
                    const EvalOutput cd1_unk = ev.evaluate_d1_child(
                        pst, sq, fl, cP, cO, cply, -p2c::SCORE_MAX, p2c::SCORE_MAX, 0, false, ~0ULL);
                    const EvalOutput cd1_pre = ev.evaluate_d1_child(
                        pst, sq, fl, cP, cO, cply, -p2c::SCORE_MAX, p2c::SCORE_MAX, 0, false, bb::get_moves(cP, cO));
                    P2C_CHECK(cd1_unk.score == cref.score);
                    P2C_CHECK(cd1_pre.score == cref.score);

                    P2CoreV3Eval::PreInvertedState d2st{};
                    ev.prepare_d2_state(d2st);
                    P2C_CHECK(ev.eval_score_from_d2_state(ply, d2st) == ref0.score);
                }
            }
            // Disabled stage 59 matches no-NL linear score
            P2CoreV3Eval ev_lin(w, false, false);
            P2C_CHECK(ev.evaluate_stateless(ds_boards[0].P, ds_boards[0].O, 59).score ==
                      ev_lin.evaluate_stateless(ds_boards[0].P, ds_boards[0].O, 59).score);
        }

        // Extreme saturation check: all-positive, all-negative, alternating signs
        for (int mode = 0; mode < 3; ++mode) {
            auto ws = std::make_shared<P2CoreV3Eval::Weights>(60);
            ws->ds_table.resize(1);
            auto& ds = ws->ds_table[0];
            ds.enabled       = 1u;
            ds.use_exact_mob = 1u;
            for (int st = 0; st < 60; ++st) ds.stage_enabled[st] = 1u;
            for (int f = 0; f < 16; ++f) {
                const int sgn = (mode == 0) ? 1 : ((mode == 1) ? -1 : ((f & 1) ? -1 : 1));
                const int8_t vv = static_cast<int8_t>(127 * sgn);
                for (int ft = 0; ft < P2CoreV3Eval::kFmNumTypes; ++ft) {
                    for (int s = 0; s < P2CoreV3Eval::kFmStatesPerType; ++s) ds.v_pat[ft][s][f] = vv;
                }
                for (int k = 0; k < 65; ++k) ds.v_surplus[k][f] = vv;
                for (int k = 0; k < 16; ++k) ds.v_parity[k][f]  = vv;
                for (int k = 0; k < 65; ++k) ds.v_potmob[k][f]  = vv;
                for (int k = 0; k < 33; ++k) ds.v_estab[k][f]   = vv;
                for (int k = 0; k < 32; ++k) ds.v_mymob[k][f]   = vv;
                for (int k = 0; k < 32; ++k) ds.v_oppmob[k][f]  = vv;
                for (int st = 0; st < 60; ++st) {
                    ds.stages[st].bias[f]  = static_cast<int16_t>(1024 * sgn);
                    ds.stages[st].w_pos[f] = static_cast<int16_t>(4096 * sgn);
                    ds.stages[st].w_neg[f] = static_cast<int16_t>(-4096 * sgn);
                }
            }
            const int16_t lsgn = static_cast<int16_t>((mode == 1) ? -32767 : 32767);
            for (int st = 0; st < 60; ++st) {
                for (int m = 0; m < 32; ++m) {
                    ds.stages[st].lin_mymob[m]  = (mode == 2 && (m & 1)) ? static_cast<int16_t>(-lsgn) : lsgn;
                    ds.stages[st].lin_oppmob[m] = (mode == 2 && (m & 1)) ? lsgn : static_cast<int16_t>(-lsgn);
                }
                for (int d = 0; d < 65; ++d) {
                    ds.stages[st].lin_mob_diff[d] = (mode == 2 && (d & 1)) ? static_cast<int16_t>(-lsgn) : lsgn;
                }
            }
            P2CoreV3Eval evs(ws, true, false);
            for (int idx = 0; idx < 20; ++idx) {
                const auto& b = ds_boards[static_cast<size_t>(idx)];
                const int ply = std::clamp(bb::popcount(b.P | b.O) - 4, 0, 59);
                const EvalOutput r0 = evs.evaluate_scalar_ref(b.P, b.O, ply);
                evs.reset(b.P, b.O);
                P2C_CHECK(evs.evaluate(b.P, b.O, ply).score == r0.score);
                P2C_CHECK(evs.evaluate_stateless(b.P, b.O, ply).score == r0.score);
            }
        }

        // Folded-FM equivalence: use_exact_mob=0 and w_pos==w_neg==alpha -> exact 0-bit match with FoldedFmTable
        {
            auto w_ds = make_random_ds_weights(0u);
            auto w_fm = std::make_shared<P2CoreV3Eval::Weights>(60);
            w_fm->stages = w_ds->stages;
            w_fm->fm_table.resize(1);
            auto& ds = w_ds->ds_table[0];
            auto& fm = w_fm->fm_table[0];
            fm.enabled = 1u;
            std::memcpy(fm.v_pat,     ds.v_pat,     sizeof(ds.v_pat));
            std::memcpy(fm.v_surplus, ds.v_surplus, sizeof(ds.v_surplus));
            std::memcpy(fm.v_parity,  ds.v_parity,  sizeof(ds.v_parity));
            std::memcpy(fm.v_potmob,  ds.v_potmob,  sizeof(ds.v_potmob));
            std::memcpy(fm.v_estab,   ds.v_estab,   sizeof(ds.v_estab));
            for (int st = 0; st < 60; ++st) {
                fm.stage_enabled[st] = ds.stage_enabled[st];
                for (int f = 0; f < 16; ++f) {
                    ds.stages[st].w_neg[f] = ds.stages[st].w_pos[f];
                    fm.alpha[st][f]        = ds.stages[st].w_pos[f];
                    fm.fm_bias[st][f]      = ds.stages[st].bias[f];
                }
            }
            P2CoreV3Eval eds(w_ds, true, false), efm(w_fm, true, false);
            for (int idx = 0; idx < 40; ++idx) {
                const auto& b = ds_boards[static_cast<size_t>(idx)];
                const int ply = std::clamp(bb::popcount(b.P | b.O) - 4, 0, 59);
                P2C_CHECK(eds.evaluate_stateless(b.P, b.O, ply).score == efm.evaluate_stateless(b.P, b.O, ply).score);
                P2C_CHECK(eds.evaluate_scalar_ref(b.P, b.O, ply).score == efm.evaluate_scalar_ref(b.P, b.O, ply).score);
            }
        }

        // .p2z round-trip, tail corruption, and mutually exclusive flag rejection
        {
            auto w_rt = make_random_ds_weights(1u);
            const std::string p_ds = "/tmp/p2c_test_e32a_ds.p2z";
            P2C_CHECK(w_rt->save(p_ds));
            auto w_ld = std::make_shared<P2CoreV3Eval::Weights>();
            P2C_CHECK(w_ld->load(p_ds));
            P2C_CHECK(w_ld->has_dual_screlu() && !w_ld->has_folded_fm());
            P2C_CHECK(std::memcmp(w_rt->ds_table.data(), w_ld->ds_table.data(),
                                  sizeof(P2CoreV3Eval::DualScreluTable)) == 0);

            // Tail corruption
            {
                std::FILE* fp = std::fopen(p_ds.c_str(), "r+b");
                P2C_CHECK(fp != nullptr);
                P2C_CHECK(std::fseek(fp, -16, SEEK_END) == 0);
                uint8_t b0 = 0;
                P2C_CHECK(std::fread(&b0, 1, 1, fp) == 1);
                b0 ^= 0xA5u;
                P2C_CHECK(std::fseek(fp, -16, SEEK_END) == 0);
                P2C_CHECK(std::fwrite(&b0, 1, 1, fp) == 1);
                std::fclose(fp);
                auto w_cor = std::make_shared<P2CoreV3Eval::Weights>();
                P2C_CHECK(!w_cor->load(p_ds));
            }
            // Reject kV3FlagDualScrelu combined with FM flags
            for (uint8_t bad_flag : {P2CoreV3Eval::kV3FlagFoldedFm,
                                     P2CoreV3Eval::kV3FlagFoldedFm8,
                                     P2CoreV3Eval::kV3FlagFoldedFmV2}) {
                P2C_CHECK(w_rt->save(p_ds));
                std::FILE* fp = std::fopen(p_ds.c_str(), "r+b");
                P2C_CHECK(fp != nullptr);
                P2CoreV3Eval::P2CoreHeader hdr{};
                P2C_CHECK(std::fread(&hdr, sizeof(hdr), 1, fp) == 1);
                hdr.reserved[0] |= bad_flag;
                P2C_CHECK(std::fseek(fp, 0, SEEK_SET) == 0);
                P2C_CHECK(std::fwrite(&hdr, sizeof(hdr), 1, fp) == 1);
                std::fclose(fp);
                auto w_bad = std::make_shared<P2CoreV3Eval::Weights>();
                P2C_CHECK(!w_bad->load(p_ds));
            }
            std::remove(p_ds.c_str());
        }
        std::printf("[PASS] Phase E32-A Dual-SCReLU (H=16, 551,872 B, mob=0/1, NEON==Scalar bit-exact, sat, FM eq, .p2z & flag reject)\n");
    }

    // Phase E34-A: P2CoreV3 Lazy-NL FastGate (DualScreluTable & FoldedFmTable k=16)
    {
        using p2c::eval::P2CoreEval;
        using p2c::eval::P2CoreV2Eval;
        using p2c::eval::P2CoreV3Eval;
        static_assert(P2CoreV3Eval::kHasFastGate, "P2CoreV3Eval must enable kHasFastGate");
        static_assert(!P2CoreEval::kHasFastGate && !P2CoreV2Eval::kHasFastGate, "v1/v2 must keep kHasFastGate=false");

        Rng64 rng34(0xE34A0001ULL);
        std::vector<Board> fg_boards;
        fg_boards.reserve(40);
        for (int g = 0; g < 80 && fg_boards.size() < 40u; ++g) {
            Board b = Board::initial();
            const int steps = 8 + static_cast<int>(rng34.next() % 38u);
            for (int t = 0; t < steps; ++t) {
                uint64_t mv = bb::get_moves(b.P, b.O);
                if (mv == 0ULL) {
                    if (bb::get_moves(b.O, b.P) == 0ULL) break;
                    b = apply_pass(b);
                    continue;
                }
                const int cnt = bb::popcount(mv);
                int pick = static_cast<int>(rng34.next() % static_cast<uint64_t>(cnt));
                uint64_t m = mv;
                for (int k = 0; k < pick; ++k) m &= (m - 1ULL);
                const int sq = bb::ctz(m);
                b = apply_move(b, sq, bb::calc_flip(b.P, b.O, sq));
            }
            if (bb::get_moves(b.P, b.O) != 0ULL) fg_boards.push_back(b);
        }
        P2C_CHECK(fg_boards.size() == 40u);

        auto make_v3_base = [&](uint64_t seed) {
            Rng64 r(seed);
            auto w = std::make_shared<P2CoreV3Eval::Weights>(P2CoreV3Eval::kMaxStages);
            for (int st = 0; st < 60; ++st) {
                auto& tab = w->stages[static_cast<size_t>(st)];
                tab.linear_bias = static_cast<int32_t>(static_cast<int64_t>(r.next() % 1025ULL) - 512);
                for (int i = 0; i < P2CoreV3Eval::kSurplusStates; ++i)
                    tab.surplus[i] = static_cast<int16_t>(static_cast<int64_t>(r.next() % 257ULL) - 128);
                for (int i = 0; i < P2CoreV3Eval::kParityStates; ++i)
                    tab.parity_lut[i] = static_cast<int16_t>(static_cast<int64_t>(r.next() % 129ULL) - 64);
                for (int i = 0; i < P2CoreV3Eval::kPotMobStates; ++i)
                    tab.potmob_diff[i] = static_cast<int16_t>(static_cast<int64_t>(r.next() % 129ULL) - 64);
                for (int i = 0; i < P2CoreV3Eval::kEdgeStabStates; ++i)
                    tab.edge_stab_diff[i] = static_cast<int16_t>(static_cast<int64_t>(r.next() % 129ULL) - 64);
                for (int k = 0; k < 512; ++k) {
                    const uint32_t idx = static_cast<uint32_t>(r.next() % P2CoreV3Eval::kV3NumI8States);
                    tab.w_i8[idx] = static_cast<int8_t>(static_cast<int64_t>(r.next() % 129ULL) - 64);
                }
            }
            return w;
        };

        auto w_ds = make_v3_base(0xE34AD501ULL);
        {
            Rng64 r(0xE34AD502ULL);
            w_ds->ds_table.resize(1);
            auto& ds = w_ds->ds_table[0];
            ds.enabled = 1u;
            ds.use_exact_mob = 1u;
            for (int t = 0; t < 5; ++t)
                for (int s = 0; s < 6561; ++s)
                    for (int f = 0; f < 16; ++f)
                        ds.v_pat[t][s][f] = static_cast<int8_t>(static_cast<int64_t>(r.next() % 65ULL) - 32);
            for (int st = 0; st < 60; ++st) {
                ds.stage_enabled[st] = 1u;
                for (int f = 0; f < 16; ++f) {
                    ds.stages[st].bias[f]  = static_cast<int16_t>(static_cast<int64_t>(r.next() % 65ULL) - 32);
                    ds.stages[st].w_pos[f] = static_cast<int16_t>(static_cast<int64_t>(r.next() % 129ULL) - 64);
                    ds.stages[st].w_neg[f] = static_cast<int16_t>(static_cast<int64_t>(r.next() % 129ULL) - 64);
                }
            }
        }

        auto w_fm = make_v3_base(0xE34AF161ULL);
        {
            Rng64 r(0xE34AF162ULL);
            w_fm->fm_table.resize(1);
            auto& fm = w_fm->fm_table[0];
            fm.enabled = 1u;
            for (int t = 0; t < 5; ++t)
                for (int s = 0; s < 6561; ++s)
                    for (int f = 0; f < 16; ++f)
                        fm.v_pat[t][s][f] = static_cast<int8_t>(static_cast<int64_t>(r.next() % 65ULL) - 32);
            for (int st = 0; st < 60; ++st) {
                fm.stage_enabled[st] = 1u;
                for (int f = 0; f < 16; ++f) {
                    fm.fm_bias[st][f] = static_cast<int16_t>(static_cast<int64_t>(r.next() % 65ULL) - 32);
                    fm.alpha[st][f]   = static_cast<int16_t>(static_cast<int64_t>(r.next() % 129ULL) - 64);
                }
            }
        }

        auto verify_lazy_nl = [&](const std::shared_ptr<P2CoreV3Eval::Weights>& w) {
            auto w_pat = std::make_shared<P2CoreV3Eval::Weights>(*w);
            for (auto& tab : w_pat->stages) {
                std::memset(tab.parity_lut, 0, sizeof(tab.parity_lut));
                std::memset(tab.potmob_diff, 0, sizeof(tab.potmob_diff));
                std::memset(tab.edge_stab_diff, 0, sizeof(tab.edge_stab_diff));
            }
            P2CoreV3Eval ev_full(w, true, false);
            P2CoreV3Eval ev_lin(w, false, false);
            P2CoreV3Eval ev_pat(w_pat, false, false);
            int stage1_hits = 0;
            int d2_stage1_hits = 0;
            for (const auto& b : fg_boards) {
                const int ply = std::clamp(bb::popcount(b.P | b.O) - 4, 0, 59);
                const uint64_t mv = bb::get_moves(b.P, b.O);
                const int16_t full_sc = ev_full.evaluate_scalar_ref(b.P, b.O, ply).score;
                const int16_t lin_sc  = ev_lin.evaluate_scalar_ref(b.P, b.O, ply).score;
                const int16_t pat_sc  = ev_pat.evaluate_scalar_ref(b.P, b.O, ply).score;
                const int32_t gpad    = ev_full.stage_max_glob_units(ply);
                P2C_CHECK(gpad > 0);
                P2C_CHECK(std::abs(static_cast<int>(lin_sc) - static_cast<int>(pat_sc)) <= gpad);

                ev_full.reset(b.P, b.O);
                ev_lin.reset(b.P, b.O);

                // 1. Large margin -> miss, exact match with full score
                bool hit1 = true, hit2 = true;
                const auto o1 = ev_full.evaluate_lazy(b.P, b.O, ply, lin_sc - 1, lin_sc + 1, 20000, hit1);
                const auto o2 = ev_full.evaluate_lazy_with_moves(b.P, b.O, ply, mv, lin_sc - 1, lin_sc + 1, 20000, hit2);
                P2C_CHECK(!hit1 && !hit2);
                P2C_CHECK(o1.score == full_sc && o2.score == full_sc);

                // 2. Stage-0 far-above & far-below windows -> lazy hit, exact 0-bit match with pat_sc
                const int a_hi = std::max<int>(lin_sc, pat_sc) + 2000 + gpad;
                const int a_lo = std::min<int>(lin_sc, pat_sc) - 2001 - gpad;
                bool h_hi1 = false, h_hi2 = false, h_lo1 = false, h_lo2 = false;
                const auto r_hi1 = ev_full.evaluate_lazy(b.P, b.O, ply, a_hi, a_hi + 1, 448, h_hi1);
                const auto r_hi2 = ev_full.evaluate_lazy_with_moves(b.P, b.O, ply, mv, a_hi, a_hi + 1, 448, h_hi2);
                const auto r_lo1 = ev_full.evaluate_lazy(b.P, b.O, ply, a_lo, a_lo + 1, 448, h_lo1);
                const auto r_lo2 = ev_full.evaluate_lazy_with_moves(b.P, b.O, ply, mv, a_lo, a_lo + 1, 448, h_lo2);
                P2C_CHECK(h_hi1 && h_hi2 && h_lo1 && h_lo2);
                P2C_CHECK(r_hi1.score == pat_sc && r_hi2.score == pat_sc);
                P2C_CHECK(r_lo1.score == pat_sc && r_lo2.score == pat_sc);
                P2C_CHECK(r_hi1.sigma == 0u && r_lo2.sigma == 0u);

                // 2b. Stage-1 mid band: Stage-0 misses (inside +/- gpad), Stage-1 hits -> returns lin_sc
                {
                    const int fg_m = 100;
                    int s1_a, s1_b;
                    if (lin_sc >= pat_sc) {
                        s1_b = static_cast<int>(lin_sc) - fg_m;
                        s1_a = s1_b - 1;
                    } else {
                        s1_a = static_cast<int>(lin_sc) + fg_m;
                        s1_b = s1_a + 1;
                    }
                    const bool s0_miss = (pat_sc < s1_b + fg_m + gpad) && (pat_sc > s1_a - fg_m - gpad);
                    if (s0_miss) {
                        bool hs1 = false, hs1m = false;
                        const auto rs1  = ev_full.evaluate_lazy(b.P, b.O, ply, s1_a, s1_b, fg_m, hs1);
                        const auto rs1m = ev_full.evaluate_lazy_with_moves(b.P, b.O, ply, mv, s1_a, s1_b, fg_m, hs1m);
                        P2C_CHECK(hs1 && hs1m && rs1.score == lin_sc && rs1m.score == lin_sc);
                        ++stage1_hits;
                    }
                }

                // 3. Negative margin safely clamped to 0
                bool h_neg = false;
                const auto r_neg = ev_full.evaluate_lazy(b.P, b.O, ply, a_hi, a_hi + 1, -500, h_neg);
                P2C_CHECK(h_neg && r_neg.score == pat_sc);

                // 4. use_nl_head_ == false -> always out_lazy_hit == false
                bool h_lin1 = true, h_lin2 = true;
                const auto rl1 = ev_lin.evaluate_lazy(b.P, b.O, ply, a_hi, a_hi + 1, 0, h_lin1);
                const auto rl2 = ev_lin.evaluate_lazy_with_moves(b.P, b.O, ply, mv, a_lo, a_lo + 1, 0, h_lin2);
                P2C_CHECK(!h_lin1 && !h_lin2 && rl1.score == lin_sc && rl2.score == lin_sc);

                // 5. evaluate_d1_child (use_fg=false, use_fg=true miss/Stage-0 hit/neg-margin)
                P2CoreV3Eval::PreInvertedState d1_st{};
                ev_full.prepare_d1_state(d1_st);
                const int sq = bb::ctz(mv);
                const uint64_t fl = bb::calc_flip(b.P, b.O, sq);
                const uint64_t cP = b.O ^ fl;
                const uint64_t cO = b.P ^ fl ^ (1ULL << sq);
                const int cply = std::min(ply + 1, 59);
                const uint64_t cmv = bb::get_moves(cP, cO);
                const int16_t c_full = ev_full.evaluate_scalar_ref(cP, cO, cply).score;
                const int16_t c_lin  = ev_lin.evaluate_scalar_ref(cP, cO, cply).score;
                const int16_t c_pat  = ev_pat.evaluate_scalar_ref(cP, cO, cply).score;
                const int32_t cgpad  = ev_full.stage_max_glob_units(cply);

                const auto d1_off = ev_full.evaluate_d1_child(d1_st, sq, fl, cP, cO, cply, -SCORE_MAX, SCORE_MAX, 0, false, cmv);
                P2C_CHECK(d1_off.score == c_full);
                const auto d1_miss = ev_full.evaluate_d1_child(d1_st, sq, fl, cP, cO, cply, c_lin - 1, c_lin + 1, 20000, true, cmv);
                P2C_CHECK(d1_miss.score == c_full);
                const auto d1_hi = ev_full.evaluate_d1_child(d1_st, sq, fl, cP, cO, cply, std::max<int>(c_lin, c_pat) + 2000 + cgpad, std::max<int>(c_lin, c_pat) + 2001 + cgpad, 448, true, cmv);
                const auto d1_lo = ev_full.evaluate_d1_child(d1_st, sq, fl, cP, cO, cply, std::min<int>(c_lin, c_pat) - 2001 - cgpad, std::min<int>(c_lin, c_pat) - 2000 - cgpad, 448, true, cmv);
                const auto d1_neg = ev_full.evaluate_d1_child(d1_st, sq, fl, cP, cO, cply, std::max<int>(c_lin, c_pat) + 2000 + cgpad, std::max<int>(c_lin, c_pat) + 2001 + cgpad, -500, true, cmv);
                P2C_CHECK(d1_hi.score == c_pat && d1_lo.score == c_pat && d1_neg.score == c_pat);

                // 6. Phase E35-A: eval_score_from_d2_state_lazy (Stage-0 cut/nocut, Stage-1 mid, NL boundary, lin fallback)
                P2CoreV3Eval::PreInvertedState d2_st{};
                ev_full.prepare_d2_state(d2_st);
                const int16_t d2_ref = ev_full.eval_score_from_d2_state(ply, d2_st);
                P2C_CHECK(d2_ref == full_sc);
                const int16_t d2_s0_hi = ev_full.eval_score_from_d2_state_lazy(ply, d2_st, pat_sc - 4000 - gpad, pat_sc - 2000 - gpad, 448);
                const int16_t d2_s0_lo = ev_full.eval_score_from_d2_state_lazy(ply, d2_st, pat_sc + 2000 + gpad, pat_sc + 4000 + gpad, 448);
                const int16_t d2_s0_in = ev_full.eval_score_from_d2_state_lazy(ply, d2_st, pat_sc - 2000 - gpad, pat_sc + 2000 + gpad, 448);
                P2C_CHECK(d2_s0_hi == pat_sc && d2_s0_lo == pat_sc && d2_s0_in == pat_sc);
                const int16_t d2_nl = ev_full.eval_score_from_d2_state_lazy(ply, d2_st, full_sc - 1, full_sc + 1, 20000);
                P2C_CHECK(d2_nl == full_sc);
                // Stage-1 mid band for d2_state_lazy
                {
                    const int fg_m = 100;
                    const int m0 = fg_m + gpad;
                    int clo, chi;
                    if (lin_sc >= pat_sc) {
                        chi = static_cast<int>(lin_sc) - fg_m;
                        clo = chi - 4000;
                    } else {
                        clo = static_cast<int>(lin_sc) + fg_m;
                        chi = clo + 4000;
                    }
                    const bool s0_miss = !(pat_sc <= clo - m0 || pat_sc >= chi + m0 || (pat_sc >= clo + m0 && pat_sc <= chi - m0));
                    if (s0_miss) {
                        const int16_t d2_s1 = ev_full.eval_score_from_d2_state_lazy(ply, d2_st, clo, chi, fg_m);
                        P2C_CHECK(d2_s1 == lin_sc);
                        ++d2_stage1_hits;
                    }
                }
                const int16_t d2_lin_fb = ev_lin.eval_score_from_d2_state_lazy(ply, d2_st, pat_sc - 4000, pat_sc - 2000, 448);
                P2C_CHECK(d2_lin_fb == lin_sc);
            }
            P2C_CHECK(stage1_hits >= 20 && d2_stage1_hits >= 20);
        };
        verify_lazy_nl(w_ds);
        verify_lazy_nl(w_fm);
        std::printf("[PASS] Phase E34-A/E35-A P2CoreV3 Two-Stage Lazy-NL FastGate & d2_state_lazy (Dual-SCReLU + Folded-FM16, Stage-0 pat_sc / Stage-1 lin_sc / NL bit-exact)\n");
    }

    // Phase E35-B: P2CoreV4Eval (40 patterns, 5 NEON regs, 387,520 B/stage)
    {
        static_assert(sizeof(P2CoreV4Eval::StageTable) == 387520u, "StageTableV4 must be 387,520 B");
        static_assert(P2CoreV4Eval::kNumPatterns == 40, "P2CoreV4Eval must have 40 patterns");
        static_assert(P2CoreV4Eval::kNumNeonRegs == 5, "P2CoreV4Eval must use 5 NEON regs");
        static_assert(P2CoreV4Eval::kNumTypes == 10, "P2CoreV4Eval must have 10 types");
        static_assert(P2CoreV4Eval::kTotalStates == 341172, "P2CoreV4Eval kTotalStates == 341,172");
        static_assert(P2CoreV4Eval::kVarStates == 98415, "P2CoreV4Eval kVarStates == 98,415");
        static_assert(P2CoreV4Eval::kHasFastGate && !P2CoreV4Eval::kHasQuadBilinear, "P2CoreV4Eval traits");

        uint64_t rng = 0xE35B0004ULL;
        auto nxt = [&]() -> uint64_t {
            uint64_t z = (rng += 0x9E3779B97F4A7C15ULL);
            z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
            z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
            return z ^ (z >> 31);
        };
        auto make_v4_weights = [&](int n_stages, bool use_ds) {
            auto w = std::make_shared<P2CoreV4Eval::Weights>(n_stages);
            for (int st = 0; st < n_stages; ++st) {
                auto& tab = w->stages[static_cast<size_t>(st)];
                tab.linear_bias = static_cast<int32_t>((st % 11 - 5) * 48);
                tab.stage_shift_a = static_cast<uint8_t>(4u + (st % 4));
                tab.stage_shift_b = static_cast<uint8_t>(4u + ((st + 1) % 4));
                tab.stage_shift_c = static_cast<uint8_t>(4u + ((st + 2) % 4));
                for (int dp = 0; dp < P2CoreV4Eval::kSurplusStates; ++dp)
                    tab.surplus[dp] = static_cast<int16_t>((dp - 32) * 14);
                for (int pm = 0; pm < P2CoreV4Eval::kParityStates; ++pm)
                    tab.parity_lut[pm] = static_cast<int16_t>(static_cast<int64_t>(nxt() % 401ULL) - 200);
                for (int m = 0; m < P2CoreV4Eval::kPotMobStates; ++m)
                    tab.potmob_diff[m] = static_cast<int16_t>((m - 32) * 18);
                for (int e = 0; e < P2CoreV4Eval::kEdgeStabStates; ++e)
                    tab.edge_stab_diff[e] = static_cast<int16_t>((e - 16) * 24);
                for (int k = 0; k < 2048; ++k)
                    tab.w_i8[nxt() % P2CoreV4Eval::kV3NumI8States] = static_cast<int8_t>(static_cast<int64_t>(nxt() % 121ULL) - 60);
                for (int k = 0; k < 1024; ++k)
                    tab.w_i16[nxt() % P2CoreV4Eval::kV3NumI16States] = static_cast<int16_t>(static_cast<int64_t>(nxt() % 601ULL) - 300);
                uint8_t* vp = w->var_ptr(st);
                for (int k = 0; k < 1024; ++k)
                    vp[nxt() % P2CoreV4Eval::kVarStates] = static_cast<uint8_t>(1u + (nxt() % 200ULL));
            }
            if (use_ds) {
                w->ds_table.resize(1);
                auto& ds = w->ds_table[0];
                ds.enabled = 1u;
                ds.use_exact_mob = 1u;
                for (int ft = 0; ft < P2CoreV4Eval::kFmNumTypes; ++ft)
                    for (int s = 0; s < P2CoreV4Eval::kFmStatesPerType; ++s)
                        for (int f = 0; f < 16; ++f)
                            ds.v_pat[ft][s][f] = static_cast<int8_t>(static_cast<int64_t>(nxt() % 81ULL) - 40);
                for (int i = 0; i < P2CoreV4Eval::kSurplusStates; ++i)
                    for (int f = 0; f < 16; ++f) ds.v_surplus[i][f] = static_cast<int8_t>(static_cast<int64_t>(nxt() % 41ULL) - 20);
                for (int i = 0; i < P2CoreV4Eval::kParityStates; ++i)
                    for (int f = 0; f < 16; ++f) ds.v_parity[i][f] = static_cast<int8_t>(static_cast<int64_t>(nxt() % 41ULL) - 20);
                for (int i = 0; i < P2CoreV4Eval::kPotMobStates; ++i)
                    for (int f = 0; f < 16; ++f) ds.v_potmob[i][f] = static_cast<int8_t>(static_cast<int64_t>(nxt() % 41ULL) - 20);
                for (int i = 0; i < P2CoreV4Eval::kEdgeStabStates; ++i)
                    for (int f = 0; f < 16; ++f) ds.v_estab[i][f] = static_cast<int8_t>(static_cast<int64_t>(nxt() % 41ULL) - 20);
                for (int i = 0; i < 32; ++i)
                    for (int f = 0; f < 16; ++f) {
                        ds.v_mymob[i][f]  = static_cast<int8_t>(static_cast<int64_t>(nxt() % 31ULL) - 15);
                        ds.v_oppmob[i][f] = static_cast<int8_t>(static_cast<int64_t>(nxt() % 31ULL) - 15);
                    }
                for (int st = 0; st < n_stages; ++st) {
                    ds.stage_enabled[st] = 1u;
                    for (int f = 0; f < 16; ++f) {
                        ds.stages[st].bias[f]  = static_cast<int16_t>(static_cast<int64_t>(nxt() % 121ULL) - 60);
                        ds.stages[st].w_pos[f] = static_cast<int16_t>(static_cast<int64_t>(nxt() % 601ULL) - 300);
                        ds.stages[st].w_neg[f] = static_cast<int16_t>(static_cast<int64_t>(nxt() % 601ULL) - 300);
                    }
                    for (int m = 0; m < 32; ++m) {
                        ds.stages[st].lin_mymob[m]  = static_cast<int16_t>((m - 10) * 12);
                        ds.stages[st].lin_oppmob[m] = static_cast<int16_t>((10 - m) * 12);
                    }
                    for (int d = 0; d < 65; ++d)
                        ds.stages[st].lin_mob_diff[d] = static_cast<int16_t>((d - 32) * 10);
                }
            } else {
                w->fm_table.resize(1);
                auto& fm = w->fm_table[0];
                fm.enabled = 1u;
                for (int ft = 0; ft < P2CoreV4Eval::kFmNumTypes; ++ft)
                    for (int s = 0; s < P2CoreV4Eval::kFmStatesPerType; ++s)
                        for (int f = 0; f < 16; ++f)
                            fm.v_pat[ft][s][f] = static_cast<int8_t>(static_cast<int64_t>(nxt() % 81ULL) - 40);
                for (int i = 0; i < P2CoreV4Eval::kSurplusStates; ++i)
                    for (int f = 0; f < 16; ++f) fm.v_surplus[i][f] = static_cast<int8_t>(static_cast<int64_t>(nxt() % 41ULL) - 20);
                for (int i = 0; i < P2CoreV4Eval::kParityStates; ++i)
                    for (int f = 0; f < 16; ++f) fm.v_parity[i][f] = static_cast<int8_t>(static_cast<int64_t>(nxt() % 41ULL) - 20);
                for (int i = 0; i < P2CoreV4Eval::kPotMobStates; ++i)
                    for (int f = 0; f < 16; ++f) fm.v_potmob[i][f] = static_cast<int8_t>(static_cast<int64_t>(nxt() % 41ULL) - 20);
                for (int i = 0; i < P2CoreV4Eval::kEdgeStabStates; ++i)
                    for (int f = 0; f < 16; ++f) fm.v_estab[i][f] = static_cast<int8_t>(static_cast<int64_t>(nxt() % 41ULL) - 20);
                for (int st = 0; st < n_stages; ++st) {
                    fm.stage_enabled[st] = 1u;
                    for (int f = 0; f < 16; ++f) {
                        fm.alpha[st][f]   = static_cast<int16_t>(static_cast<int64_t>(nxt() % 601ULL) - 300);
                        fm.fm_bias[st][f] = static_cast<int16_t>(static_cast<int64_t>(nxt() % 121ULL) - 60);
                    }
                }
            }
            w->symmetrize();
            return w;
        };

        auto w4_ds = make_v4_weights(60, true);
        auto w4_fm = make_v4_weights(22, false);

        // Save / Load roundtrip + cross-version reject (v3 <-> v4)
        const std::string p_v4_ds = "/tmp/p2c_test_e35b_v4_ds.p2z";
        const std::string p_v4_fm = "/tmp/p2c_test_e35b_v4_fm.p2z";
        const std::string p_v3_rj = "/tmp/p2c_test_e35b_v3_rj.p2z";
        P2C_CHECK(w4_ds->save(p_v4_ds));
        P2C_CHECK(w4_fm->save(p_v4_fm));
        auto w4_ds_ld = std::make_shared<P2CoreV4Eval::Weights>();
        auto w4_fm_ld = std::make_shared<P2CoreV4Eval::Weights>();
        P2C_CHECK(w4_ds_ld->load(p_v4_ds) && w4_ds_ld->num_stages() == 60 && w4_ds_ld->has_dual_screlu());
        P2C_CHECK(w4_fm_ld->load(p_v4_fm) && w4_fm_ld->num_stages() == 22 && w4_fm_ld->has_folded_fm16());
        {
            auto w3_dummy = std::make_shared<P2CoreV3Eval::Weights>(22);
            P2C_CHECK(w3_dummy->save(p_v3_rj));
            P2CoreV4Eval::Weights w4_bad;
            P2CoreV3Eval::Weights w3_bad;
            P2C_CHECK(!w4_bad.load(p_v3_rj));
            P2C_CHECK(!w3_bad.load(p_v4_ds));
        }

        auto verify_v4_suite = [&](const std::shared_ptr<P2CoreV4Eval::Weights>& w) {
            auto w_pat = std::make_shared<P2CoreV4Eval::Weights>(*w);
            for (auto& tab : w_pat->stages) {
                std::memset(tab.parity_lut, 0, sizeof(tab.parity_lut));
                std::memset(tab.potmob_diff, 0, sizeof(tab.potmob_diff));
                std::memset(tab.edge_stab_diff, 0, sizeof(tab.edge_stab_diff));
            }
            P2CoreV4Eval ev_full(w, true, true);
            P2CoreV4Eval ev_lin(w, false, false);
            P2CoreV4Eval ev_pat(w_pat, false, false);

            int d4_checked = 0, inc_checked = 0, s1_hits = 0, d2_s1_hits = 0;
            for (int g = 0; g < 16; ++g) {
                Board b = Board::initial();
                int ply = 0;
                ev_full.reset(b.P, b.O);
                ev_lin.reset(b.P, b.O);
                for (int step = 0; step < 36; ++step) {
                    const uint64_t mv = bb::get_moves(b.P, b.O);
                    if (!mv) {
                        if (!bb::get_moves(b.O, b.P)) break;
                        b = apply_pass(b);
                        ev_full.make_pass();
                        ev_lin.make_pass();
                        continue;
                    }
                    const EvalOutput ref_f = ev_full.evaluate_scalar_ref(b.P, b.O, ply);
                    const EvalOutput inc_f = ev_full.evaluate(b.P, b.O, ply);
                    const EvalOutput st_f  = ev_full.evaluate_stateless(b.P, b.O, ply);
                    const EvalOutput ref_l = ev_lin.evaluate_scalar_ref(b.P, b.O, ply);
                    const EvalOutput ref_p = ev_pat.evaluate_scalar_ref(b.P, b.O, ply);
                    P2C_CHECK(inc_f.score == ref_f.score && inc_f.sigma == ref_f.sigma);
                    P2C_CHECK(st_f.score == ref_f.score && st_f.sigma == ref_f.sigma);
                    P2C_CHECK(ev_full.evaluate_score_only(ply) == ref_f.score);
                    P2C_CHECK(ev_full.evaluate_sigma_only(ply) == ref_f.sigma);
                    ++inc_checked;

                    // D4 8-way symmetry on subset
                    if (step % 5 == 0) {
                        for (int sym = 0; sym < 8; ++sym) {
                            const EvalOutput ds = ev_full.evaluate_stateless(transform_bb(b.P, sym), transform_bb(b.O, sym), ply);
                            P2C_CHECK(ds.score == ref_f.score && ds.sigma == ref_f.sigma);
                        }
                        ++d4_checked;
                    }

                    // d1_child + d2_state + d2->d1 + 2-stage Lazy-NL
                    P2CoreV4Eval::PreInvertedState d1_st{}, d2_st{};
                    ev_full.prepare_d1_state(d1_st);
                    ev_full.prepare_d2_state(d2_st);
                    P2C_CHECK(ev_full.eval_score_from_d2_state(ply, d2_st) == ref_f.score);

                    const int32_t gpad = ev_full.stage_max_glob_units(ply);
                    bool lh = false;
                    const auto r_s0 = ev_full.evaluate_lazy(b.P, b.O, ply, std::max<int>(ref_l.score, ref_p.score) + 2000 + gpad,
                                                            std::max<int>(ref_l.score, ref_p.score) + 2001 + gpad, 448, lh);
                    P2C_CHECK(lh && r_s0.score == ref_p.score);
                    const auto r_ms = ev_full.evaluate_lazy(b.P, b.O, ply, ref_l.score - 1, ref_l.score + 1, 20000, lh);
                    P2C_CHECK(!lh && r_ms.score == ref_f.score && r_ms.sigma == ref_f.sigma);
                    {
                        const int fg_m = 100;
                        int s1_a, s1_b;
                        if (ref_l.score >= ref_p.score) { s1_b = static_cast<int>(ref_l.score) - fg_m; s1_a = s1_b - 1; }
                        else { s1_a = static_cast<int>(ref_l.score) + fg_m; s1_b = s1_a + 1; }
                        if (ref_p.score < s1_b + fg_m + gpad && ref_p.score > s1_a - fg_m - gpad) {
                            bool hs1 = false;
                            const auto rs1 = ev_full.evaluate_lazy_with_moves(b.P, b.O, ply, mv, s1_a, s1_b, fg_m, hs1);
                            P2C_CHECK(hs1 && rs1.score == ref_l.score);
                            ++s1_hits;
                        }
                    }
                    P2C_CHECK(ev_full.eval_score_from_d2_state_lazy(ply, d2_st, ref_p.score - 4000 - gpad, ref_p.score - 2000 - gpad, 448) == ref_p.score);
                    P2C_CHECK(ev_full.eval_score_from_d2_state_lazy(ply, d2_st, ref_f.score - 1, ref_f.score + 1, 20000) == ref_f.score);
                    {
                        const int fg_m = 100, m0 = fg_m + gpad;
                        int clo, chi;
                        if (ref_l.score >= ref_p.score) { chi = static_cast<int>(ref_l.score) - fg_m; clo = chi - 4000; }
                        else { clo = static_cast<int>(ref_l.score) + fg_m; chi = clo + 4000; }
                        if (!(ref_p.score <= clo - m0 || ref_p.score >= chi + m0 || (ref_p.score >= clo + m0 && ref_p.score <= chi - m0))) {
                            P2C_CHECK(ev_full.eval_score_from_d2_state_lazy(ply, d2_st, clo, chi, fg_m) == ref_l.score);
                            ++d2_s1_hits;
                        }
                    }

                    // Pick deterministic move and check d1_child & d2->d1 & unmake_move
                    const int n_mv = bb::popcount(mv);
                    int pick = static_cast<int>(nxt() % static_cast<uint64_t>(n_mv));
                    int sq = 0;
                    uint64_t tm = mv;
                    while (tm) {
                        const int s = bb::ctz(tm);
                        tm &= (tm - 1ULL);
                        if (pick-- == 0) { sq = s; break; }
                    }
                    const uint64_t fl = bb::calc_flip(b.P, b.O, sq);
                    const uint64_t cP = b.O ^ fl;
                    const uint64_t cO = b.P ^ fl ^ (1ULL << sq);
                    const int cply = std::min(59, ply + 1);
                    const EvalOutput c_ref = ev_full.evaluate_scalar_ref(cP, cO, cply);
                    const EvalOutput d1_ev = ev_full.evaluate_d1_child(d1_st, sq, fl, cP, cO, cply, -SCORE_MAX, SCORE_MAX, 0, false);
                    P2C_CHECK(d1_ev.score == c_ref.score);

                    const uint64_t cmv = bb::get_moves(cP, cO);
                    if (cmv) {
                        P2CoreV4Eval::PreInvertedState d2_child{};
                        ev_full.compute_d2_to_d1_state(d2_st, sq, fl, d2_child);
                        const int sq2 = bb::ctz(cmv);
                        const uint64_t fl2 = bb::calc_flip(cP, cO, sq2);
                        const uint64_t gP = cO ^ fl2;
                        const uint64_t gO = cP ^ fl2 ^ (1ULL << sq2);
                        const int gply = std::min(59, cply + 1);
                        const EvalOutput g_ref = ev_full.evaluate_scalar_ref(gP, gO, gply);
                        const EvalOutput d2_d1 = ev_full.evaluate_d1_child(d2_child, sq2, fl2, gP, gO, gply, -SCORE_MAX, SCORE_MAX, 0, false);
                        P2C_CHECK(d2_d1.score == g_ref.score);
                    }

                    ev_full.make_move(b.P, b.O, sq, fl);
                    P2C_CHECK(ev_full.evaluate(cP, cO, cply).score == c_ref.score);
                    ev_full.unmake_move(b.P, b.O, sq, fl);
                    P2C_CHECK(ev_full.evaluate(b.P, b.O, ply).score == ref_f.score);

                    ev_full.make_move(b.P, b.O, sq, fl);
                    ev_lin.make_move(b.P, b.O, sq, fl);
                    b = apply_move(b, sq, fl);
                    ++ply;
                }
            }
            P2C_CHECK(d4_checked >= 50 && inc_checked >= 300 && s1_hits >= 5 && d2_s1_hits >= 5);
        };

        verify_v4_suite(w4_ds_ld);
        verify_v4_suite(w4_fm_ld);
        std::remove(p_v4_ds.c_str());
        std::remove(p_v4_fm.c_str());
        std::remove(p_v3_rj.c_str());
        std::printf("[PASS] Phase E35-B P2CoreV4Eval (40 pats, 5 NEON regs, 387520 B/stage, D4, inc/d1/d2->d1 bit-exact, 2-stage Lazy-NL, .p2z v4 roundtrip & v3 reject)\n");
    }


    // =========================================================================
    // Phase E37-B: Zero-LUT D4 Triangular Canonical Compression (P2CoreV3CanonEval)
    // =========================================================================
    {
        static_assert(std::is_same_v<P2CoreV3CanonEval::Weights, P2CoreV3Eval::Weights>,
                      "P2CoreV3CanonEval::Weights must alias P2CoreV3Eval::Weights");
        static_assert(sizeof(P2CoreV3Eval::CanonStageTableV3) == 483968,
                      "CanonStageTableV3 must be 483968 bytes");
        static_assert(alignof(P2CoreV3Eval::CanonStageTableV3) == 64,
                      "CanonStageTableV3 must be 64-byte aligned");

        auto make_v3_weights = [](uint64_t seed, int n_stages, bool use_ds) {
            uint64_t s = seed;
            auto nxt = [&]() -> uint64_t {
                uint64_t z = (s += 0x9E3779B97F4A7C15ULL);
                z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
                z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
                return z ^ (z >> 31);
            };
            auto w = std::make_shared<P2CoreV3Eval::Weights>(n_stages);
            for (int st = 0; st < n_stages; ++st) {
                auto& tab = w->stages[static_cast<size_t>(st)];
                tab.linear_bias = static_cast<int32_t>(static_cast<int64_t>(nxt() % 401ULL) - 200);
                for (int i = 0; i < P2CoreV3Eval::kSurplusStates; ++i)
                    tab.surplus[i] = static_cast<int16_t>(static_cast<int64_t>(nxt() % 121ULL) - 60);
                for (int i = 0; i < P2CoreV3Eval::kParityStates; ++i)
                    tab.parity_lut[i] = static_cast<int16_t>(static_cast<int64_t>(nxt() % 81ULL) - 40);
                for (int i = 0; i < P2CoreV3Eval::kPotMobStates; ++i)
                    tab.potmob_diff[i] = static_cast<int16_t>(static_cast<int64_t>(nxt() % 81ULL) - 40);
                for (int i = 0; i < P2CoreV3Eval::kEdgeStabStates; ++i)
                    tab.edge_stab_diff[i] = static_cast<int16_t>(static_cast<int64_t>(nxt() % 81ULL) - 40);
                for (int k = 0; k < 2048; ++k) {
                    const uint32_t id = static_cast<uint32_t>(nxt() % P2CoreV3Eval::kV3NumI8States);
                    tab.w_i8[id] = static_cast<int8_t>(static_cast<int64_t>(nxt() % 81ULL) - 40);
                }
                for (int k = 0; k < 1024; ++k) {
                    const uint32_t id = static_cast<uint32_t>(nxt() % P2CoreV3Eval::kV3NumI16States);
                    tab.w_i16[id] = static_cast<int16_t>(static_cast<int64_t>(nxt() % 161ULL) - 80);
                }
            }
            if (use_ds) {
                w->ds_table.resize(1);
                auto& ds = w->ds_table[0];
                ds.enabled = 1u;
                ds.use_exact_mob = 1u;
                for (int ft = 0; ft < P2CoreV3Eval::kFmNumTypes; ++ft)
                    for (int st_i = 0; st_i < P2CoreV3Eval::kFmStatesPerType; ++st_i)
                        for (int h = 0; h < 16; ++h)
                            ds.v_pat[ft][st_i][h] = static_cast<int8_t>(static_cast<int64_t>(nxt() % 61ULL) - 30);
                for (int i = 0; i < P2CoreV3Eval::kSurplusStates; ++i)
                    for (int h = 0; h < 16; ++h) ds.v_surplus[i][h] = static_cast<int8_t>(static_cast<int64_t>(nxt() % 41ULL) - 20);
                for (int i = 0; i < P2CoreV3Eval::kParityStates; ++i)
                    for (int h = 0; h < 16; ++h) ds.v_parity[i][h] = static_cast<int8_t>(static_cast<int64_t>(nxt() % 41ULL) - 20);
                for (int i = 0; i < P2CoreV3Eval::kPotMobStates; ++i)
                    for (int h = 0; h < 16; ++h) ds.v_potmob[i][h] = static_cast<int8_t>(static_cast<int64_t>(nxt() % 41ULL) - 20);
                for (int i = 0; i < P2CoreV3Eval::kEdgeStabStates; ++i)
                    for (int h = 0; h < 16; ++h) ds.v_estab[i][h] = static_cast<int8_t>(static_cast<int64_t>(nxt() % 41ULL) - 20);
                for (int i = 0; i < 32; ++i)
                    for (int h = 0; h < 16; ++h) {
                        ds.v_mymob[i][h]  = static_cast<int8_t>(static_cast<int64_t>(nxt() % 31ULL) - 15);
                        ds.v_oppmob[i][h] = static_cast<int8_t>(static_cast<int64_t>(nxt() % 31ULL) - 15);
                    }
                for (int st = 0; st < n_stages; ++st) {
                    ds.stage_enabled[st] = 1u;
                    for (int h = 0; h < 16; ++h) {
                        ds.stages[st].bias[h]  = static_cast<int16_t>(static_cast<int64_t>(nxt() % 121ULL) - 60);
                        ds.stages[st].w_pos[h] = static_cast<int16_t>(static_cast<int64_t>(nxt() % 601ULL) - 300);
                        ds.stages[st].w_neg[h] = static_cast<int16_t>(static_cast<int64_t>(nxt() % 601ULL) - 300);
                    }
                    for (int m = 0; m < 32; ++m) {
                        ds.stages[st].lin_mymob[m]  = static_cast<int16_t>((m - 10) * 12);
                        ds.stages[st].lin_oppmob[m] = static_cast<int16_t>((10 - m) * 12);
                    }
                    for (int d = 0; d < 65; ++d)
                        ds.stages[st].lin_mob_diff[d] = static_cast<int16_t>((d - 32) * 10);
                }
            } else {
                w->fm_table.resize(1);
                auto& fm = w->fm_table[0];
                fm.enabled = 1u;
                for (int ft = 0; ft < P2CoreV3Eval::kFmNumTypes; ++ft)
                    for (int st_i = 0; st_i < P2CoreV3Eval::kFmStatesPerType; ++st_i)
                        for (int f = 0; f < 16; ++f)
                            fm.v_pat[ft][st_i][f] = static_cast<int8_t>(static_cast<int64_t>(nxt() % 61ULL) - 30);
                for (int i = 0; i < P2CoreV3Eval::kSurplusStates; ++i)
                    for (int f = 0; f < 16; ++f) fm.v_surplus[i][f] = static_cast<int8_t>(static_cast<int64_t>(nxt() % 41ULL) - 20);
                for (int i = 0; i < P2CoreV3Eval::kParityStates; ++i)
                    for (int f = 0; f < 16; ++f) fm.v_parity[i][f] = static_cast<int8_t>(static_cast<int64_t>(nxt() % 41ULL) - 20);
                for (int i = 0; i < P2CoreV3Eval::kPotMobStates; ++i)
                    for (int f = 0; f < 16; ++f) fm.v_potmob[i][f] = static_cast<int8_t>(static_cast<int64_t>(nxt() % 41ULL) - 20);
                for (int i = 0; i < P2CoreV3Eval::kEdgeStabStates; ++i)
                    for (int f = 0; f < 16; ++f) fm.v_estab[i][f] = static_cast<int8_t>(static_cast<int64_t>(nxt() % 41ULL) - 20);
                for (int st = 0; st < n_stages; ++st) {
                    fm.stage_enabled[st] = 1u;
                    for (int f = 0; f < 16; ++f) {
                        fm.alpha[st][f]   = static_cast<int16_t>(static_cast<int64_t>(nxt() % 601ULL) - 300);
                        fm.fm_bias[st][f] = static_cast<int16_t>(static_cast<int64_t>(nxt() % 121ULL) - 60);
                    }
                }
            }
            w->symmetrize();
            P2C_CHECK(w->has_canon_v3());
            return w;
        };

        auto w_ds = make_v3_weights(0xE37B0001ULL, 60, true);
        auto w_fm = make_v3_weights(0xE37B0002ULL, 22, false);

        // .p2z roundtrip must automatically build canon_stages
        const std::string p_ds = "/tmp/p2c_test_e37b_v3_ds.p2z";
        const std::string p_fm = "/tmp/p2c_test_e37b_v3_fm.p2z";
        P2C_CHECK(w_ds->save(p_ds));
        P2C_CHECK(w_fm->save(p_fm));
        auto w_ds_ld = std::make_shared<P2CoreV3Eval::Weights>();
        auto w_fm_ld = std::make_shared<P2CoreV3Eval::Weights>();
        P2C_CHECK(w_ds_ld->load(p_ds) && w_ds_ld->has_canon_v3());
        P2C_CHECK(w_fm_ld->load(p_fm) && w_fm_ld->has_canon_v3());

        // Asymmetry rejection check
        {
            auto w_bad = std::make_shared<P2CoreV3Eval::Weights>();
            P2C_CHECK(w_bad->load(p_ds) && w_bad->has_canon_v3());
            // Type 0 (EDGE2X, LR5): state 1 has distinct reflection rev(1) != 1
            const int s_asym = 1;
            const int s_rev = 19683;
            P2C_CHECK(s_asym != s_rev);
            const int8_t orig = w_bad->stages[0].w_i8[P2CoreV3Eval::kV3I8Off[0] + s_rev];
            w_bad->stages[0].w_i8[P2CoreV3Eval::kV3I8Off[0] + s_asym] =
                static_cast<int8_t>((orig == 127) ? 126 : (orig + 1));
            P2C_CHECK(!w_bad->build_canon_v3());
            P2C_CHECK(!w_bad->has_canon_v3());
        }

        auto verify_canon_suite = [](const std::shared_ptr<P2CoreV3Eval::Weights>& w) {
            P2CoreV3Eval ev_ref(w, true, false);
            P2CoreV3CanonEval ev_can(w, true, false);
            P2CoreV3Eval ev_ref_lin(w, false, false);
            P2CoreV3CanonEval ev_can_lin(w, false, false);
            uint64_t rng = 0xE37B9999ULL;
            auto nxt = [&]() -> uint64_t {
                uint64_t z = (rng += 0x9E3779B97F4A7C15ULL);
                z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
                z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
                return z ^ (z >> 31);
            };
            int checked_pos = 0, checked_d1 = 0, checked_d2 = 0, checked_mo = 0;

            for (int g = 0; g < 16; ++g) {
                Board b = Board::initial();
                int ply = 0;
                ev_ref.reset(b.P, b.O);
                ev_can.reset(b.P, b.O);
                ev_ref_lin.reset(b.P, b.O);
                ev_can_lin.reset(b.P, b.O);

                while (true) {
                    const uint64_t mv = bb::get_moves(b.P, b.O);
                    if (!mv) {
                        if (!bb::get_moves(b.O, b.P)) break;
                        b = Board{b.O, b.P};
                        ev_ref.make_pass();
                        ev_can.make_pass();
                        ev_ref_lin.make_pass();
                        ev_can_lin.make_pass();
                        P2C_CHECK(ev_can.evaluate(b.P, b.O, ply).score == ev_ref.evaluate(b.P, b.O, ply).score);
                        continue;
                    }

                    const int sc_ref_scalar = ev_ref.evaluate_scalar_ref(b.P, b.O, ply).score;
                    const int sc_can_scalar = ev_can.evaluate_scalar_ref(b.P, b.O, ply).score;
                    const int sc_ref_inc    = ev_ref.evaluate(b.P, b.O, ply).score;
                    const int sc_can_inc    = ev_can.evaluate(b.P, b.O, ply).score;
                    const int sc_ref_lin    = ev_ref_lin.evaluate(b.P, b.O, ply).score;
                    const int sc_can_lin    = ev_can_lin.evaluate(b.P, b.O, ply).score;
                    P2C_CHECK(sc_can_scalar == sc_ref_scalar);
                    P2C_CHECK(sc_can_inc == sc_ref_inc);
                    P2C_CHECK(sc_can_inc == sc_ref_scalar);
                    P2C_CHECK(sc_can_lin == sc_ref_lin);
                    ++checked_pos;

                    // D4 8-fold symmetry check on a subset of positions
                    if (g < 3 && (ply % 7 == 0)) {
                        for (int sym = 0; sym < 8; ++sym) {
                            const uint64_t sP = transform_bb(b.P, sym);
                            const uint64_t sO = transform_bb(b.O, sym);
                            P2C_CHECK(ev_can.evaluate_scalar_ref(sP, sO, ply).score == sc_can_scalar);
                        }
                    }

                    // Prepare d1 / d2 states for child bit-exact checks
                    P2CoreV3Eval::PreInvertedState d1_ref{}, d2_ref{};
                    P2CoreV3CanonEval::PreInvertedState d1_can{}, d2_can{};
                    ev_ref.prepare_d1_state(d1_ref);
                    ev_can.prepare_d1_state(d1_can);
                    ev_ref.prepare_d2_state(d2_ref);
                    ev_can.prepare_d2_state(d2_can);
                    P2C_CHECK(ev_can.eval_score_from_d2_state(ply, d2_can) ==
                              ev_ref.eval_score_from_d2_state(ply, d2_ref));

                    int mlist[32];
                    int mc = 0;
                    uint64_t mm = mv;
                    while (mm) { mlist[mc++] = bb::ctz(mm); mm &= mm - 1; }
                    const int pick = mlist[nxt() % static_cast<size_t>(mc)];

                    for (int mi = 0; mi < mc; ++mi) {
                        const int sq = mlist[mi];
                        const uint64_t fl = bb::calc_flip(b.P, b.O, sq);
                        const uint64_t cP = b.O ^ fl;
                        const uint64_t cO = b.P ^ fl ^ (1ULL << sq);
                        const int cply = std::min(59, ply + 1);

                        // MO delta
                        P2C_CHECK(ev_can.eval_mo_delta_neon(d1_can, sq, fl, cply) ==
                                  ev_ref.eval_mo_delta_neon(d1_ref, sq, fl, cply));
                        ++checked_mo;

                        // d1 child (exact & lazy)
                        const int d1_r = ev_ref.evaluate_d1_child(d1_ref, sq, fl, cP, cO, cply, -SCORE_MAX, SCORE_MAX, 0, false).score;
                        const int d1_c = ev_can.evaluate_d1_child(d1_can, sq, fl, cP, cO, cply, -SCORE_MAX, SCORE_MAX, 0, false).score;
                        P2C_CHECK(d1_c == d1_r);
                        const int d1_rl = ev_ref.evaluate_d1_child(d1_ref, sq, fl, cP, cO, cply, d1_r - 1600, d1_r - 1599, 0, true).score;
                        const int d1_cl = ev_can.evaluate_d1_child(d1_can, sq, fl, cP, cO, cply, d1_r - 1600, d1_r - 1599, 0, true).score;
                        P2C_CHECK(d1_cl == d1_rl);
                        ++checked_d1;

                        // d2 -> d1 on selected move
                        if (sq == pick) {
                            P2CoreV3Eval::PreInvertedState c_d1_ref{};
                            P2CoreV3CanonEval::PreInvertedState c_d1_can{};
                            ev_ref.compute_d2_to_d1_state(d2_ref, sq, fl, c_d1_ref);
                            ev_can.compute_d2_to_d1_state(d2_can, sq, fl, c_d1_can);
                            const uint64_t cmv = bb::get_moves(cP, cO);
                            if (cmv) {
                                const int sq2 = bb::ctz(cmv);
                                const uint64_t fl2 = bb::calc_flip(cP, cO, sq2);
                                const uint64_t gP = cO ^ fl2;
                                const uint64_t gO = cP ^ fl2 ^ (1ULL << sq2);
                                const int gply = std::min(59, cply + 1);
                                const int d2_r = ev_ref.evaluate_d1_child(c_d1_ref, sq2, fl2, gP, gO, gply, -SCORE_MAX, SCORE_MAX, 0, false).score;
                                const int d2_c = ev_can.evaluate_d1_child(c_d1_can, sq2, fl2, gP, gO, gply, -SCORE_MAX, SCORE_MAX, 0, false).score;
                                P2C_CHECK(d2_c == d2_r);
                                ++checked_d2;
                            }
                        }
                    }

                    const uint64_t fl = bb::calc_flip(b.P, b.O, pick);
                    ev_ref.make_move(b.P, b.O, pick, fl);
                    ev_can.make_move(b.P, b.O, pick, fl);
                    ev_ref_lin.make_move(b.P, b.O, pick, fl);
                    ev_can_lin.make_move(b.P, b.O, pick, fl);
                    b = apply_move(b, pick, fl);
                    ++ply;
                }
            }
            P2C_CHECK(checked_pos >= 300 && checked_d1 >= 1000 && checked_d2 >= 200 && checked_mo >= 1000);
        };

        verify_canon_suite(w_ds_ld);
        verify_canon_suite(w_fm_ld);
        std::remove(p_ds.c_str());
        std::remove(p_fm.c_str());
        std::printf("[PASS] Phase E37-B P2CoreV3CanonEval (Zero-LUT D4 canon, 483968 B/stage, shared Weights, DualScrelu & FoldedFm16 bit-exact, inc/d1/d2/mo/lazy, asymmetry reject)\n");
    }


    // Phase E41: Dual-SCReLU H=32 (DualScreluTableT<32>, int64_t overflow-free, NEON==Scalar, CanonD4, Lazy-NL, .p2z)
    {
        using Eval3 = p2c::eval::P2CoreV3Eval;
        using Canon3 = p2c::eval::P2CoreV3CanonEval;
        static_assert(sizeof(Eval3::DualScreluTable32) == 1088320u,
                      "DualScreluTable32 must be exactly 1,088,320 bytes");
        static_assert(sizeof(Eval3::DualScreluTable32::StageDs) == 512u,
                      "DualScreluTable32::StageDs must be exactly 512 bytes");

        // 1. int64_t overflow-free saturation test: 32 * 4096 * 32767 = 4,294,836,224 > INT32_MAX
        {
            auto ds_ext = std::make_unique<Eval3::DualScreluTable32>();
            ds_ext->enabled = 1u;
            ds_ext->use_exact_mob = 0u;
            ds_ext->stage_enabled[5] = 1u;
            for (int f = 0; f < 32; ++f) {
                ds_ext->stages[5].bias[f]  = 1024;
                ds_ext->stages[5].w_pos[f] = 4096;
                ds_ext->stages[5].w_neg[f] = -4096;
                for (int ft = 0; ft < Eval3::kFmNumTypes; ++ft) {
                    for (int s = 0; s < Eval3::kFmStatesPerType; ++s) {
                        ds_ext->v_pat[ft][s][f] = 127;
                    }
                }
            }
            uint16_t eff_z[Eval3::kNumPatterns]{};
            const int32_t q3_pos = Eval3::eval_dual_screlu_q3_from_eff(*ds_ext, 5, eff_z, 10, 0, 32, 16, 0, 0);
            const int64_t expected_dot_pos = 32LL * 4096LL * 32767LL;
            const int32_t expected_q3_pos  = static_cast<int32_t>((expected_dot_pos + 128LL) >> 8);
            P2C_CHECK(q3_pos == expected_q3_pos && q3_pos > 16000000);

            for (int f = 0; f < 32; ++f) {
                ds_ext->stages[5].bias[f] = -1024;
                for (int ft = 0; ft < Eval3::kFmNumTypes; ++ft) {
                    for (int s = 0; s < Eval3::kFmStatesPerType; ++s) {
                        ds_ext->v_pat[ft][s][f] = -127;
                    }
                }
            }
            const int32_t q3_neg = Eval3::eval_dual_screlu_q3_from_eff(*ds_ext, 5, eff_z, 10, 0, 32, 16, 0, 0);
            const int64_t expected_dot_neg = -32LL * 4096LL * 32767LL;
            const int32_t expected_q3_neg  = Eval3::asr64_8(expected_dot_neg + 128LL);
            P2C_CHECK(q3_neg == expected_q3_neg && q3_neg < -16000000);
        }

        // 2. Random DualScreluTable32 round-trip, flag rejection, NEON==Scalar, CanonD4, D4 invariance, Lazy-NL
        uint64_t rng = 0xE410CAFEBABE1234ULL;
        auto nxt = [&]() -> uint64_t {
            rng ^= rng << 13; rng ^= rng >> 7; rng ^= rng << 17;
            return rng;
        };
        for (int mob_mode = 0; mob_mode <= 1; ++mob_mode) {
            auto w = std::make_shared<Eval3::Weights>(22);
            for (int st = 0; st < 22; ++st) {
                auto& tab = w->stages[static_cast<size_t>(st)];
                tab.linear_bias = static_cast<int32_t>(static_cast<int>(nxt() % 201u) - 100);
                for (int i = 0; i < Eval3::kSurplusStates; ++i)
                    tab.surplus[i] = static_cast<int16_t>(static_cast<int>(nxt() % 41u) - 20);
                for (int k = 0; k < 2048; ++k) {
                    const uint32_t id = static_cast<uint32_t>(nxt() % Eval3::kV3NumI8States);
                    tab.w_i8[id] = static_cast<int8_t>(static_cast<int>(nxt() % 41u) - 20);
                }
                for (int k = 0; k < 1024; ++k) {
                    const uint32_t id = static_cast<uint32_t>(nxt() % Eval3::kV3NumI16States);
                    tab.w_i16[id] = static_cast<int16_t>(static_cast<int>(nxt() % 61u) - 30);
                }
                for (int i = 0; i < Eval3::kParityStates; ++i)
                    tab.parity_lut[i] = static_cast<int16_t>(static_cast<int>(nxt() % 31u) - 15);
                for (int i = 0; i < Eval3::kPotMobStates; ++i)
                    tab.potmob_diff[i] = static_cast<int16_t>(static_cast<int>(nxt() % 31u) - 15);
                for (int i = 0; i < Eval3::kEdgeStabStates; ++i)
                    tab.edge_stab_diff[i] = static_cast<int16_t>(static_cast<int>(nxt() % 31u) - 15);
            }
            w->ds_table32.resize(1);
            auto& ds = w->ds_table32[0];
            ds.enabled = 1u;
            ds.use_exact_mob = static_cast<uint8_t>(mob_mode);
            for (int st = 0; st < 22; ++st) {
                ds.stage_enabled[st] = 1u;
                for (int f = 0; f < 32; ++f) {
                    ds.stages[st].bias[f]  = static_cast<int16_t>(static_cast<int>(nxt() % 201u) - 100);
                    ds.stages[st].w_pos[f] = static_cast<int16_t>(static_cast<int>(nxt() % 1601u) - 800);
                    ds.stages[st].w_neg[f] = static_cast<int16_t>(static_cast<int>(nxt() % 1601u) - 800);
                }
                if (mob_mode) {
                    for (int m = 0; m < Eval3::kMobStates; ++m) {
                        ds.stages[st].lin_mymob[m]  = static_cast<int16_t>(static_cast<int>(nxt() % 101u) - 50);
                        ds.stages[st].lin_oppmob[m] = static_cast<int16_t>(static_cast<int>(nxt() % 101u) - 50);
                    }
                    for (int d = 0; d < Eval3::kMobDiffStates; ++d) {
                        ds.stages[st].lin_mob_diff[d] = static_cast<int16_t>(static_cast<int>(nxt() % 101u) - 50);
                    }
                }
            }
            for (int ft = 0; ft < Eval3::kFmNumTypes; ++ft) {
                for (int s = 0; s < Eval3::kFmStatesPerType; ++s) {
                    for (int f = 0; f < 32; ++f) {
                        ds.v_pat[ft][s][f] = static_cast<int8_t>(static_cast<int>(nxt() % 65u) - 32);
                    }
                }
            }
            for (int i = 0; i < Eval3::kSurplusStates; ++i)
                for (int f = 0; f < 32; ++f) ds.v_surplus[i][f] = static_cast<int8_t>(static_cast<int>(nxt() % 33u) - 16);
            for (int i = 0; i < Eval3::kParityStates; ++i)
                for (int f = 0; f < 32; ++f) ds.v_parity[i][f] = static_cast<int8_t>(static_cast<int>(nxt() % 33u) - 16);
            for (int i = 0; i < Eval3::kPotMobStates; ++i)
                for (int f = 0; f < 32; ++f) ds.v_potmob[i][f] = static_cast<int8_t>(static_cast<int>(nxt() % 33u) - 16);
            for (int i = 0; i < Eval3::kEdgeStabStates; ++i)
                for (int f = 0; f < 32; ++f) ds.v_estab[i][f] = static_cast<int8_t>(static_cast<int>(nxt() % 33u) - 16);
            if (mob_mode) {
                for (int i = 0; i < Eval3::kMobStates; ++i) {
                    for (int f = 0; f < 32; ++f) {
                        ds.v_mymob[i][f]  = static_cast<int8_t>(static_cast<int>(nxt() % 33u) - 16);
                        ds.v_oppmob[i][f] = static_cast<int8_t>(static_cast<int>(nxt() % 33u) - 16);
                    }
                }
            }
            w->symmetrize();
            P2C_CHECK(w->has_dual_screlu32() && w->has_dual_screlu() && !w->has_dual_screlu16());

            const std::string p_ds32 = "/tmp/p2c_test_e41_ds32.p2z";
            std::remove(p_ds32.c_str());
            P2C_CHECK(w->save(p_ds32));

            auto w_ld = std::make_shared<Eval3::Weights>();
            P2C_CHECK(w_ld->load(p_ds32));
            P2C_CHECK(w_ld->has_dual_screlu32() && w_ld->has_dual_screlu() && !w_ld->has_dual_screlu16());
            P2C_CHECK(std::memcmp(w->ds_table32.data(), w_ld->ds_table32.data(), sizeof(Eval3::DualScreluTable32)) == 0);

            // Reject invalid flag coexistence (DS16 | DS32 and DS32 | FM16)
            if (mob_mode == 0) {
                std::vector<uint8_t> raw;
                {
                    std::ifstream ifs(p_ds32, std::ios::binary);
                    raw.assign((std::istreambuf_iterator<char>(ifs)), std::istreambuf_iterator<char>());
                }
                const std::string p_bad = "/tmp/p2c_test_e41_ds32_bad.p2z";
                for (uint8_t bad_flag : {static_cast<uint8_t>(Eval3::kV3FlagDualScrelu | Eval3::kV3FlagDualScrelu32),
                                         static_cast<uint8_t>(Eval3::kV3FlagDualScrelu32 | Eval3::kV3FlagFoldedFm)}) {
                    auto mutated = raw;
                    Eval3::P2CoreHeader hdr{};
                    std::memcpy(&hdr, mutated.data(), sizeof(hdr));
                    hdr.reserved[0] |= bad_flag;
                    std::memcpy(mutated.data(), &hdr, sizeof(hdr));
                    {
                        std::ofstream ofs(p_bad, std::ios::binary);
                        ofs.write(reinterpret_cast<const char*>(mutated.data()), static_cast<std::streamsize>(mutated.size()));
                    }
                    Eval3::Weights w_bad;
                    P2C_CHECK(!w_bad.load(p_bad));
                }
                std::remove(p_bad.c_str());
            }

            P2C_CHECK(w_ld->build_canon_v3());
            Eval3  ev(w_ld, true, false);
            Canon3 ev_can(w_ld, true, false);
            Eval3  ev_lin(w_ld, false, false);

            for (int g = 0; g < 6; ++g) {
                Board b = Board::initial();
                ev.reset(b.P, b.O);
                ev_can.reset(b.P, b.O);
                ev_lin.reset(b.P, b.O);
                int ply = 0;
                for (int step = 0; step < 28; ++step) {
                    const uint64_t mv = bb::get_moves(b.P, b.O);
                    if (!mv) {
                        if (!bb::get_moves(b.O, b.P)) break;
                        b = Board{b.O, b.P};
                        ev.make_pass();
                        ev_can.make_pass();
                        ev_lin.make_pass();
                        continue;
                    }
                    const int16_t sc_inc   = ev.evaluate(b.P, b.O, ply).score;
                    const int16_t sc_stat  = ev.evaluate_stateless(b.P, b.O, ply).score;
                    const int16_t sc_ref   = ev.evaluate_scalar_ref(b.P, b.O, ply).score;
                    const int16_t sc_can   = ev_can.evaluate(b.P, b.O, ply).score;
                    const int16_t sc_lin   = ev_lin.evaluate(b.P, b.O, ply).score;
                    P2C_CHECK(sc_inc == sc_stat);
                    P2C_CHECK(sc_inc == sc_ref);
                    P2C_CHECK(sc_can == sc_stat);
                    // D4 8-symmetry invariance
                    if (step % 7 == 0) {
                        for (int sym = 1; sym < 8; ++sym) {
                            const int16_t sc_sym = ev.evaluate_stateless(
                                p2c::eval::transform_bb(b.P, sym),
                                p2c::eval::transform_bb(b.O, sym), ply).score;
                            P2C_CHECK(sc_sym == sc_stat);
                        }
                    }
                    // Lazy-NL FastGate: tight window triggers full eval == sc_stat; far window skips NL
                    bool lazy_hit = false;
                    const int16_t sc_full = ev.evaluate_lazy(b.P, b.O, ply, sc_stat - 1, sc_stat + 1, 2000, lazy_hit).score;
                    P2C_CHECK(!lazy_hit && sc_full == sc_stat);
                    bool far_hit = false;
                    const int16_t sc_far = ev.evaluate_lazy(b.P, b.O, ply, sc_lin + 4000, sc_lin + 4001, 200, far_hit).score;
                    P2C_CHECK(far_hit && std::abs(sc_far) <= SCORE_MAX);

                    const int cnt = bb::popcount(mv);
                    int pick = static_cast<int>(nxt() % static_cast<uint64_t>(cnt));
                    uint64_t m2 = mv;
                    int sq = 0;
                    while (m2) {
                        const int s = bb::ctz(m2);
                        m2 &= (m2 - 1ULL);
                        if (pick-- == 0) { sq = s; break; }
                    }
                    const uint64_t fl = bb::calc_flip(b.P, b.O, sq);
                    ev.make_move(b.P, b.O, sq, fl);
                    ev_can.make_move(b.P, b.O, sq, fl);
                    ev_lin.make_move(b.P, b.O, sq, fl);
                    b = apply_move(b, sq, fl);
                    ++ply;
                }
            }
            std::remove(p_ds32.c_str());
        }
        std::printf("[PASS] Phase E41 Dual-SCReLU H=32 (1,088,320 B, int64_t no-overflow, NEON==Scalar, CanonD4, D4, Lazy-NL, .p2z roundtrip & flag reject)\n");
    }


    // Phase E42: Dual-SCReLU H=32 Extension (DualScreluL2Head + DualScreluPatExt32)
    {
        using Eval3 = p2c::eval::P2CoreV3Eval;
        using Canon3 = p2c::eval::P2CoreV3CanonEval;
        static_assert(sizeof(Eval3::DualScreluL2Head) == 65344u,
                      "DualScreluL2Head must be exactly 65,344 bytes");
        static_assert(sizeof(Eval3::DualScreluPatExt32) == 629888u,
                      "DualScreluPatExt32 must be exactly 629,888 bytes");

        // 1. Extreme saturation no-overflow check (w1=+/-127, b1=+/-1024, w2=+/-4096, v_pat_ext=+/-127)
        {
            auto ds_ext = std::make_unique<Eval3::DualScreluTable32>();
            auto pat_ext = std::make_unique<Eval3::DualScreluPatExt32>();
            auto l2_ext = std::make_unique<Eval3::DualScreluL2Head>();
            ds_ext->enabled = 1u;
            ds_ext->use_exact_mob = 0u;
            ds_ext->stage_enabled[5] = 1u;
            pat_ext->enabled = 1u;
            l2_ext->enabled = 1u;
            l2_ext->stage_enabled[5] = 1u;

            for (int f = 0; f < 32; ++f) {
                ds_ext->stages[5].bias[f]  = 1024;
                ds_ext->stages[5].w_pos[f] = 4096;
                ds_ext->stages[5].w_neg[f] = -4096;
                for (int ft = 0; ft < Eval3::kFmNumTypes; ++ft) {
                    for (int s = 0; s < Eval3::kFmStatesPerType; ++s) ds_ext->v_pat[ft][s][f] = 127;
                }
                for (int et = 0; et < Eval3::kDsExtNumTypes; ++et) {
                    for (int s = 0; s < Eval3::kFmStatesPerType; ++s) pat_ext->v_pat_ext[et][s][f] = 127;
                }
            }
            for (int j = 0; j < 16; ++j) {
                for (int i = 0; i < 64; ++i) l2_ext->stages[5].w1[j][i] = 127;
                l2_ext->stages[5].b1[j] = 1024;
                l2_ext->stages[5].w2[j] = 4096;
            }
            uint16_t eff_z[Eval3::kNumPatterns]{};
            const int32_t q3_pos = Eval3::eval_dual_screlu_q3_from_eff(
                *ds_ext, 5, eff_z, 10, 0, 32, 16, 0, 0, pat_ext.get(), l2_ext.get());
            const int32_t exp_skip_pos = Eval3::asr64_8(32LL * 4096LL * 32767LL + 128LL);
            const int32_t exp_l2_pos   = Eval3::asr64_8(16LL * 4096LL * 4096LL + 128LL);
            P2C_CHECK(q3_pos == exp_skip_pos + exp_l2_pos);

            // Negative extreme: S=-1024, w1=+127 on neg half -> z2 clamped to 256, w2=-4096
            for (int f = 0; f < 32; ++f) {
                ds_ext->stages[5].bias[f] = -1024;
                for (int ft = 0; ft < Eval3::kFmNumTypes; ++ft) {
                    for (int s = 0; s < Eval3::kFmStatesPerType; ++s) ds_ext->v_pat[ft][s][f] = -127;
                }
                for (int et = 0; et < Eval3::kDsExtNumTypes; ++et) {
                    for (int s = 0; s < Eval3::kFmStatesPerType; ++s) pat_ext->v_pat_ext[et][s][f] = -127;
                }
            }
            for (int j = 0; j < 16; ++j) {
                l2_ext->stages[5].w2[j] = -4096;
            }
            const int32_t q3_neg = Eval3::eval_dual_screlu_q3_from_eff(
                *ds_ext, 5, eff_z, 10, 0, 32, 16, 0, 0, pat_ext.get(), l2_ext.get());
            const int32_t exp_skip_neg = Eval3::asr64_8(-32LL * 4096LL * 32767LL + 128LL);
            const int32_t exp_l2_neg   = Eval3::asr64_8(-16LL * 4096LL * 4096LL + 128LL);
            P2C_CHECK(q3_neg == exp_skip_neg + exp_l2_neg);
        }

        // 2. All 3 combos (L2 only, Pat8 only, L2+Pat8) x mob_mode(0, 1)
        uint64_t rng = 0xE420CAFEBABE5678ULL;
        auto nxt = [&]() -> uint64_t {
            rng ^= rng << 13; rng ^= rng >> 7; rng ^= rng << 17;
            return rng;
        };
        for (int combo = 1; combo <= 3; ++combo) {
            const bool want_l2   = (combo & 1) != 0;
            const bool want_pat8 = (combo & 2) != 0;
            for (int mob_mode = 0; mob_mode <= 1; ++mob_mode) {
                auto w = std::make_shared<Eval3::Weights>(22);
                for (int st = 0; st < 22; ++st) {
                    auto& tab = w->stages[static_cast<size_t>(st)];
                    tab.linear_bias = static_cast<int32_t>(static_cast<int>(nxt() % 201u) - 100);
                    for (int i = 0; i < Eval3::kSurplusStates; ++i)
                        tab.surplus[i] = static_cast<int16_t>(static_cast<int>(nxt() % 41u) - 20);
                    for (int k = 0; k < 1024; ++k) {
                        const uint32_t id = static_cast<uint32_t>(nxt() % Eval3::kV3NumI8States);
                        tab.w_i8[id] = static_cast<int8_t>(static_cast<int>(nxt() % 41u) - 20);
                    }
                    for (int k = 0; k < 512; ++k) {
                        const uint32_t id = static_cast<uint32_t>(nxt() % Eval3::kV3NumI16States);
                        tab.w_i16[id] = static_cast<int16_t>(static_cast<int>(nxt() % 61u) - 30);
                    }
                    for (int i = 0; i < Eval3::kParityStates; ++i)
                        tab.parity_lut[i] = static_cast<int16_t>(static_cast<int>(nxt() % 31u) - 15);
                    for (int i = 0; i < Eval3::kPotMobStates; ++i)
                        tab.potmob_diff[i] = static_cast<int16_t>(static_cast<int>(nxt() % 31u) - 15);
                    for (int i = 0; i < Eval3::kEdgeStabStates; ++i)
                        tab.edge_stab_diff[i] = static_cast<int16_t>(static_cast<int>(nxt() % 31u) - 15);
                }
                w->ds_table32.resize(1);
                auto& ds = w->ds_table32[0];
                ds.enabled = 1u;
                ds.use_exact_mob = static_cast<uint8_t>(mob_mode);
                for (int st = 0; st < 22; ++st) {
                    ds.stage_enabled[st] = 1u;
                    for (int f = 0; f < 32; ++f) {
                        ds.stages[st].bias[f]  = static_cast<int16_t>(static_cast<int>(nxt() % 201u) - 100);
                        ds.stages[st].w_pos[f] = static_cast<int16_t>(static_cast<int>(nxt() % 1201u) - 600);
                        ds.stages[st].w_neg[f] = static_cast<int16_t>(static_cast<int>(nxt() % 1201u) - 600);
                    }
                    if (mob_mode) {
                        for (int m = 0; m < Eval3::kMobStates; ++m) {
                            ds.stages[st].lin_mymob[m]  = static_cast<int16_t>(static_cast<int>(nxt() % 101u) - 50);
                            ds.stages[st].lin_oppmob[m] = static_cast<int16_t>(static_cast<int>(nxt() % 101u) - 50);
                        }
                        for (int d = 0; d < Eval3::kMobDiffStates; ++d) {
                            ds.stages[st].lin_mob_diff[d] = static_cast<int16_t>(static_cast<int>(nxt() % 101u) - 50);
                        }
                    }
                }
                for (int ft = 0; ft < Eval3::kFmNumTypes; ++ft) {
                    for (int s = 0; s < Eval3::kFmStatesPerType; ++s) {
                        for (int f = 0; f < 32; ++f)
                            ds.v_pat[ft][s][f] = static_cast<int8_t>(static_cast<int>(nxt() % 65u) - 32);
                    }
                }
                for (int i = 0; i < Eval3::kSurplusStates; ++i)
                    for (int f = 0; f < 32; ++f) ds.v_surplus[i][f] = static_cast<int8_t>(static_cast<int>(nxt() % 33u) - 16);
                for (int i = 0; i < Eval3::kParityStates; ++i)
                    for (int f = 0; f < 32; ++f) ds.v_parity[i][f] = static_cast<int8_t>(static_cast<int>(nxt() % 33u) - 16);
                for (int i = 0; i < Eval3::kPotMobStates; ++i)
                    for (int f = 0; f < 32; ++f) ds.v_potmob[i][f] = static_cast<int8_t>(static_cast<int>(nxt() % 33u) - 16);
                for (int i = 0; i < Eval3::kEdgeStabStates; ++i)
                    for (int f = 0; f < 32; ++f) ds.v_estab[i][f] = static_cast<int8_t>(static_cast<int>(nxt() % 33u) - 16);
                if (mob_mode) {
                    for (int i = 0; i < Eval3::kMobStates; ++i) {
                        for (int f = 0; f < 32; ++f) {
                            ds.v_mymob[i][f]  = static_cast<int8_t>(static_cast<int>(nxt() % 33u) - 16);
                            ds.v_oppmob[i][f] = static_cast<int8_t>(static_cast<int>(nxt() % 33u) - 16);
                        }
                    }
                }

                if (want_pat8) {
                    w->ds_pat_ext32.resize(1);
                    auto& ext = w->ds_pat_ext32[0];
                    ext.enabled = 1u;
                    for (int et = 0; et < Eval3::kDsExtNumTypes; ++et) {
                        for (int s = 0; s < Eval3::kFmStatesPerType; ++s) {
                            for (int f = 0; f < 32; ++f)
                                ext.v_pat_ext[et][s][f] = static_cast<int8_t>(static_cast<int>(nxt() % 65u) - 32);
                        }
                    }
                }
                if (want_l2) {
                    w->ds_l2_head.resize(1);
                    auto& l2 = w->ds_l2_head[0];
                    l2.enabled = 1u;
                    for (int st = 0; st < 22; ++st) {
                        l2.stage_enabled[st] = 1u;
                        for (int j = 0; j < 16; ++j) {
                            for (int i = 0; i < 64; ++i)
                                l2.stages[st].w1[j][i] = static_cast<int8_t>(static_cast<int>(nxt() % 129u) - 64);
                            l2.stages[st].b1[j] = static_cast<int16_t>(static_cast<int>(nxt() % 161u) - 40);
                            l2.stages[st].w2[j] = static_cast<int16_t>(static_cast<int>(nxt() % 1201u) - 600);
                        }
                    }
                }
                w->symmetrize();
                P2C_CHECK(w->has_dual_screlu32());
                P2C_CHECK(w->has_dual_screlu_l2() == want_l2);
                P2C_CHECK(w->has_dual_screlu_pat8() == want_pat8);

                const std::string p_e42 = "/tmp/p2c_test_e42_ds32.p2z";
                std::remove(p_e42.c_str());
                P2C_CHECK(w->save(p_e42));

                auto w_ld = std::make_shared<Eval3::Weights>();
                P2C_CHECK(w_ld->load(p_e42));
                P2C_CHECK(w_ld->has_dual_screlu32());
                P2C_CHECK(w_ld->has_dual_screlu_l2() == want_l2);
                P2C_CHECK(w_ld->has_dual_screlu_pat8() == want_pat8);
                P2C_CHECK(std::memcmp(w->ds_table32.data(), w_ld->ds_table32.data(), sizeof(Eval3::DualScreluTable32)) == 0);
                if (want_pat8) {
                    P2C_CHECK(std::memcmp(w->ds_pat_ext32.data(), w_ld->ds_pat_ext32.data(), sizeof(Eval3::DualScreluPatExt32)) == 0);
                }
                if (want_l2) {
                    P2C_CHECK(std::memcmp(w->ds_l2_head.data(), w_ld->ds_l2_head.data(), sizeof(Eval3::DualScreluL2Head)) == 0);
                }

                // Invalid flag rejection tests (once)
                if (combo == 3 && mob_mode == 0) {
                    std::vector<uint8_t> raw;
                    {
                        std::ifstream ifs(p_e42, std::ios::binary);
                        raw.assign((std::istreambuf_iterator<char>(ifs)), std::istreambuf_iterator<char>());
                    }
                    const std::string p_bad = "/tmp/p2c_test_e42_bad.p2z";
                    for (uint8_t bad_flags : {
                            static_cast<uint8_t>(Eval3::kV3FlagStageShifts | Eval3::kV3FlagDualScreluL2),
                            static_cast<uint8_t>(Eval3::kV3FlagStageShifts | Eval3::kV3FlagDualScreluPat8),
                            static_cast<uint8_t>(Eval3::kV3FlagStageShifts | Eval3::kV3FlagDualScrelu | Eval3::kV3FlagDualScreluL2),
                            static_cast<uint8_t>(Eval3::kV3FlagStageShifts | Eval3::kV3FlagDualScrelu | Eval3::kV3FlagDualScreluPat8)}) {
                        auto mutated = raw;
                        Eval3::P2CoreHeader hdr{};
                        std::memcpy(&hdr, mutated.data(), sizeof(hdr));
                        hdr.reserved[0] = bad_flags;
                        std::memcpy(mutated.data(), &hdr, sizeof(hdr));
                        {
                            std::ofstream ofs(p_bad, std::ios::binary);
                            ofs.write(reinterpret_cast<const char*>(mutated.data()), static_cast<std::streamsize>(mutated.size()));
                        }
                        Eval3::Weights w_bad;
                        P2C_CHECK(!w_bad.load(p_bad));
                    }
                    std::remove(p_bad.c_str());
                }

                P2C_CHECK(w_ld->build_canon_v3());
                Eval3  ev(w_ld, true, false);
                Canon3 ev_can(w_ld, true, false);
                Eval3  ev_lin(w_ld, false, false);

                for (int g = 0; g < 4; ++g) {
                    Board b = Board::initial();
                    ev.reset(b.P, b.O);
                    ev_can.reset(b.P, b.O);
                    ev_lin.reset(b.P, b.O);
                    int ply = 0;
                    for (int step = 0; step < 26; ++step) {
                        const uint64_t mv = bb::get_moves(b.P, b.O);
                        if (!mv) {
                            if (!bb::get_moves(b.O, b.P)) break;
                            b = Board{b.O, b.P};
                            ev.make_pass();
                            ev_can.make_pass();
                            ev_lin.make_pass();
                            continue;
                        }
                        const int16_t sc_inc  = ev.evaluate(b.P, b.O, ply).score;
                        const int16_t sc_stat = ev.evaluate_stateless(b.P, b.O, ply).score;
                        const int16_t sc_ref  = ev.evaluate_scalar_ref(b.P, b.O, ply).score;
                        const int16_t sc_can  = ev_can.evaluate(b.P, b.O, ply).score;
                        const int16_t sc_lin  = ev_lin.evaluate(b.P, b.O, ply).score;
                        P2C_CHECK(sc_inc == sc_stat);
                        P2C_CHECK(sc_inc == sc_ref);
                        P2C_CHECK(sc_can == sc_stat);
                        if (step % 8 == 0) {
                            for (int sym = 1; sym < 8; ++sym) {
                                const int16_t sc_sym = ev.evaluate_stateless(
                                    p2c::eval::transform_bb(b.P, sym),
                                    p2c::eval::transform_bb(b.O, sym), ply).score;
                                P2C_CHECK(sc_sym == sc_stat);
                            }
                        }
                        bool lazy_hit = false;
                        const int16_t sc_full = ev.evaluate_lazy(b.P, b.O, ply, sc_stat - 1, sc_stat + 1, 20000, lazy_hit).score;
                        P2C_CHECK(!lazy_hit && sc_full == sc_stat);
                        bool far_hit = false;
                        const int16_t sc_far = ev.evaluate_lazy(b.P, b.O, ply, sc_lin + 4000, sc_lin + 4001, 200, far_hit).score;
                        P2C_CHECK(far_hit && std::abs(sc_far) <= SCORE_MAX);

                        const int cnt = bb::popcount(mv);
                        int pick = static_cast<int>(nxt() % static_cast<uint64_t>(cnt));
                        uint64_t m2 = mv;
                        int sq = 0;
                        while (m2) {
                            const int s = bb::ctz(m2);
                            m2 &= (m2 - 1ULL);
                            if (pick-- == 0) { sq = s; break; }
                        }
                        const uint64_t fl = bb::calc_flip(b.P, b.O, sq);
                        ev.make_move(b.P, b.O, sq, fl);
                        ev_can.make_move(b.P, b.O, sq, fl);
                        ev_lin.make_move(b.P, b.O, sq, fl);
                        b = apply_move(b, sq, fl);
                        ++ply;
                    }
                }
                std::remove(p_e42.c_str());
            }
        }
        std::printf("[PASS] Phase E42 Dual-SCReLU H=32 L2(65,344 B) + Pat8(629,888 B) (sat, 3 combos x mob=0/1, NEON==Scalar, CanonD4, D4, Lazy-NL, .p2z & flag reject)\n");
    }

    std::printf("All test_eval CI checks PASSED!\n");
    return 0;
}
