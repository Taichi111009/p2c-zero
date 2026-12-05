#pragma once

#include <algorithm>
#include <cstdint>

#include "core/bitboard_simd.hpp"
#include "core/board.hpp"
#include "core/types.hpp"
#include "eval/eval_interface.hpp"

namespace p2c::eval {

// Zero-bias baseline evaluator (for testing / Phase 0 sanity checks).
struct NullEval {
    static constexpr bool kIncremental = false;
    static constexpr bool kHasSigma    = false;
    static constexpr bool kHasFastGate = false;

    void reset(uint64_t, uint64_t) noexcept {}
    void make_move(uint64_t, uint64_t, int, uint64_t) noexcept {}
    void unmake_move(uint64_t, uint64_t, int, uint64_t) noexcept {}
    void make_pass() noexcept {}
    void unmake_pass() noexcept {}

    EvalOutput evaluate(uint64_t, uint64_t, int) const noexcept {
        return EvalOutput{0, 0};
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
        return evaluate_stateless(P, O, ply);
    }
};

// Lightweight rules-based evaluator for Milestone 1 midgame search & fuzz verification.
// Outputs in unified score space [-8192, +8192] (1 disc = 128).
struct MobilityEval {
    static constexpr bool kIncremental = false;
    static constexpr bool kHasSigma    = false;
    static constexpr bool kHasFastGate = false;

    void reset(uint64_t, uint64_t) noexcept {}
    void make_move(uint64_t, uint64_t, int, uint64_t) noexcept {}
    void unmake_move(uint64_t, uint64_t, int, uint64_t) noexcept {}
    void make_pass() noexcept {}
    void unmake_pass() noexcept {}

    EvalOutput evaluate(uint64_t P, uint64_t O, int ply) const noexcept {
        const uint64_t occ = P | O;
        if (occ == ~0ULL) {
            int sc = final_disc_diff(P, O) * SCORE_UNIT;
            return EvalOutput{static_cast<int16_t>(sc), 0};
        }

        const uint64_t mP = bb::get_moves(P, O);
        const uint64_t mO = bb::get_moves(O, P);
        if (mP == 0ULL && mO == 0ULL) {
            int sc = final_disc_diff(P, O) * SCORE_UNIT;
            return EvalOutput{static_cast<int16_t>(sc), 0};
        }

        constexpr uint64_t kCornerMask = 0x8100000000000081ULL;
        constexpr uint64_t kEdgeMask   = 0x7E8181818181817EULL;

        int score = (bb::popcount(mP) - bb::popcount(mO)) * 128;
        score += (bb::popcount(P & kCornerMask) - bb::popcount(O & kCornerMask)) * 512;
        score += (bb::popcount(P & kEdgeMask) - bb::popcount(O & kEdgeMask)) * 24;

        const int disc_w = (ply >= 40) ? 48 : 8;
        score += (bb::popcount(P) - bb::popcount(O)) * disc_w;

        // Empty-corner X-square (-320) and C-square (-128) penalties
        if (((occ >> 0) & 1ULL) == 0ULL) {
            if ((P >> 9) & 1ULL) score -= 320;
            else if ((O >> 9) & 1ULL) score += 320;
            if ((P >> 1) & 1ULL) score -= 128;
            else if ((O >> 1) & 1ULL) score += 128;
            if ((P >> 8) & 1ULL) score -= 128;
            else if ((O >> 8) & 1ULL) score += 128;
        }
        if (((occ >> 7) & 1ULL) == 0ULL) {
            if ((P >> 14) & 1ULL) score -= 320;
            else if ((O >> 14) & 1ULL) score += 320;
            if ((P >> 6) & 1ULL) score -= 128;
            else if ((O >> 6) & 1ULL) score += 128;
            if ((P >> 15) & 1ULL) score -= 128;
            else if ((O >> 15) & 1ULL) score += 128;
        }
        if (((occ >> 56) & 1ULL) == 0ULL) {
            if ((P >> 49) & 1ULL) score -= 320;
            else if ((O >> 49) & 1ULL) score += 320;
            if ((P >> 48) & 1ULL) score -= 128;
            else if ((O >> 48) & 1ULL) score += 128;
            if ((P >> 57) & 1ULL) score -= 128;
            else if ((O >> 57) & 1ULL) score += 128;
        }
        if (((occ >> 63) & 1ULL) == 0ULL) {
            if ((P >> 54) & 1ULL) score -= 320;
            else if ((O >> 54) & 1ULL) score += 320;
            if ((P >> 55) & 1ULL) score -= 128;
            else if ((O >> 55) & 1ULL) score += 128;
            if ((P >> 62) & 1ULL) score -= 128;
            else if ((O >> 62) & 1ULL) score += 128;
        }

        score = std::clamp(score, -SCORE_MAX, SCORE_MAX);
        return EvalOutput{static_cast<int16_t>(score), 0};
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
        return evaluate_stateless(P, O, ply);
    }
};

} // namespace p2c::eval
