#pragma once

#include <cstdint>

namespace p2c::eval {

struct EvalOutput {
    int16_t  score; // [-8192, +8192] (1 disc = 128)
    uint16_t sigma; // Predicted leaf uncertainty (0 = unused -> CSV MPC fallback)
};

// Zero-cost compile-time policy concept for evaluators used by SearchEngine<Eval>.
// Concrete evaluators (NullEval, MobilityEval, FusedNTupleEval, L2HybridEval)
// implement this interface without virtual dispatch on the hot path.
struct EvaluatorConcept {
    static constexpr bool kIncremental = false;
    static constexpr bool kHasSigma    = false;
    static constexpr bool kHasFastGate = false;

    void reset(uint64_t P, uint64_t O) noexcept {
        (void)P;
        (void)O;
    }

    void make_move(uint64_t P, uint64_t O, int sq, uint64_t flipped) noexcept {
        (void)P;
        (void)O;
        (void)sq;
        (void)flipped;
    }

    void unmake_move(uint64_t P, uint64_t O, int sq, uint64_t flipped) noexcept {
        (void)P;
        (void)O;
        (void)sq;
        (void)flipped;
    }

    void make_pass() noexcept {}
    void unmake_pass() noexcept {}

    EvalOutput evaluate(uint64_t P, uint64_t O, int ply) const noexcept {
        (void)P;
        (void)O;
        (void)ply;
        return EvalOutput{0, 0};
    }

    EvalOutput evaluate_with_moves(uint64_t P, uint64_t O, int ply, uint64_t mP_known) const noexcept {
        (void)mP_known;
        return evaluate(P, O, ply);
    }

    // Stateless single-shot evaluation for move ordering (e.g. B4_HYBRID) without
    // mutating incremental accumulator state.
    EvalOutput evaluate_stateless(uint64_t P, uint64_t O, int ply) const noexcept {
        return evaluate(P, O, ply);
    }

    EvalOutput evaluate_lazy(uint64_t P, uint64_t O, int ply,
                             int alpha, int beta, int margin,
                             bool& out_lazy_hit) const noexcept {
        (void)alpha; (void)beta; (void)margin;
        out_lazy_hit = false;
        return evaluate(P, O, ply);
    }

    EvalOutput evaluate_stateless_fast(uint64_t P, uint64_t O, int ply) const noexcept {
        return evaluate_stateless(P, O, ply);
    }
};

} // namespace p2c::eval
