#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <string>

namespace p2c::arena {

enum class SprtState {
    RUNNING = 0,
    ACCEPT  = 1,
    REJECT  = 2,
    INCONCLUSIVE = 3
};

struct SprtConfig {
    double elo0      = 0.0;
    double elo1      = 15.0;
    double alpha     = 0.05;
    double beta      = 0.05;
    int    max_games = 600; // Phase 0-2: 600 (300 pairs); Phase 3: 1000 (500 pairs)
};

// Fishtest / Fastchess standard logistic Pentanomial SPRT over paired games (LL, LD, WL/DD, WD, WW).
class PentanomialSprt {
public:
    explicit PentanomialSprt(SprtConfig cfg = SprtConfig{}) noexcept : cfg_(cfg) {}

    static double elo_to_score(double elo) noexcept {
        return 1.0 / (1.0 + std::pow(10.0, -elo / 400.0));
    }

    static double score_to_elo(double score) noexcept {
        const double s = std::clamp(score, 1e-4, 1.0 - 1e-4);
        return -400.0 * std::log10((1.0 / s) - 1.0);
    }

    double upper_bound() const noexcept {
        return std::log((1.0 - cfg_.beta) / cfg_.alpha);
    }

    double lower_bound() const noexcept {
        return std::log(cfg_.beta / (1.0 - cfg_.alpha));
    }

    // Record one opening pair from Candidate's perspective:
    //   diff_as_black = Candidate disc diff when playing Black (P at opening or after)
    //   diff_as_white = Candidate disc diff when playing White
    void record_pair(int diff_as_black, int diff_as_white) noexcept {
        auto sign_pts = [](int d) -> int {
            if (d > 0) return 2;
            if (d == 0) return 1;
            return 0;
        };
        const int p1 = sign_pts(diff_as_black);
        const int p2 = sign_pts(diff_as_white);
        auto tally = [&](int p) {
            if (p == 2) ++wins_;
            else if (p == 1) ++draws_;
            else ++losses_;
        };
        tally(p1);
        tally(p2);
        disc_diff_sum_ += static_cast<double>(diff_as_black + diff_as_white);
        // Sum of pair points p1 + p2 in {0, 1, 2, 3, 4} maps exact to {LL, LD, WL/DD, WD, WW}!
        ++penta_[static_cast<size_t>(p1 + p2)];
    }

    int total_pairs() const noexcept {
        return penta_[0] + penta_[1] + penta_[2] + penta_[3] + penta_[4];
    }
    int total_games() const noexcept { return total_pairs() * 2; }
    int wins() const noexcept { return wins_; }
    int draws() const noexcept { return draws_; }
    int losses() const noexcept { return losses_; }
    const std::array<int, 5>& pentanomial() const noexcept { return penta_; }

    double mean_score() const noexcept {
        const int n = total_pairs();
        if (n == 0) return 0.5;
        double sum = 0.0;
        for (int k = 0; k < 5; ++k) {
            sum += static_cast<double>(penta_[k]) * (0.25 * static_cast<double>(k));
        }
        return sum / static_cast<double>(n);
    }

    double avg_disc_diff() const noexcept {
        const int g = total_games();
        return (g > 0) ? (disc_diff_sum_ / static_cast<double>(g)) : 0.0;
    }

    double pair_variance() const noexcept {
        const int n = total_pairs();
        if (n <= 1) return 0.0;
        const double mu = mean_score();
        double ss = 0.0;
        for (int k = 0; k < 5; ++k) {
            const double x = 0.25 * static_cast<double>(k) - mu;
            ss += static_cast<double>(penta_[k]) * x * x;
        }
        return ss / static_cast<double>(n - 1);
    }

    static std::array<double, 5> solve_mle_probs(const std::array<double, 5>& p, double mu) noexcept {
        constexpr std::array<double, 5> a{0.0, 0.25, 0.5, 0.75, 1.0};
        const double m = std::clamp(mu, 1e-4, 1.0 - 1e-4);
        double lo = -1.0 / (1.0 - m) + 1e-12;
        double hi =  1.0 / m - 1e-12;
        auto eval_f = [&](double x) noexcept {
            double s = 0.0;
            for (int k = 0; k < 5; ++k) {
                const double d = a[k] - m;
                s += p[k] * d / (1.0 + x * d);
            }
            return s;
        };
        double mid = 0.0;
        for (int it = 0; it < 64; ++it) {
            mid = 0.5 * (lo + hi);
            if (eval_f(mid) > 0.0) lo = mid;
            else hi = mid;
        }
        std::array<double, 5> q{};
        double sum_q = 0.0;
        for (int k = 0; k < 5; ++k) {
            q[k] = std::max(1e-15, p[k] / (1.0 + mid * (a[k] - m)));
            sum_q += q[k];
        }
        for (int k = 0; k < 5; ++k) q[k] /= sum_q;
        return q;
    }

    double llr() const noexcept {
        const int n = total_pairs();
        if (n < 5) return 0.0;
        std::array<double, 5> p{};
        double sum_r = 0.0;
        for (int k = 0; k < 5; ++k) {
            p[k] = (penta_[k] > 0) ? static_cast<double>(penta_[k]) : 0.5;
            sum_r += p[k];
        }
        for (int k = 0; k < 5; ++k) p[k] /= sum_r;

        const auto q0 = solve_mle_probs(p, elo_to_score(cfg_.elo0));
        const auto q1 = solve_mle_probs(p, elo_to_score(cfg_.elo1));
        double sum_llr = 0.0;
        for (int k = 0; k < 5; ++k) {
            sum_llr += p[k] * (std::log(q1[k]) - std::log(q0[k]));
        }
        return static_cast<double>(n) * sum_llr;
    }

    double elo() const noexcept {
        return score_to_elo(mean_score());
    }

    double elo_ci95() const noexcept {
        const int n = total_pairs();
        if (n < 2) return 0.0;
        std::array<double, 5> p{};
        double sum_r = 0.0;
        for (int k = 0; k < 5; ++k) {
            p[k] = (penta_[k] > 0) ? static_cast<double>(penta_[k]) : 0.5;
            sum_r += p[k];
        }
        double mu_reg = 0.0;
        for (int k = 0; k < 5; ++k) {
            p[k] /= sum_r;
            mu_reg += p[k] * (0.25 * static_cast<double>(k));
        }
        double reg_var = 0.0;
        for (int k = 0; k < 5; ++k) {
            const double x = 0.25 * static_cast<double>(k) - mu_reg;
            reg_var += p[k] * x * x;
        }
        const double mu  = std::clamp(mean_score(), 0.01, 0.99);
        const double var = std::max({pair_variance(), reg_var, 1e-6});
        const double se  = std::sqrt(var / static_cast<double>(n));
        constexpr double kEloSlope = 400.0 / 2.302585092994046; // 400 / ln(10)
        return (1.95996 * se / (mu * (1.0 - mu))) * kEloSlope;
    }

    SprtState state() const noexcept {
        const int n = total_pairs();
        if (n >= 5) {
            const double l = llr();
            if (l >= upper_bound()) return SprtState::ACCEPT;
            if (l <= lower_bound()) return SprtState::REJECT;
        }
        if (total_games() >= cfg_.max_games) {
            return SprtState::INCONCLUSIVE;
        }
        return SprtState::RUNNING;
    }

    static const char* state_str(SprtState st) noexcept {
        switch (st) {
            case SprtState::RUNNING:      return "RUNNING";
            case SprtState::ACCEPT:       return "ACCEPT (H1)";
            case SprtState::REJECT:       return "REJECT (H0)";
            case SprtState::INCONCLUSIVE: return "INCONCLUSIVE";
        }
        return "UNKNOWN";
    }

    std::string format_summary() const {
        char buf[256];
        std::snprintf(
            buf, sizeof(buf),
            "SPRT [%s] Games=%d/%d W=%d D=%d L=%d | Penta(LL/LD/DD/WD/WW)=%d/%d/%d/%d/%d | "
            "Elo=%.1f +/-%.1f | AvgDiff=%+.2f | LLR=%.3f [%.2f, %.2f]",
            state_str(state()), total_games(), cfg_.max_games,
            wins_, draws_, losses_,
            penta_[0], penta_[1], penta_[2], penta_[3], penta_[4],
            elo(), elo_ci95(), avg_disc_diff(), llr(), lower_bound(), upper_bound()
        );
        return std::string(buf);
    }

private:
    SprtConfig cfg_{};
    std::array<int, 5> penta_{};
    int wins_ = 0;
    int draws_ = 0;
    int losses_ = 0;
    double disc_diff_sum_ = 0.0;
};

enum class GateMode {
    Strict     = 0,
    NonReg     = 1,
    Continuous = 2
};

inline bool parse_gate_mode(const std::string& s, GateMode& out) noexcept {
    if (s == "strict")     { out = GateMode::Strict; return true; }
    if (s == "nonreg")     { out = GateMode::NonReg; return true; }
    if (s == "continuous") { out = GateMode::Continuous; return true; }
    return false;
}

inline const char* gate_mode_name(GateMode m) noexcept {
    switch (m) {
        case GateMode::Strict:     return "strict";
        case GateMode::NonReg:     return "nonreg";
        case GateMode::Continuous: return "continuous";
    }
    return "unknown";
}

inline SprtConfig sprt_config_for_evolve(GateMode mode, int phase, int base_max_games) noexcept {
    SprtConfig sc{};
    sc.alpha = 0.05;
    sc.beta  = 0.05;
    if (mode == GateMode::NonReg && phase >= 2) {
        sc.elo0      = -10.0;
        sc.elo1      = 5.0;
        sc.max_games = std::min(base_max_games, 400);
    } else {
        sc.elo0      = 0.0;
        sc.elo1      = 15.0;
        sc.max_games = (phase >= 3) ? std::max(base_max_games, 1000) : base_max_games;
    }
    return sc;
}

inline bool should_promote(GateMode mode, int phase, SprtState state, double sprt_elo,
                           double nonreg_min_elo = 5.0) noexcept {
    (void)phase;
    if (mode == GateMode::Continuous) {
        return true;
    }
    if (mode == GateMode::Strict) {
        return state == SprtState::ACCEPT;
    }
    if (state == SprtState::ACCEPT) return true;
    if (state == SprtState::INCONCLUSIVE) return sprt_elo >= nonreg_min_elo;
    return false;
}

} // namespace p2c::arena
