#include <chrono>
#include <cstdint>
#include <cstdio>
#include <vector>

#include "core/bitboard_simd.hpp"
#include "core/board.hpp"
#include "search/endgame.hpp"

using namespace p2c;

struct MoveSample {
    uint64_t P;
    uint64_t O;
    int sq;
};

struct SplitMix64 {
    uint64_t state;
    explicit SplitMix64(uint64_t seed) : state(seed) {}
    uint64_t next() noexcept {
        uint64_t z = (state += 0x9E3779B97F4A7C15ULL);
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
        return z ^ (z >> 31);
    }
};

template <typename Fn>
static double run_bench_ns(const char* name, int rounds, size_t n, Fn&& fn) {
    volatile uint64_t sink = 0;
    // Warmup
    sink ^= fn(0);

    auto t0 = std::chrono::steady_clock::now();
    uint64_t acc = 0;
    for (int r = 0; r < rounds; ++r) {
        acc ^= fn(r);
    }
    auto t1 = std::chrono::steady_clock::now();
    sink = acc;
    (void)sink;

    double total_ns = std::chrono::duration<double, std::nano>(t1 - t0).count();
    double calls = static_cast<double>(rounds) * static_cast<double>(n);
    double ns_per_call = total_ns / calls;
    double mops = 1000.0 / ns_per_call;
    std::printf("  %-26s : %6.3f ns/call  (%7.1f Mops/s)\n", name, ns_per_call, mops);
    return ns_per_call;
}

int main() {
    constexpr size_t kSamples = 100000;
    constexpr int kRounds = 100;
    std::vector<MoveSample> samples;
    samples.reserve(kSamples);

    SplitMix64 rng(0xDEADBEEF00C0FFEEULL);
    Board b = Board::initial();
    while (samples.size() < kSamples) {
        uint64_t m = bb::get_moves(b.P, b.O);
        if (m == 0ULL) {
            if (bb::get_moves(b.O, b.P) == 0ULL) {
                b = Board::initial();
            } else {
                b = apply_pass(b);
            }
            continue;
        }
        int cnt = bb::popcount(m);
        int pick = static_cast<int>(rng.next() % static_cast<uint64_t>(cnt));
        uint64_t tmp = m;
        for (int k = 0; k < pick; ++k) tmp &= (tmp - 1);
        int sq = bb::ctz(tmp);
        samples.push_back(MoveSample{b.P, b.O, sq});
        b = apply_move(b, sq, bb::calc_flip(b.P, b.O, sq));
    }

    std::printf("=== Bitboard Microbenchmark (%zu samples x %d rounds) ===\n", kSamples, kRounds);

    run_bench_ns("scalar::get_moves", kRounds / 10, kSamples, [&](int) {
        uint64_t acc = 0;
        for (const auto& s : samples) acc += bb::scalar::get_moves(s.P, s.O);
        return acc;
    });
#if defined(__ARM_NEON) || defined(__aarch64__)
    run_bench_ns("neon::get_moves_neon_ks", kRounds, kSamples, [&](int) {
        uint64_t acc = 0;
        for (const auto& s : samples) acc += bb::neon::get_moves_neon_ks(s.P, s.O);
        return acc;
    });
    run_bench_ns("neon::get_moves_okuhara", kRounds, kSamples, [&](int) {
        uint64_t acc = 0;
        for (const auto& s : samples) acc += bb::neon::get_moves_okuhara(s.P, s.O);
        return acc;
    });
    run_bench_ns("neon::get_moves_neon_rbit", kRounds, kSamples, [&](int) {
        uint64_t acc = 0;
        for (const auto& s : samples) acc += bb::neon::get_moves_neon_rbit(s.P, s.O);
        return acc;
    });
    for (const auto& s : samples) {
        const uint64_t ref = bb::neon::get_moves_okuhara(s.P, s.O);
        if (bb::neon::get_moves_neon_ks(s.P, s.O) != ref ||
            bb::neon::get_moves_neon_rbit(s.P, s.O) != ref) {
            std::fprintf(stderr, "MISMATCH get_moves_neon_rbit!\n");
            return 1;
        }
    }
#elif defined(__AVX2__)
    run_bench_ns("avx2::get_moves", kRounds, kSamples, [&](int) {
        uint64_t acc = 0;
        for (const auto& s : samples) acc += bb::avx2::get_moves(s.P, s.O);
        return acc;
    });
#endif

    run_bench_ns("scalar::calc_flip", kRounds / 5, kSamples, [&](int) {
        uint64_t acc = 0;
        for (const auto& s : samples) acc += bb::scalar::calc_flip(s.P, s.O, s.sq);
        return acc;
    });
#if defined(__ARM_NEON) || defined(__aarch64__)
    double ns_ks = run_bench_ns("neon::calc_flip_neon_ks", kRounds, kSamples, [&](int) {
        uint64_t acc = 0;
        for (const auto& s : samples) acc += bb::neon::calc_flip_neon_ks(s.P, s.O, s.sq);
        return acc;
    });
    double ns_hq = run_bench_ns("neon::calc_flip_rbit_hq", kRounds, kSamples, [&](int) {
        uint64_t acc = 0;
        for (const auto& s : samples) acc += bb::neon::calc_flip_rbit_hq(s.P, s.O, s.sq);
        return acc;
    });
    double ns_sq = run_bench_ns("neon::calc_flip_unchecked", kRounds, kSamples, [&](int) {
        uint64_t acc = 0;
        for (const auto& s : samples) acc += bb::neon::calc_flip_unchecked(s.P, s.O, s.sq);
        return acc;
    });
    double ns_rbit = run_bench_ns("neon::calc_flip_neon_rbit", kRounds, kSamples, [&](int) {
        uint64_t acc = 0;
        for (const auto& s : samples) acc += bb::neon::calc_flip_neon_rbit(s.P, s.O, s.sq);
        return acc;
    });
    run_bench_ns("FlipContextHybrid", kRounds, kSamples, [&](int) {
        uint64_t acc = 0;
        for (const auto& s : samples) {
            bb::FlipContextHybrid fctx(s.P, s.O);
            acc += fctx.calc_flip_unchecked(s.sq);
        }
        return acc;
    });
    run_bench_ns("FlipContextNeonRbit", kRounds, kSamples, [&](int) {
        uint64_t acc = 0;
        for (const auto& s : samples) {
            bb::FlipContextNeonRbit fctx(s.P, s.O);
            acc += fctx.calc_flip_unchecked(s.sq);
        }
        return acc;
    });
    run_bench_ns("neon::calc_flip", kRounds, kSamples, [&](int) {
        uint64_t acc = 0;
        for (const auto& s : samples) acc += bb::neon::calc_flip(s.P, s.O, s.sq);
        return acc;
    });
    std::printf("  -> ARM64 calc_flip: ks=%.3f hq=%.3f unchk=%.3f rbit=%.3f\n",
                ns_ks, ns_hq, ns_sq, ns_rbit);
    // 1-empty leaf benchmark: COUNT_FLIP LUT vs eval_last1_rbit_pair
    std::vector<std::pair<uint64_t, int>> last1_samples;
    last1_samples.reserve(kSamples);
    for (const auto& s : samples) {
        const uint64_t p1 = s.P & ~(1ULL << s.sq);
        last1_samples.push_back({p1, s.sq});
    }
    run_bench_ns("last1 COUNT_FLIP LUT", kRounds, kSamples, [&](int) {
        uint64_t acc = 0;
        for (const auto& ls : last1_samples) {
            const int sc = 2 * bb::popcount(ls.first) - 62;
            const int ps = sc - ((sc <= 0) ? 2 : 0);
            const auto& m = search::detail::LAST_FLIP_MASK[ls.second];
            const uint8_t pr = static_cast<uint8_t>(ls.first >> m.row_shift);
            const int hf = static_cast<int>(search::detail::COUNT_FLIP[m.col][pr]);
            acc += static_cast<uint64_t>(search::detail::count_last_flip_lut_pair<false>(ls.first, m, pr, hf, sc, ps, -65));
        }
        return acc;
    });
    run_bench_ns("last1 eval_last1_rbit_pair", kRounds, kSamples, [&](int) {
        uint64_t acc = 0;
        for (const auto& ls : last1_samples) {
            const int sc = 2 * bb::popcount(ls.first) - 62;
            const int ps = sc - ((sc <= 0) ? 2 : 0);
            acc += static_cast<uint64_t>(bb::eval_last1_rbit_pair<false>(ls.first, ls.second, sc, ps, -65));
        }
        return acc;
    });
#elif defined(__AVX2__)
    run_bench_ns("avx2::calc_flip", kRounds, kSamples, [&](int) {
        uint64_t acc = 0;
        for (const auto& s : samples) acc += bb::avx2::calc_flip(s.P, s.O, s.sq);
        return acc;
    });
#endif

    // Cross-platform (x86 + ARM64) FlipContextHybrid vs calc_flip_sq_table / FlipContextSqTable
    // (all-square average + endgame corner/edge/X subset)
    constexpr uint64_t kEndgameSqMask = 0xFF818181818181FFULL | 0x0042000000004200ULL;
    std::vector<MoveSample> eg_samples;
    eg_samples.reserve(kSamples);
    for (const auto& s : samples) {
        if ((kEndgameSqMask >> s.sq) & 1ULL) eg_samples.push_back(s);
    }
    if (eg_samples.empty()) eg_samples = samples;
    const size_t n_eg = eg_samples.size();
    const int kEgRounds = std::max(1, static_cast<int>((static_cast<uint64_t>(kRounds) * kSamples) / n_eg));

    run_bench_ns("FlipContextHybrid (all-64)", kRounds, kSamples, [&](int) {
        uint64_t acc = 0;
        for (const auto& s : samples) {
            bb::FlipContextHybrid fctx(s.P, s.O);
            acc += fctx.calc_flip_unchecked(s.sq);
        }
        return acc;
    });
    run_bench_ns("calc_flip_sq_table (all-64)", kRounds, kSamples, [&](int) {
        uint64_t acc = 0;
        for (const auto& s : samples) acc += bb::calc_flip_sq_table(s.P, s.O, s.sq);
        return acc;
    });
    run_bench_ns("FlipContextSqTable (all-64)", kRounds, kSamples, [&](int) {
        uint64_t acc = 0;
        for (const auto& s : samples) {
            bb::FlipContextSqTable fctx(s.P, s.O);
            acc += fctx.calc_flip_unchecked(s.sq);
        }
        return acc;
    });
    run_bench_ns("FlipContextHybrid (corner/edge/X)", kEgRounds, static_cast<int>(n_eg), [&](int) {
        uint64_t acc = 0;
        for (const auto& s : eg_samples) {
            bb::FlipContextHybrid fctx(s.P, s.O);
            acc += fctx.calc_flip_unchecked(s.sq);
        }
        return acc;
    });
    run_bench_ns("calc_flip_sq_table (corner/edge/X)", kEgRounds, static_cast<int>(n_eg), [&](int) {
        uint64_t acc = 0;
        for (const auto& s : eg_samples) acc += bb::calc_flip_sq_table(s.P, s.O, s.sq);
        return acc;
    });

    return 0;
}
