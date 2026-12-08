#include <chrono>
#include <cstdint>
#include <cstdio>
#include <vector>

#include "core/bitboard_simd.hpp"
#include "core/board.hpp"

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
    for (const auto& s : samples) {
        if (bb::neon::get_moves_neon_ks(s.P, s.O) != bb::neon::get_moves_okuhara(s.P, s.O)) {
            std::fprintf(stderr, "MISMATCH get_moves_okuhara!\n");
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
    run_bench_ns("neon::calc_flip", kRounds, kSamples, [&](int) {
        uint64_t acc = 0;
        for (const auto& s : samples) acc += bb::neon::calc_flip(s.P, s.O, s.sq);
        return acc;
    });
    std::printf("  -> Faster ARM64 calc_flip: %s (ks=%.3f hq=%.3f unchk=%.3f)\n",
                (ns_sq <= ns_hq && ns_sq <= ns_ks) ? "neon::calc_flip_unchecked" :
                ((ns_hq <= ns_ks) ? "neon::calc_flip_rbit_hq" : "neon::calc_flip_neon_ks"),
                ns_ks, ns_hq, ns_sq);
#elif defined(__AVX2__)
    run_bench_ns("avx2::calc_flip", kRounds, kSamples, [&](int) {
        uint64_t acc = 0;
        for (const auto& s : samples) acc += bb::avx2::calc_flip(s.P, s.O, s.sq);
        return acc;
    });
#endif

    return 0;
}
