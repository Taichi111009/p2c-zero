#include <algorithm>
#include <array>
#include <cassert>
#include <cstdint>
#include <cstdio>
#include <vector>

#include "core/bitboard_simd.hpp"
#include "core/hash.hpp"
#include "core/types.hpp"
#include "search/tt.hpp"

using namespace p2c;
using namespace p2c::search;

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

static void test_hash_1m() {
    constexpr size_t kN = 1000000;
    SplitMix64 rng(0x20261201ABCDEF01ULL);

    std::vector<uint64_t> hashes;
    hashes.reserve(kN);
    std::array<uint64_t, 64> bit_ones{};

    for (size_t i = 0; i < kN; ++i) {
        uint64_t a = rng.next();
        uint64_t b = rng.next();
        uint64_t P = a & ~b;
        uint64_t O = b;
        uint64_t h = hash_board(P, O);

        // Bit 0 must always be 1 (empty TT slot collision guard)
        assert((h & 1ULL) == 1ULL);

        // Asymmetry check when P != O
        if (P != O) {
            assert(h != hash_board(O, P));
        }

        hashes.push_back(h);
        for (int bit = 1; bit < 64; ++bit) {
            bit_ones[bit] += (h >> bit) & 1ULL;
        }
    }

    std::sort(hashes.begin(), hashes.end());
    size_t collisions = 0;
    for (size_t i = 1; i < kN; ++i) {
        if (hashes[i] == hashes[i - 1]) ++collisions;
    }
    assert(collisions == 0);

    // Check balanced bit distribution across bits 1..63 (expect ~50% within [48%, 52%])
    for (int bit = 1; bit < 64; ++bit) {
        double ratio = static_cast<double>(bit_ones[bit]) / static_cast<double>(kN);
        assert(ratio > 0.48 && ratio < 0.52);
    }

    std::printf("[PASS] hash_board 1,000,000 random positions: 0 collisions, bit distribution balanced\n");
}

static void test_tt_semantics() {
    // 1. Alignment check
    TranspositionTable tt = TranspositionTable::with_buckets(1024);
    assert((reinterpret_cast<uintptr_t>(tt.data_ptr()) % 64ULL) == 0ULL);

    // 2. Empty slot non-hit (including key=1 and arbitrary keys)
    TTData out{};
    assert(!tt.probe(1ULL, out));
    assert(!tt.probe(0x123456789ABCDEF1ULL, out));

    // 3. Same-condition [score_lo, score_hi] narrowing
    const uint64_t k1 = hash_board(0x0000000810000000ULL, 0x0000001008000000ULL);
    tt.store(k1, 12, false, 0, 100, SCORE_INF, 19, 1);
    assert(tt.probe(k1, out));
    assert(out.score_lo == 100 && out.score_hi == SCORE_INF);
    assert(out.depth == 12 && !out.is_exact && out.mpc_level == 0);
    assert(out.best_move == 19 && out.second_move == MOVE_NONE);

    tt.store(k1, 12, false, 0, -SCORE_INF, 200, 19, 1);
    assert(tt.probe(k1, out));
    assert(out.score_lo == 100 && out.score_hi == 200);
    assert(out.best_move == 19 && out.second_move == MOVE_NONE);

    // 4. fail-low best_move protection & second_move retention
    // A fail-low (lo == -SCORE_INF) must NOT demote/overwrite existing valid best_move=19
    tt.store(k1, 12, false, 0, -SCORE_INF, 180, 26, 1);
    assert(tt.probe(k1, out));
    assert(out.score_lo == 100 && out.score_hi == 180);
    assert(out.best_move == 19 && out.second_move == MOVE_NONE);

    // A fail-high / exact (lo > -SCORE_INF) promotes 26 to best_move and 19 to second_move
    tt.store(k1, 12, false, 0, 120, 180, 26, 1);
    assert(tt.probe(k1, out));
    assert(out.score_lo == 120 && out.score_hi == 180);
    assert(out.best_move == 26 && out.second_move == 19);

    // Storing same best_move again preserves second_move
    tt.store(k1, 12, false, 0, 150, 150, 26, 1);
    assert(tt.probe(k1, out));
    assert(out.best_move == 26 && out.second_move == 19);

    // 5. Different-condition overwrite MUST reset opposite stale bound
    const uint64_t k2 = hash_board(0x0000001008000000ULL, 0x0000000810000000ULL);
    tt.store(k2, 12, false, 2, 100, 200, 37, 1); // mpc_level = 2, [100, 200]
    assert(tt.probe(k2, out));
    assert(out.mpc_level == 2 && out.score_lo == 100 && out.score_hi == 200);

    // Overwrite with mpc_level = 0 (lower bound only): old hi=200 MUST NOT survive!
    tt.store(k2, 12, false, 0, 150, SCORE_INF, 44, 1);
    assert(tt.probe(k2, out));
    assert(out.mpc_level == 0);
    assert(out.score_lo == 150 && out.score_hi == SCORE_INF);
    assert(out.best_move == 44 && out.second_move == 37);

    // Different-condition fail-low overwrite MUST still protect existing best_move=44!
    tt.store(k2, 14, false, 0, -SCORE_INF, 180, 19, 1);
    assert(tt.probe(k2, out));
    assert(out.depth == 14 && out.score_lo == -SCORE_INF && out.score_hi == 180);
    assert(out.best_move == 44 && out.second_move == 37);

    // Overwrite midgame (is_exact=false) with exact endgame (is_exact=true, raw [-64, +64])
    tt.store(k2, 14, true, 0, -SCORE_INF, 12, 44, 1);
    assert(tt.probe(k2, out));
    assert(out.is_exact && out.depth == 14);
    assert(out.score_lo == -SCORE_INF && out.score_hi == 12);

    // 6. Verify both even and odd bucket indices are populated (no bit-0 dead buckets)
    {
        TranspositionTable btt = TranspositionTable::with_buckets(16);
        SplitMix64 brng(0x77123456ULL);
        bool saw_even = false, saw_odd = false;
        for (int i = 0; i < 64; ++i) {
            uint64_t P = brng.next();
            uint64_t O = brng.next() & ~P;
            uint64_t hk = hash_board(P, O);
            size_t idx = btt.bucket_index(hk);
            if ((idx & 1ULL) == 0ULL) saw_even = true;
            else saw_odd = true;
            btt.store(hk, 10, true, 0, 2, 2, 19, 1);
        }
        assert(saw_even && saw_odd);
    }

    // 7. Prefetch smoke test & clear()
    tt.prefetch(k1);
    tt.clear();
    assert(!tt.probe(k1, out));
    assert(!tt.probe(k2, out));

    std::printf("[PASS] TranspositionTable lock-free 64B bucket, narrowing, reset & second_move tests\n");
}

int main() {
    test_hash_1m();
    test_tt_semantics();
    std::printf("All test_tt checks PASSED!\n");
    return 0;
}
