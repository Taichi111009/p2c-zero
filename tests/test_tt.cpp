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

    // 8. 15-bit signed boundaries (+/-SCORE_INF, +/-SCORE_MAX, +/-64, +/-1, 0) & cost=0..31 & gen wrap
    {
        TranspositionTable btt = TranspositionTable::with_buckets(64);
        const int16_t vals[] = {
            static_cast<int16_t>(-SCORE_INF),
            static_cast<int16_t>(-SCORE_MAX),
            -64, -1, 0, 1, 64,
            static_cast<int16_t>(SCORE_MAX),
            static_cast<int16_t>(SCORE_INF)
        };
        for (size_t i = 0; i < sizeof(vals) / sizeof(vals[0]); ++i) {
            const uint64_t hk = hash_board(0x100000000ULL + i * 17ULL, 0x200000000ULL + i * 31ULL);
            const uint8_t c = static_cast<uint8_t>(i * 3u);
            const uint8_t g = static_cast<uint8_t>((14u + i) & 0x0Fu);
            btt.store(hk, 20, true, 0, vals[i], vals[i], 19, g, c);
            TTData got{};
            assert(btt.probe(hk, got));
            assert(got.score_lo == vals[i] && got.score_hi == vals[i]);
            assert(got.cost == c && got.gen == g && got.is_exact && got.depth == 20);
        }
        // Exhaustive cost 0..31 & encode_tt_cost check
        for (uint8_t c = 0; c <= 31; ++c) {
            const uint64_t hk = hash_board(0xAA0000ULL + c, 0xBB0000ULL + c);
            btt.store(hk, 15, false, 1, -128, 128, 26, static_cast<uint8_t>(c & 0x0F), c);
            TTData got{};
            assert(btt.probe(hk, got));
            assert(got.cost == c && got.gen == (c & 0x0Fu));
        }
        assert(encode_tt_cost(0) == 0);
        assert(encode_tt_cost(1) == 0);
        assert(encode_tt_cost(2) == 1);
        assert(encode_tt_cost(1ULL << 31) == 31);
        assert(encode_tt_cost(1ULL << 40) == 31);
    }

    // 9. Cross-generation Exact protection (same key + bucket victim selection) + probe_st/store_st equivalence
    {
        TranspositionTable ett = TranspositionTable::with_buckets(16);
        const uint64_t k_ex = hash_board(0x0008100000001000ULL, 0x0010080000002000ULL);

        // Exact depth=20 stored in gen=15 -> gen wraps to 0..2
        ett.store(k_ex, 20, true, 0, -4, 4, 19, 15, 18);
        // Non-exact depth=6 warmup in gen=0 must NOT overwrite Exact!
        ett.store(k_ex, 6, false, 5, -500, 500, 26, 0, 2);
        // Shallower Exact depth=14 in gen=1 must NOT overwrite depth=20 Exact!
        ett.store(k_ex, 14, true, 0, -64, 10, 37, 1, 5);
        TTData got{};
        assert(ett.probe_st(k_ex, got));
        assert(got.is_exact && got.depth == 20 && got.score_lo == -4 && got.score_hi == 4 && got.best_move == 19);

        // Bucket eviction test: fill all 4 ways in same bucket (1 Exact old gen=15, 3 non-exact current gen=1)
        const size_t target_bkt = ett.bucket_index(k_ex);
        std::vector<uint64_t> fillers;
        for (uint64_t x = 1; fillers.size() < 4; ++x) {
            const uint64_t hk = hash_board(x * 0x10001ULL, ~x & 0xFFFF0000ULL);
            if (hk != k_ex && ett.bucket_index(hk) == target_bkt) {
                fillers.push_back(hk);
            }
        }
        ett.store_st(fillers[0], 6, false, 2, -200, 200, 10, 1, 2);
        ett.store_st(fillers[1], 6, false, 2, -200, 200, 11, 1, 3);
        ett.store_st(fillers[2], 6, false, 2, -200, 200, 12, 1, 4);
        // 5th key in same bucket MUST evict a low-priority non-exact entry, NOT k_ex!
        ett.store_st(fillers[3], 8, false, 1, -300, 300, 13, 1, 5);
        assert(ett.probe(k_ex, got));
        assert(got.is_exact && got.depth == 20 && got.score_lo == -4 && got.score_hi == 4);
    }

    // 10. key == 0 edge case: empty bucket must miss (probe & probe_st), stored key=0 must hit
    {
        TranspositionTable ztt = TranspositionTable::with_buckets(16);
        TTData got{};
        assert(!ztt.probe(0ULL, got));
        assert(!ztt.probe_st(0ULL, got));
        ztt.store_st(0ULL, 8, false, 1, -128, 128, 27, 1, 2);
        assert(ztt.probe(0ULL, got));
        assert(got.depth == 8 && got.score_lo == -128 && got.score_hi == 128 && got.best_move == 27);
        assert(ztt.probe_st(0ULL, got));
        assert(got.depth == 8 && got.score_lo == -128 && got.score_hi == 128 && got.best_move == 27);
    }


    // 11. Phase E13-A: Graduated 4-bit age decay + shallow admission gate protects prev-gen deep entry
    {
        TranspositionTable att = TranspositionTable::with_buckets(16);
        const uint64_t k_deep = hash_board(0x0010180000181000ULL, 0x0008040000040800ULL);
        const size_t target_bkt = att.bucket_index(k_deep);
        std::vector<uint64_t> same_bkt;
        for (uint64_t x = 1; same_bkt.size() < 5; ++x) {
            const uint64_t hk = hash_board(x * 0x20003ULL, ~x & 0x0000FFFF0000FFFFULL);
            if (hk != k_deep && att.bucket_index(hk) == target_bkt) {
                same_bkt.push_back(hk);
            }
        }

        // Fill all 4 ways in previous generation (gen=5): 1 deep high-cost (d=14, cost=18) + 3 medium (d=10, cost=10)
        att.store_st(k_deep,      14, false, 1, -300, 300, 19, 5, 18);
        att.store_st(same_bkt[0], 10, false, 1, -200, 200, 20, 5, 10);
        att.store_st(same_bkt[1], 10, false, 1, -200, 200, 21, 5, 10);
        att.store_st(same_bkt[2], 10, false, 1, -200, 200, 22, 5, 10);

        // Current generation (gen=6): shallow low-cost (d=2, cost=0) MUST NOT evict k_deep (and is rejected by admission gate)
        att.store_st(same_bkt[3], 2, false, 0, -50, 50, 23, 6, 0);
        TTData got{};
        assert(att.probe_st(k_deep, got));
        assert(got.depth == 14 && got.best_move == 19);
        assert(!att.probe_st(same_bkt[3], got)); // rejected by shallow admission gate

        // Current generation (gen=6): deep high-cost (d=12, cost=12) enters by evicting a d=10 entry, NOT k_deep
        att.store_st(same_bkt[4], 12, false, 1, -250, 250, 24, 6, 12);
        assert(att.probe_st(same_bkt[4], got));
        assert(got.depth == 12 && got.best_move == 24);
        assert(att.probe_st(k_deep, got));
        assert(got.depth == 14 && got.best_move == 19);
    }

    // 12. Phase E18-A: !overwrite best_move rescue & updated age-decay / victim_age < 2 gate
    {
        TranspositionTable ett = TranspositionTable::with_buckets(16);
        const uint64_t k_fl = hash_board(0x0000182424180000ULL, 0x0018000000001800ULL);
        // Deep fail-low entry with MOVE_NONE
        ett.store_st(k_fl, 12, false, 1, static_cast<int16_t>(-SCORE_INF), -100, MOVE_NONE, 5, 10);
        TTData got{};
        assert(ett.probe_st(k_fl, got));
        assert(got.depth == 12 && got.best_move == MOVE_NONE && got.score_hi == -100);

        // Shallower fail-low (not lower-proved) must NOT rescue best_move
        ett.store_st(k_fl, 8, false, 1, static_cast<int16_t>(-SCORE_INF), -80, 12, 5, 4);
        assert(ett.probe_st(k_fl, got));
        assert(got.depth == 12 && got.best_move == MOVE_NONE && got.score_hi == -100);

        // Shallower lower-bound (is_lower_proved) under !overwrite MUST patch ONLY best_move
        ett.store_st(k_fl, 8, false, 1, -200, static_cast<int16_t>(SCORE_INF), 19, 5, 4);
        assert(ett.probe_st(k_fl, got));
        assert(got.depth == 12 && got.score_lo == -SCORE_INF && got.score_hi == -100 &&
               got.gen == 5 && got.cost == 10 && got.best_move == 19);

        // Once best_move is valid (< 64), another !overwrite lower-bound must NOT clobber it
        ett.store_st(k_fl, 8, false, 1, -150, static_cast<int16_t>(SCORE_INF), 27, 5, 4);
        assert(ett.probe_st(k_fl, got));
        assert(got.depth == 12 && got.best_move == 19);

        // victim_age == 2 is no longer blocked by shallow admission gate (victim_age < 2)
        const size_t tbkt = ett.bucket_index(k_fl);
        std::vector<uint64_t> sb;
        for (uint64_t x = 1; sb.size() < 4; ++x) {
            const uint64_t hk = hash_board(x * 0x30005ULL, ~x & 0x00FF00FF00FF00FFULL);
            if (hk != k_fl && ett.bucket_index(hk) == tbkt) sb.push_back(hk);
        }
        ett.store_st(sb[0], 10, false, 1, -200, 200, 20, 5, 10);
        ett.store_st(sb[1], 10, false, 1, -200, 200, 21, 5, 10);
        ett.store_st(sb[2], 10, false, 1, -200, 200, 22, 5, 10);
        // At gen=7 (v_age == 2), shallow d=2 entry enters by evicting a gen=5 victim
        ett.store_st(sb[3], 2, false, 0, -50, 50, 23, 7, 0);
        assert(ett.probe_st(sb[3], got));
        assert(got.depth == 2 && got.best_move == 23);
    }

    std::printf("[PASS] TranspositionTable lock-free 64B SoA bucket, ST NEON probe, cost5, gen4, Exact protection, E18-A rescue\n");
}

static int gf2_rank_64(const std::vector<uint64_t>& vecs) {
    uint64_t basis[64]{};
    int rank = 0;
    for (uint64_t v : vecs) {
        for (int b = 63; b >= 0 && v != 0ULL; --b) {
            if (((v >> b) & 1ULL) == 0ULL) continue;
            if (basis[b] == 0ULL) {
                basis[b] = v;
                ++rank;
                break;
            }
            v ^= basis[b];
        }
    }
    return rank;
}

static void test_hash_dual_basis_rank() {
    const uint64_t P0 = 0x0000000810000000ULL;
    const uint64_t O0 = 0x0000001008000000ULL;
    const uint64_t h0 = hash_board(P0, O0);
    assert((h0 & 1ULL) == 1ULL);

    auto check_axis = [&](bool vary_p) {
        std::vector<uint64_t> hs, diffs, lo_diffs, hi_diffs;
        hs.reserve(65);
        diffs.reserve(64);
        lo_diffs.reserve(64);
        hi_diffs.reserve(64);
        hs.push_back(h0);
        for (int b = 0; b < 64; ++b) {
            const uint64_t P = vary_p ? (P0 ^ (1ULL << b)) : P0;
            const uint64_t O = vary_p ? O0 : (O0 ^ (1ULL << b));
            const uint64_t h = hash_board(P, O);
            assert((h & 1ULL) == 1ULL);
            hs.push_back(h);
            const uint64_t d = (h ^ h0) >> 1; // bits 1..63 (bit 0 is always 1)
            diffs.push_back(d);
            lo_diffs.push_back(d & 0x7FFFFFFFULL);       // lower 31 non-constant bits
            hi_diffs.push_back((d >> 31) & 0xFFFFFFFFULL); // upper 32 bits
        }
        std::sort(hs.begin(), hs.end());
        for (size_t i = 1; i < hs.size(); ++i) {
            assert(hs[i] != hs[i - 1]);
        }
        const int r_full = gf2_rank_64(diffs);
        const int r_lo   = gf2_rank_64(lo_diffs);
        const int r_hi   = gf2_rank_64(hi_diffs);
#if defined(__aarch64__) && defined(__ARM_FEATURE_CRC32)
        // Dual coprime CRC32C + CRC32 yields exact full rank: 63/63 (bit 0 forced to 1), 31/31 lo, 32/32 hi
        assert(r_full == 63);
        assert(r_lo == 31);
        assert(r_hi == 32);
#else
        assert(r_full >= 58);
        assert(r_lo >= 28);
        assert(r_hi >= 29);
#endif
    };

    check_axis(true);
    check_axis(false);
    std::printf("[PASS] hash_board 64-basis P/O independent rank & odd-bit invariant verified\n");
}

int main() {
    test_hash_1m();
    test_hash_dual_basis_rank();
    test_tt_semantics();
    std::printf("All test_tt checks PASSED!\n");
    return 0;
}
