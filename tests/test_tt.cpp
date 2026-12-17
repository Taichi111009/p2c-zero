#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <thread>
#include <vector>

#include "test_common.hpp"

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
        P2C_CHECK((h & 1ULL) == 1ULL);

        // Asymmetry check when P != O
        if (P != O) {
            P2C_CHECK(h != hash_board(O, P));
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
    P2C_CHECK(collisions == 0);

    // Check balanced bit distribution across bits 1..63 (expect ~50% within [48%, 52%])
    for (int bit = 1; bit < 64; ++bit) {
        double ratio = static_cast<double>(bit_ones[bit]) / static_cast<double>(kN);
        P2C_CHECK(ratio > 0.48 && ratio < 0.52);
    }

    std::printf("[PASS] hash_board 1,000,000 random positions: 0 collisions, bit distribution balanced\n");
}

static void test_tt_semantics() {
    // 1. Alignment check
    TranspositionTable tt = TranspositionTable::with_buckets(1024);
    P2C_CHECK((reinterpret_cast<uintptr_t>(tt.data_ptr()) % 64ULL) == 0ULL);

    // 2. Empty slot non-hit (including key=1 and arbitrary keys)
    TTData out{};
    P2C_CHECK(!tt.probe(1ULL, out));
    P2C_CHECK(!tt.probe(0x123456789ABCDEF1ULL, out));

    // 3. Same-condition [score_lo, score_hi] narrowing
    const uint64_t k1 = hash_board(0x0000000810000000ULL, 0x0000001008000000ULL);
    tt.store(k1, 12, false, 0, 100, SCORE_INF, 19, 1);
    P2C_CHECK(tt.probe(k1, out));
    P2C_CHECK(out.score_lo == 100 && out.score_hi == SCORE_INF);
    P2C_CHECK(out.depth == 12 && !out.is_exact && out.mpc_level == 0);
    P2C_CHECK(out.best_move == 19 && out.second_move == MOVE_NONE);

    tt.store(k1, 12, false, 0, -SCORE_INF, 200, 19, 1);
    P2C_CHECK(tt.probe(k1, out));
    P2C_CHECK(out.score_lo == 100 && out.score_hi == 200);
    P2C_CHECK(out.best_move == 19 && out.second_move == MOVE_NONE);

    // 4. fail-low best_move protection & second_move retention
    // A fail-low (lo == -SCORE_INF) must NOT demote/overwrite existing valid best_move=19
    tt.store(k1, 12, false, 0, -SCORE_INF, 180, 26, 1);
    P2C_CHECK(tt.probe(k1, out));
    P2C_CHECK(out.score_lo == 100 && out.score_hi == 180);
    P2C_CHECK(out.best_move == 19 && out.second_move == MOVE_NONE);

    // A fail-high / exact (lo > -SCORE_INF) promotes 26 to best_move and 19 to second_move
    tt.store(k1, 12, false, 0, 120, 180, 26, 1);
    P2C_CHECK(tt.probe(k1, out));
    P2C_CHECK(out.score_lo == 120 && out.score_hi == 180);
    P2C_CHECK(out.best_move == 26 && out.second_move == 19);

    // Storing same best_move again preserves second_move
    tt.store(k1, 12, false, 0, 150, 150, 26, 1);
    P2C_CHECK(tt.probe(k1, out));
    P2C_CHECK(out.best_move == 26 && out.second_move == 19);

    // 5. Different-condition overwrite MUST reset opposite stale bound
    const uint64_t k2 = hash_board(0x0000001008000000ULL, 0x0000000810000000ULL);
    tt.store(k2, 12, false, 2, 100, 200, 37, 1); // mpc_level = 2, [100, 200]
    P2C_CHECK(tt.probe(k2, out));
    P2C_CHECK(out.mpc_level == 2 && out.score_lo == 100 && out.score_hi == 200);

    // Overwrite with mpc_level = 0 (lower bound only): old hi=200 MUST NOT survive!
    tt.store(k2, 12, false, 0, 150, SCORE_INF, 44, 1);
    P2C_CHECK(tt.probe(k2, out));
    P2C_CHECK(out.mpc_level == 0);
    P2C_CHECK(out.score_lo == 150 && out.score_hi == SCORE_INF);
    P2C_CHECK(out.best_move == 44 && out.second_move == 37);

    // Different-condition fail-low overwrite MUST still protect existing best_move=44!
    tt.store(k2, 14, false, 0, -SCORE_INF, 180, 19, 1);
    P2C_CHECK(tt.probe(k2, out));
    P2C_CHECK(out.depth == 14 && out.score_lo == -SCORE_INF && out.score_hi == 180);
    P2C_CHECK(out.best_move == 44 && out.second_move == 37);

    // Overwrite midgame (is_exact=false) with exact endgame (is_exact=true, raw [-64, +64])
    tt.store(k2, 14, true, 0, -SCORE_INF, 12, 44, 1);
    P2C_CHECK(tt.probe(k2, out));
    P2C_CHECK(out.is_exact && out.depth == 14);
    P2C_CHECK(out.score_lo == -SCORE_INF && out.score_hi == 12);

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
        P2C_CHECK(saw_even && saw_odd);
    }

    // 7. Prefetch smoke test & clear()
    tt.prefetch(k1);
    tt.clear();
    P2C_CHECK(!tt.probe(k1, out));
    P2C_CHECK(!tt.probe(k2, out));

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
            P2C_CHECK(btt.probe(hk, got));
            P2C_CHECK(got.score_lo == vals[i] && got.score_hi == vals[i]);
            P2C_CHECK(got.cost == c && got.gen == g && got.is_exact && got.depth == 20);
        }
        // Out-of-range depth (>63) and mpc_level (>7) must clamp, NOT wrap around to 0!
        {
            const uint64_t hk_clamp = hash_board(0x300000003ULL, 0x400000003ULL);
            btt.store_st(hk_clamp, 64, false, 8, -100, 100, 19, 1, 1);
            TTData got{};
            P2C_CHECK(btt.probe_st(hk_clamp, got));
            P2C_CHECK(got.depth == 63u);
            P2C_CHECK(got.mpc_level == 7u);

            const uint64_t hk_clamp2 = hash_board(0x300000004ULL, 0x400000004ULL);
            btt.store(hk_clamp2, 128, true, 15, -64, 64, 26, 2, 3);
            P2C_CHECK(btt.probe(hk_clamp2, got));
            P2C_CHECK(got.depth == 63u);
            P2C_CHECK(got.mpc_level == 7u);
        }

        // Out-of-range clamp check: +/- (SCORE_INF + 100) must clamp to +/- SCORE_INF
        {
            const uint64_t hk_lo = hash_board(0x300000001ULL, 0x400000001ULL);
            const uint64_t hk_hi = hash_board(0x300000002ULL, 0x400000002ULL);
            btt.store_st(hk_lo, 10, false, 1, static_cast<int16_t>(-SCORE_INF - 100), -100, 19, 1, 1);
            btt.store_st(hk_hi, 10, false, 1, 100, static_cast<int16_t>(SCORE_INF + 100), 19, 1, 1);
            TTData got{};
            P2C_CHECK(btt.probe_st(hk_lo, got) && got.score_lo == -SCORE_INF && got.score_hi == -100);
            P2C_CHECK(btt.probe_st(hk_hi, got) && got.score_lo == 100 && got.score_hi == SCORE_INF);
        }
        // Exhaustive cost 0..31 & encode_tt_cost check
        for (uint8_t c = 0; c <= 31; ++c) {
            const uint64_t hk = hash_board(0xAA0000ULL + c, 0xBB0000ULL + c);
            btt.store(hk, 15, false, 1, -128, 128, 26, static_cast<uint8_t>(c & 0x0F), c);
            TTData got{};
            P2C_CHECK(btt.probe(hk, got));
            P2C_CHECK(got.cost == c && got.gen == (c & 0x0Fu));
        }
        P2C_CHECK(encode_tt_cost(0) == 0);
        P2C_CHECK(encode_tt_cost(1) == 0);
        P2C_CHECK(encode_tt_cost(2) == 1);
        P2C_CHECK(encode_tt_cost(1ULL << 31) == 31);
        P2C_CHECK(encode_tt_cost(1ULL << 40) == 31);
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
        P2C_CHECK(ett.probe_st(k_ex, got));
        P2C_CHECK(got.is_exact && got.depth == 20 && got.score_lo == -4 && got.score_hi == 4 && got.best_move == 19);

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
        P2C_CHECK(ett.probe(k_ex, got));
        P2C_CHECK(got.is_exact && got.depth == 20 && got.score_lo == -4 && got.score_hi == 4);
    }

    // 10. key == 0 edge case: empty bucket must miss (probe & probe_st), stored key=0 must hit
    {
        TranspositionTable ztt = TranspositionTable::with_buckets(16);
        TTData got{};
        P2C_CHECK(!ztt.probe(0ULL, got));
        P2C_CHECK(!ztt.probe_st(0ULL, got));
        ztt.store_st(0ULL, 8, false, 1, -128, 128, 27, 1, 2);
        P2C_CHECK(ztt.probe(0ULL, got));
        P2C_CHECK(got.depth == 8 && got.score_lo == -128 && got.score_hi == 128 && got.best_move == 27);
        P2C_CHECK(ztt.probe_st(0ULL, got));
        P2C_CHECK(got.depth == 8 && got.score_lo == -128 && got.score_hi == 128 && got.best_move == 27);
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
        P2C_CHECK(att.probe_st(k_deep, got));
        P2C_CHECK(got.depth == 14 && got.best_move == 19);
        P2C_CHECK(!att.probe_st(same_bkt[3], got)); // rejected by shallow admission gate

        // Current generation (gen=6): deep high-cost (d=12, cost=12) enters by evicting a d=10 entry, NOT k_deep
        att.store_st(same_bkt[4], 12, false, 1, -250, 250, 24, 6, 12);
        P2C_CHECK(att.probe_st(same_bkt[4], got));
        P2C_CHECK(got.depth == 12 && got.best_move == 24);
        P2C_CHECK(att.probe_st(k_deep, got));
        P2C_CHECK(got.depth == 14 && got.best_move == 19);
    }

    // 12. Phase E18-A: !overwrite best_move rescue & updated age-decay / victim_age < 2 gate
    {
        TranspositionTable ett = TranspositionTable::with_buckets(16);
        const uint64_t k_fl = hash_board(0x0000182424180000ULL, 0x0018000000001800ULL);
        // Deep fail-low entry with MOVE_NONE
        ett.store_st(k_fl, 12, false, 1, static_cast<int16_t>(-SCORE_INF), -100, MOVE_NONE, 5, 10);
        TTData got{};
        P2C_CHECK(ett.probe_st(k_fl, got));
        P2C_CHECK(got.depth == 12 && got.best_move == MOVE_NONE && got.score_hi == -100);

        // Shallower fail-low (not lower-proved) must NOT rescue best_move
        ett.store_st(k_fl, 8, false, 1, static_cast<int16_t>(-SCORE_INF), -80, 12, 5, 4);
        P2C_CHECK(ett.probe_st(k_fl, got));
        P2C_CHECK(got.depth == 12 && got.best_move == MOVE_NONE && got.score_hi == -100);

        // Shallower lower-bound (is_lower_proved) under !overwrite MUST patch ONLY best_move
        ett.store_st(k_fl, 8, false, 1, -200, static_cast<int16_t>(SCORE_INF), 19, 5, 4);
        P2C_CHECK(ett.probe_st(k_fl, got));
        P2C_CHECK(got.depth == 12 && got.score_lo == -SCORE_INF && got.score_hi == -100 &&
               got.gen == 5 && got.cost == 10 && got.best_move == 19);

        // Once best_move is valid (< 64), another !overwrite lower-bound must NOT clobber it
        ett.store_st(k_fl, 8, false, 1, -150, static_cast<int16_t>(SCORE_INF), 27, 5, 4);
        P2C_CHECK(ett.probe_st(k_fl, got));
        P2C_CHECK(got.depth == 12 && got.best_move == 19);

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
        P2C_CHECK(ett.probe_st(sb[3], got));
        P2C_CHECK(got.depth == 2 && got.best_move == 23);
    }

    // 13. Parallel clear(num_threads) on large (>=65536 buckets) and small tables
    {
        TranspositionTable ptt = TranspositionTable::with_buckets(65536);
        std::vector<uint64_t> pkeys;
        pkeys.reserve(256);
        for (int i = 0; i < 256; ++i) {
            const uint64_t hk = hash_board(0x400000000ULL + static_cast<uint64_t>(i) * 19ULL,
                                           0x800000000ULL + static_cast<uint64_t>(i) * 37ULL);
            pkeys.push_back(hk);
            ptt.store_st(hk, 10, false, 1, static_cast<int16_t>(-100 + i), static_cast<int16_t>(100 + i),
                         static_cast<uint8_t>(i & 63), static_cast<uint8_t>(i & 15), static_cast<uint8_t>(i & 31));
            TTData got{};
            P2C_CHECK(ptt.probe(hk, got));
        }
        ptt.clear(4);
        TTData got{};
        for (uint64_t hk : pkeys) {
            P2C_CHECK(!ptt.probe(hk, got));
            P2C_CHECK(!ptt.probe_st(hk, got));
        }
        for (int i = 0; i < 256; ++i) {
            const uint64_t hk = pkeys[static_cast<size_t>(i)];
            ptt.store(hk, 12, true, 0, static_cast<int16_t>(-50 + i), static_cast<int16_t>(50 + i),
                      static_cast<uint8_t>((i + 5) & 63), static_cast<uint8_t>(i & 15), static_cast<uint8_t>(i & 31));
            P2C_CHECK(ptt.probe_st(hk, got));
            P2C_CHECK(got.depth == 12 && got.is_exact &&
                   got.score_lo == static_cast<int16_t>(-50 + i) &&
                   got.score_hi == static_cast<int16_t>(50 + i) &&
                   got.best_move == static_cast<uint8_t>((i + 5) & 63));
        }

        TranspositionTable stt = TranspositionTable::with_buckets(16);
        stt.store_st(pkeys[0], 8, false, 0, -10, 10, 19, 1, 1);
        P2C_CHECK(stt.probe(pkeys[0], got));
        stt.clear(4);
        P2C_CHECK(!stt.probe(pkeys[0], got));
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
    P2C_CHECK((h0 & 1ULL) == 1ULL);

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
            P2C_CHECK((h & 1ULL) == 1ULL);
            hs.push_back(h);
            const uint64_t d = (h ^ h0) >> 1; // bits 1..63 (bit 0 is always 1)
            diffs.push_back(d);
            lo_diffs.push_back(d & 0x7FFFFFFFULL);       // lower 31 non-constant bits
            hi_diffs.push_back((d >> 31) & 0xFFFFFFFFULL); // upper 32 bits
        }
        std::sort(hs.begin(), hs.end());
        for (size_t i = 1; i < hs.size(); ++i) {
            P2C_CHECK(hs[i] != hs[i - 1]);
        }
        const int r_full = gf2_rank_64(diffs);
        const int r_lo   = gf2_rank_64(lo_diffs);
        const int r_hi   = gf2_rank_64(hi_diffs);
#if defined(__aarch64__) && defined(__ARM_FEATURE_CRC32)
        // Dual coprime CRC32C + CRC32 yields exact full rank: 63/63 (bit 0 forced to 1), 31/31 lo, 32/32 hi
        P2C_CHECK(r_full == 63);
        P2C_CHECK(r_lo == 31);
        P2C_CHECK(r_hi == 32);
#else
        P2C_CHECK(r_full >= 58);
        P2C_CHECK(r_lo >= 28);
        P2C_CHECK(r_hi >= 29);
#endif
    };

    check_axis(true);
    check_axis(false);
    std::printf("[PASS] hash_board 64-basis P/O independent rank & odd-bit invariant verified\n");
}

static void test_tt_phase_e21b_3plus1_and_depth_weight() {
    // 1. 3+1 bucket protection & 16/4 depth-dominant weight:
    //    ways 0..2 hold 18..20e Exact (cost=0), way 3 holds 14e Exact (cost=4).
    //    Storing 11e Exact (cost=10) must NOT evict any 18..20e entry; it routes to way 3.
    {
        TranspositionTable tt = TranspositionTable::with_buckets(16);
        const uint64_t k_base = hash_board(0x0018244242241800ULL, 0x0000181818180000ULL);
        const size_t tbkt = tt.bucket_index(k_base);
        std::vector<uint64_t> ks;
        ks.push_back(k_base);
        for (uint64_t x = 1; ks.size() < 6; ++x) {
            const uint64_t hk = hash_board(x * 0x40007ULL, ~x & 0x0F0F0F0F0F0F0F0FULL);
            if (tt.bucket_index(hk) == tbkt && std::find(ks.begin(), ks.end(), hk) == ks.end()) {
                ks.push_back(hk);
            }
        }

        // Populate ways 0..2 with 18..20e Exact (cost=0), way 3 with 14e Exact (cost=4) in gen=5
        tt.store_st(ks[0], 20, true, 0, -2, -2, 10, 5, 0);
        tt.store_st(ks[1], 19, true, 0,  0,  0, 11, 5, 0);
        tt.store_st(ks[2], 18, true, 0,  2,  2, 12, 5, 0);
        tt.store_st(ks[3], 14, true, 0,  4,  4, 13, 5, 4);

        // 11e Exact (cost=10): prio(11,10)=2048+128+176+40=2392 < prio(18,0)=2048+128+288=2464
        // Must route to way 3 (d3=14 < 15), preserving all three 18..20e entries in ways 0..2!
        tt.store_st(ks[4], 11, true, 0,  6,  6, 14, 5, 10);

        TTData got{};
        P2C_CHECK(tt.probe_st(ks[0], got) && got.depth == 20 && got.score_lo == -2);
        P2C_CHECK(tt.probe_st(ks[1], got) && got.depth == 19 && got.score_lo ==  0);
        P2C_CHECK(tt.probe_st(ks[2], got) && got.depth == 18 && got.score_lo ==  2);
        P2C_CHECK(tt.probe_st(ks[4], got) && got.depth == 11 && got.score_lo ==  6);
        P2C_CHECK(!tt.probe_st(ks[3], got)); // way 3 (14e) was replaced

        // If way 3 holds a current-gen d3 >= 15 Exact with higher prio, weaker entry is rejected
        tt.store_st(ks[5], 16, true, 0,  8,  8, 15, 5, 4); // replaces way 3 (ks[4], 11e)
        P2C_CHECK(tt.probe_st(ks[5], got) && got.depth == 16);
        tt.store_st(ks[3], 11, true, 0,  4,  4, 13, 5, 10); // rejected: e3 && d3>=15 && a3==0 && new_prio < p3
        P2C_CHECK(tt.probe_st(ks[5], got) && got.depth == 16);
        P2C_CHECK(!tt.probe_st(ks[3], got));
    }

    // 2. age >= 3 Exact decay (ex_p: 2048 -> 512): old gen=5 deep Exact entries are replaced
    //    by a current gen=8 (age=3) Exact entry even at shallower depth.
    {
        TranspositionTable tt = TranspositionTable::with_buckets(16);
        const uint64_t k_base = hash_board(0x00003C42423C0000ULL, 0x0018000000001800ULL);
        const size_t tbkt = tt.bucket_index(k_base);
        std::vector<uint64_t> ks;
        ks.push_back(k_base);
        for (uint64_t x = 1; ks.size() < 5; ++x) {
            const uint64_t hk = hash_board(x * 0x50009ULL, ~x & 0xF0F0F0F0F0F0F0F0ULL);
            if (tt.bucket_index(hk) == tbkt && std::find(ks.begin(), ks.end(), hk) == ks.end()) {
                ks.push_back(hk);
            }
        }

        // Fill all 4 ways with gen=5 deep Exact entries (depth=20..23, cost=10)
        tt.store_st(ks[0], 23, true, 0, -4, -4, 10, 5, 10);
        tt.store_st(ks[1], 22, true, 0, -2, -2, 11, 5, 10);
        tt.store_st(ks[2], 21, true, 0,  0,  0, 12, 5, 10);
        tt.store_st(ks[3], 20, true, 0,  2,  2, 13, 5, 10);

        // At gen=8 (age == 3), old Exact prio decays (ex_p=512, age_p=-96):
        // old prio(21,10) = 512 - 96 + 336 + 40 = 792 << new prio(12,0) = 2048 + 128 + 192 = 2368
        tt.store_st(ks[4], 12, true, 0,  6,  6, 14, 8, 0);

        TTData got{};
        P2C_CHECK(tt.probe_st(ks[4], got) && got.depth == 12 && got.gen == 8 && got.score_lo == 6);
        // ks[2] (lowest depth among ways 0..2) was evicted; ks[0], ks[1], ks[3] remain
        P2C_CHECK(!tt.probe_st(ks[2], got));
        P2C_CHECK(tt.probe_st(ks[0], got) && got.depth == 23);
        P2C_CHECK(tt.probe_st(ks[1], got) && got.depth == 22);
        P2C_CHECK(tt.probe_st(ks[3], got) && got.depth == 20);
    }

    std::printf("[PASS] Phase E21-B TT 3+1 Exact protection, 16/4 depth weight & age>=3 Exact decay\n");
}

static void test_tt_concurrent_same_key_consistency() {
    TranspositionTable tt = TranspositionTable::with_buckets(16);
    constexpr int kNumKeys = 8;
    std::array<uint64_t, kNumKeys> keys{};
    for (int i = 0; i < kNumKeys; ++i) {
        keys[static_cast<size_t>(i)] = hash_board(0x11110000ULL + static_cast<uint64_t>(i) * 13ULL,
                                                  0x22220000ULL + static_cast<uint64_t>(i) * 29ULL);
    }

    constexpr int kThreads = 4;
    constexpr int kIters   = 40000;
    std::vector<std::thread> ths;
    ths.reserve(kThreads);
    for (int tid = 0; tid < kThreads; ++tid) {
        ths.emplace_back([&, tid]() {
            SplitMix64 rng(0x77C011C000ULL + static_cast<uint64_t>(tid) * 997ULL);
            for (int it = 0; it < kIters; ++it) {
                const uint64_t key = keys[static_cast<size_t>(rng.next() % kNumKeys)];
                if ((it & 1) == 0) {
                    // Store consistent bounds encoding (lo <= hi), depth in [8..20], valid move
                    const int16_t base = static_cast<int16_t>(static_cast<int>(rng.next() % 1001ULL) - 500);
                    const bool is_ex = (it & 4) != 0;
                    const int16_t lo = is_ex ? base : static_cast<int16_t>(base - 32);
                    const int16_t hi = is_ex ? base : static_cast<int16_t>(base + 32);
                    const uint8_t d  = static_cast<uint8_t>(8u + (rng.next() % 13ULL));
                    const uint8_t mv = static_cast<uint8_t>((rng.next() % 64ULL));
                    const uint8_t gen = static_cast<uint8_t>((it >> 8) & 0x0Fu);
                    tt.store(key, d, is_ex, 0u, lo, hi, mv, gen, 2u);
                } else {
                    TTData got{};
                    if (tt.probe(key, got)) {
                        P2C_CHECK(got.depth >= 8u && got.depth <= 20u);
                        P2C_CHECK(got.mpc_level == 0u);
                        P2C_CHECK(got.score_lo <= got.score_hi);
                        P2C_CHECK(got.best_move < 64u);
                        if (got.is_exact) {
                            P2C_CHECK(got.score_lo == got.score_hi);
                        }
                    }
                }
            }
        });
    }
    for (auto& th : ths) th.join();
    std::printf("[PASS] 4T concurrent TT same-key store/probe memory-order consistency (%d ops)\n",
                kThreads * kIters);
}

int main() {
    test_hash_1m();
    test_hash_dual_basis_rank();
    test_tt_semantics();
    test_tt_phase_e21b_3plus1_and_depth_weight();
    test_tt_concurrent_same_key_consistency();
    std::printf("All test_tt checks PASSED!\n");
    return 0;
}
