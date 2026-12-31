#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <memory>
#include <thread>
#include <type_traits>
#include <vector>

#if defined(__ARM_NEON) || defined(__aarch64__)
#include <arm_neon.h>
#endif

#include "core/types.hpp"

namespace p2c::search {

// 64B SoA 4-way TT bucket: separates 4x keys from 4x data within a single cache line.
// Enables branchless 4-way NEON key comparison in 1T mode while preserving lock-free
// atomic XOR integrity in 4T SMP mode.
struct alignas(64) TTBucket {
    uint64_t key_xor_data[4];
    uint64_t data[4];
};
static_assert(sizeof(TTBucket) == 64, "TTBucket must be 64 bytes");
static_assert(std::is_trivially_copyable_v<TTBucket>, "TTBucket must be trivially copyable");

struct TTData {
    int16_t score_lo;
    int16_t score_hi;
    uint8_t depth;
    bool    is_exact;
    uint8_t mpc_level;
    uint8_t best_move;
    uint8_t second_move;
    uint8_t gen;
    uint8_t cost;
};

// Encode subtree node cost into 5 bits [0..31] as floor(log2(delta_nodes | 1)).
inline uint8_t encode_tt_cost(uint64_t delta_nodes) noexcept {
    return static_cast<uint8_t>(std::min<int>(31, 63 - __builtin_clzll(delta_nodes | 1ULL)));
}

class TranspositionTable {
public:
    explicit TranspositionTable(size_t size_mb = 64) {
        size_t bytes = size_mb * 1024ULL * 1024ULL;
        size_t max_buckets = bytes / sizeof(TTBucket);
        size_t pow2 = 1;
        while ((pow2 << 1) <= max_buckets) {
            pow2 <<= 1;
        }
        init_buckets(pow2);
    }

    static TranspositionTable with_buckets(size_t pow2_buckets) {
        TranspositionTable tt(0);
        size_t pow2 = 1;
        while ((pow2 << 1) <= pow2_buckets) {
            pow2 <<= 1;
        }
        tt.init_buckets(pow2);
        return tt;
    }

    void clear() noexcept {
        if (num_buckets_ > 0u) {
            std::memset(buckets_.data(), 0, num_buckets_ * sizeof(TTBucket));
        }
    }

    void clear(int num_threads) noexcept {
        if (num_buckets_ == 0u) return;
        if (num_threads <= 1 || num_buckets_ < 65536u) {
            std::memset(buckets_.data(), 0, num_buckets_ * sizeof(TTBucket));
            return;
        }
        const size_t nth = static_cast<size_t>(std::min<size_t>(static_cast<size_t>(num_threads), num_buckets_));
        std::vector<std::thread> ths;
        try {
            ths.reserve(nth - 1u);
            auto worker = [&](size_t tid) noexcept {
                const size_t b0 = (num_buckets_ * tid) / nth;
                const size_t b1 = (num_buckets_ * (tid + 1u)) / nth;
                if (b1 > b0) {
                    std::memset(buckets_.data() + b0, 0, (b1 - b0) * sizeof(TTBucket));
                }
            };
            for (size_t t = 1u; t < nth; ++t) ths.emplace_back(worker, t);
            worker(0u);
            for (auto& th : ths) th.join();
        } catch (...) {
            for (auto& th : ths) {
                if (th.joinable()) th.join();
            }
            std::memset(buckets_.data(), 0, num_buckets_ * sizeof(TTBucket));
        }
    }

    __attribute__((always_inline))
    inline size_t bucket_index(uint64_t key) const noexcept {
        return static_cast<size_t>((key >> 1) & mask_);
    }

    __attribute__((always_inline))
    inline void prefetch(uint64_t key) const noexcept {
        __builtin_prefetch(&buckets_[bucket_index(key)], 0, 3);
    }

    // Lock-free 4T SMP probe
    inline bool probe(uint64_t key, TTData& out) const noexcept {
        const TTBucket& b = buckets_[bucket_index(key)];
        for (int w = 0; w < 4; ++w) {
            const uint64_t d = __atomic_load_n(&b.data[w], __ATOMIC_RELAXED);
            const uint64_t k = __atomic_load_n(&b.key_xor_data[w], __ATOMIC_RELAXED);
            if (((k ^ d) == key) && ((d >> 63) != 0ULL)) {
                out = unpack(d);
                return true;
            }
        }
        return false;
    }

    // Single-thread fast path probe (non-atomic, NEON 4-way key compare)
    __attribute__((always_inline))
    inline bool probe_st(uint64_t key, TTData& out) const noexcept {
        const TTBucket& b = buckets_[bucket_index(key)];
#if defined(__ARM_NEON) || defined(__aarch64__)
        const uint64x2_t d01  = vld1q_u64(&b.data[0]);
        const uint64x2_t k01  = vld1q_u64(&b.key_xor_data[0]);
        const uint64x2_t d23  = vld1q_u64(&b.data[2]);
        const uint64x2_t k23  = vld1q_u64(&b.key_xor_data[2]);
        const uint64x2_t vkey = vdupq_n_u64(key);
        const uint64x2_t valid01 = vcltzq_s64(vreinterpretq_s64_u64(d01));
        const uint64x2_t valid23 = vcltzq_s64(vreinterpretq_s64_u64(d23));
        const uint64x2_t eq01 = vandq_u64(vceqq_u64(veorq_u64(k01, d01), vkey), valid01);
        const uint64x2_t eq23 = vandq_u64(vceqq_u64(veorq_u64(k23, d23), vkey), valid23);
        const uint16x4_t eq16 = vmovn_u32(vuzp1q_u32(vreinterpretq_u32_u64(eq01), vreinterpretq_u32_u64(eq23)));
        const uint64_t hit64  = vget_lane_u64(vreinterpret_u64_u16(eq16), 0);
        if (hit64 == 0ULL) {
            return false;
        }
        const int w = __builtin_ctzll(hit64) >> 4;
        const uint64_t raw_d = (w < 2)
            ? ((w == 0) ? vgetq_lane_u64(d01, 0) : vgetq_lane_u64(d01, 1))
            : ((w == 2) ? vgetq_lane_u64(d23, 0) : vgetq_lane_u64(d23, 1));
        out = unpack(raw_d);
        return true;
#else
        for (int w = 0; w < 4; ++w) {
            const uint64_t d = b.data[w];
            const uint64_t k = b.key_xor_data[w];
            if (((k ^ d) == key) && ((d >> 63) != 0ULL)) {
                out = unpack(d);
                return true;
            }
        }
        return false;
#endif
    }

    __attribute__((always_inline))
    inline void store(uint64_t key, uint8_t depth, bool is_exact, uint8_t mpc_level,
                      int16_t lo, int16_t hi, uint8_t move, uint8_t gen,
                      uint8_t cost = 0) noexcept {
        store_impl<true>(key, lo, hi, move, pack_meta(depth, is_exact, mpc_level, gen, cost));
    }

    __attribute__((always_inline))
    inline void store_st(uint64_t key, uint8_t depth, bool is_exact, uint8_t mpc_level,
                         int16_t lo, int16_t hi, uint8_t move, uint8_t gen,
                         uint8_t cost = 0) noexcept {
        store_impl<false>(key, lo, hi, move, pack_meta(depth, is_exact, mpc_level, gen, cost));
    }

    size_t num_buckets() const noexcept { return num_buckets_; }
    const TTBucket* data_ptr() const noexcept { return buckets_.data(); }
    static TTData unpack_raw(uint64_t d) noexcept { return unpack(d); }

private:
    void init_buckets(size_t pow2_buckets) {
        num_buckets_ = (pow2_buckets == 0) ? 1 : pow2_buckets;
        mask_ = num_buckets_ - 1;
        buckets_.clear();
        buckets_.resize(num_buckets_);
        clear();
    }

    template <bool Atomic, int MemOrder = __ATOMIC_RELAXED>
    static uint64_t load_u64(const uint64_t* ptr) noexcept {
        if constexpr (Atomic) {
            return __atomic_load_n(ptr, MemOrder);
        } else {
            return *ptr;
        }
    }

    template <bool Atomic, int MemOrder = __ATOMIC_RELAXED>
    static void store_u64(uint64_t* ptr, uint64_t val) noexcept {
        if constexpr (Atomic) {
            __atomic_store_n(ptr, val, MemOrder);
        } else {
            *ptr = val;
        }
    }

    static constexpr uint64_t pack_meta(uint8_t depth, bool is_exact, uint8_t mpc_level,
                                      uint8_t gen, uint8_t cost) noexcept {
        const uint8_t d_clamped    = (depth > 63u) ? 63u : depth;
        const uint8_t mpc_clamped  = (mpc_level > 7u) ? 7u : mpc_level;
        const uint8_t cost_clamped = (cost > 31u) ? 31u : cost;
        return (static_cast<uint64_t>(d_clamped) << 30) |
               (static_cast<uint64_t>(is_exact ? 1ULL : 0ULL) << 36) |
               (static_cast<uint64_t>(mpc_clamped) << 37) |
               (static_cast<uint64_t>(gen & 0x0FU) << 54) |
               (static_cast<uint64_t>(cost_clamped) << 58) |
               (1ULL << 63);
    }

    template <bool Atomic>
    void store_impl(uint64_t key, int16_t lo, int16_t hi, uint8_t move, uint64_t meta) noexcept {
        TTBucket& b = buckets_[bucket_index(key)];
#if !defined(__ARM_NEON) && !defined(__aarch64__)
        // fallback uses same unpacked fields
#endif
        const uint8_t g            = static_cast<uint8_t>((meta >> 54) & 0x0FULL);
        const uint8_t d_clamped    = static_cast<uint8_t>((meta >> 30) & 0x3FULL);
        const bool    is_exact     = ((meta >> 36) & 1ULL) != 0ULL;
        const uint8_t mpc_clamped  = static_cast<uint8_t>((meta >> 37) & 0x07ULL);
        const uint8_t cost_clamped = static_cast<uint8_t>((meta >> 58) & 0x1FULL);
        const bool is_lower_proved = (lo > -SCORE_INF);

        // Helper for matching-slot update (scalarized to eliminate TTData stack spills & duplicate exact check)
        auto handle_match = [&](int w, uint64_t raw_d) noexcept {
            constexpr uint64_t kCondMask = (0x3FULL << 30) | (1ULL << 36) | (0x7ULL << 37);
            const uint64_t want_cond = meta & kCondMask;
            const uint8_t old_gen   = static_cast<uint8_t>((raw_d >> 54) & 0x0FULL);
            const bool    same_cond = ((raw_d & kCondMask) == want_cond) &&
                                      (is_exact || mpc_clamped == 0 || old_gen == g);
            const uint8_t old_best  = static_cast<uint8_t>((raw_d >> 40) & 0x7FULL);
            const uint8_t old_sec   = static_cast<uint8_t>((raw_d >> 47) & 0x7FULL);
            const uint8_t old_cost  = static_cast<uint8_t>((raw_d >> 58) & 0x1FULL);
            if (same_cond) {
                const int16_t old_lo = decode_score15(static_cast<uint32_t>(raw_d & 0x7FFFULL));
                const int16_t old_hi = decode_score15(static_cast<uint32_t>((raw_d >> 15) & 0x7FFFULL));
                int16_t new_lo = std::max(old_lo, lo);
                int16_t new_hi = std::min(old_hi, hi);
                if (new_lo > new_hi) {
                    new_lo = lo;
                    new_hi = hi;
                }
                uint8_t new_best = old_best;
                uint8_t new_sec  = old_sec;
                if (move < 64) {
                    if (old_best >= 64) {
                        new_best = move;
                    } else if (is_lower_proved && move != old_best) {
                        new_sec  = old_best;
                        new_best = move;
                    }
                }
                const uint8_t new_cost = std::max(old_cost, cost_clamped);
                const uint64_t packed = pack_with_meta(new_lo, new_hi,
                    (meta & ~(0x1FULL << 58)) | (static_cast<uint64_t>(new_cost) << 58),
                    new_best, new_sec);
                if (packed != raw_d) {
                    store_u64<Atomic, __ATOMIC_RELAXED>(&b.key_xor_data[w], key ^ packed);
                    store_u64<Atomic, __ATOMIC_RELAXED>(&b.data[w], packed);
                }
                return;
            }

            // Cross-generation Exact protection: NEVER overwrite an exact entry with
            // a non-exact or shallower exact entry, regardless of generation change.
            const bool    old_exact = ((raw_d >> 36) & 1ULL) != 0ULL;
            const uint8_t old_depth = static_cast<uint8_t>((raw_d >> 30) & 0x3FULL);
            const uint8_t old_mpc   = static_cast<uint8_t>((raw_d >> 37) & 0x07ULL);
            if (old_exact && (!is_exact || old_depth > d_clamped || (old_depth == d_clamped && old_mpc < mpc_clamped))) {
                return;
            }

            // Different condition: graduated age-weighted replacement (protect age==1 deep entries)
            const int old_age   = static_cast<int>((g - old_gen) & 0x0Fu);
            const int age_bonus = (old_age >= 2) ? 3 : 0;
            const bool overwrite =
                (is_exact && !old_exact) ||
                (is_exact == old_exact &&
                 (static_cast<int>(d_clamped) + age_bonus > static_cast<int>(old_depth) ||
                  (d_clamped == old_depth && (old_age >= 2 || mpc_clamped <= old_mpc))));

            if (!overwrite) {
                if (old_best >= 64 && move < 64 && is_lower_proved) {
                    const uint64_t packed = (raw_d & ~(0x7FULL << 40)) |
                                            (static_cast<uint64_t>(move & 0x7FU) << 40);
                    store_u64<Atomic, __ATOMIC_RELAXED>(&b.key_xor_data[w], key ^ packed);
                    store_u64<Atomic, __ATOMIC_RELAXED>(&b.data[w], packed);
                }
                return;
            }

            // CRITICAL: reset stale opposite bound (never inherit old bounds!)
            // Also protect valid old_best when storing a fail-low bound.
            uint8_t new_best = old_best;
            uint8_t new_sec  = old_sec;
            if (move < 64) {
                if (old_best >= 64) {
                    new_best = move;
                } else if (is_lower_proved && move != old_best) {
                    new_sec  = old_best;
                    new_best = move;
                }
            }
            const uint8_t new_cost = std::max(old_cost, cost_clamped);
            const uint64_t packed = pack_with_meta(lo, hi,
                (meta & ~(0x1FULL << 58)) | (static_cast<uint64_t>(new_cost) << 58),
                new_best, new_sec);
            store_u64<Atomic, __ATOMIC_RELAXED>(&b.key_xor_data[w], key ^ packed);
            store_u64<Atomic, __ATOMIC_RELAXED>(&b.data[w], packed);
        };

        // 1. Check for existing slot with matching key (scalar vars avoid stack-protector spill)
        uint64_t rw0 = 0, rw1 = 0, rw2 = 0, rw3 = 0;
        int victim = 0;
        bool has_empty = false;

        if constexpr (!Atomic) {
#if defined(__ARM_NEON) || defined(__aarch64__)
            const uint64x2_t d01 = vld1q_u64(&b.data[0]);
            const uint64x2_t d23 = vld1q_u64(&b.data[2]);
            const uint64x2_t k01 = vld1q_u64(&b.key_xor_data[0]);
            const uint64x2_t k23 = vld1q_u64(&b.key_xor_data[2]);
            const uint64x2_t vkey = vdupq_n_u64(key);
            const uint64x2_t valid01 = vcltzq_s64(vreinterpretq_s64_u64(d01));
            const uint64x2_t valid23 = vcltzq_s64(vreinterpretq_s64_u64(d23));
            const uint64x2_t eq01 = vandq_u64(vceqq_u64(veorq_u64(k01, d01), vkey), valid01);
            const uint64x2_t eq23 = vandq_u64(vceqq_u64(veorq_u64(k23, d23), vkey), valid23);
            const uint16x4_t eq16 = vmovn_u32(vuzp1q_u32(vreinterpretq_u32_u64(eq01), vreinterpretq_u32_u64(eq23)));
            const uint64_t hit64 = vget_lane_u64(vreinterpret_u64_u16(eq16), 0);
            if (hit64 != 0ULL) {
                const int w = __builtin_ctzll(hit64) >> 4;
                const uint64_t raw_d = (w < 2)
                    ? ((w == 0) ? vgetq_lane_u64(d01, 0) : vgetq_lane_u64(d01, 1))
                    : ((w == 2) ? vgetq_lane_u64(d23, 0) : vgetq_lane_u64(d23, 1));
                handle_match(w, raw_d);
                return;
            }
            const uint16x4_t occ16 = vmovn_u32(vuzp1q_u32(vreinterpretq_u32_u64(valid01), vreinterpretq_u32_u64(valid23)));
            const uint64_t occ64 = vget_lane_u64(vreinterpret_u64_u16(occ16), 0);
            const uint64_t empty64 = (~occ64) & 0x0001000100010001ULL;
            if (empty64 != 0ULL) {
                victim = __builtin_ctzll(empty64) >> 4;
                has_empty = true;
            } else {
                rw0 = vgetq_lane_u64(d01, 0);
                rw1 = vgetq_lane_u64(d01, 1);
                rw2 = vgetq_lane_u64(d23, 0);
                rw3 = vgetq_lane_u64(d23, 1);
            }
#else
            auto set_rw = [&](int w, uint64_t v) noexcept {
                if (w == 0) rw0 = v;
                else if (w == 1) rw1 = v;
                else if (w == 2) rw2 = v;
                else rw3 = v;
            };
            for (int w = 0; w < 4; ++w) {
                const uint64_t raw_d = b.data[w];
                set_rw(w, raw_d);
                if ((raw_d >> 63) == 0ULL) {
                    if (!has_empty) {
                        victim = w;
                        has_empty = true;
                    }
                    continue;
                }
                if ((b.key_xor_data[w] ^ raw_d) == key) {
                    handle_match(w, raw_d);
                    return;
                }
            }
#endif
        } else {
            auto set_rw = [&](int w, uint64_t v) noexcept {
                if (w == 0) rw0 = v;
                else if (w == 1) rw1 = v;
                else if (w == 2) rw2 = v;
                else rw3 = v;
            };
            for (int w = 0; w < 4; ++w) {
                const uint64_t raw_d = load_u64<Atomic, __ATOMIC_RELAXED>(&b.data[w]);
                set_rw(w, raw_d);
                if ((raw_d >> 63) == 0ULL) {
                    if (!has_empty) {
                        victim = w;
                        has_empty = true;
                    }
                    continue;
                }
                const uint64_t raw_k = load_u64<Atomic>(&b.key_xor_data[w]);
                if ((raw_k ^ raw_d) == key) {
                    handle_match(w, raw_d);
                    return;
                }
            }
        }

        // 2. Use first empty slot (found in pass 1) or 3+1 depth-priority victim
        if (!has_empty) {
            alignas(64) static constexpr int16_t kExactAgePrio[32] = {
                128, 88, 32, -96, -96, -96, -96, -96,
                -96, -96, -96, -96, -96, -96, -96, -96,
                2176, 2136, 2080, 416, 416, 416, 416, 416,
                416, 416, 416, 416, 416, 416, 416, 416
            };
            auto calc_prio = [g](uint64_t raw_d, int& out_age) noexcept -> int {
                const uint32_t v_age    = static_cast<uint32_t>((g - static_cast<uint8_t>(raw_d >> 54)) & 0x0Fu);
                const uint32_t idx      = static_cast<uint32_t>((raw_d >> 32) & 0x10ULL) | v_age;
                const int      v_depth16 = static_cast<int>((raw_d >> 26) & 0x3F0ULL);
                const int      v_cost4   = static_cast<int>((raw_d >> 56) & 0x7CULL);
                const int      v_mpc4    = static_cast<int>((raw_d >> 35) & 0x1CULL);
                out_age = static_cast<int>(v_age);
                return static_cast<int>(kExactAgePrio[idx]) + v_depth16 + v_cost4 - v_mpc4;
            };

            int a0 = 0, a1 = 0, a2 = 0;
            const int p0 = calc_prio(rw0, a0);
            const int p1 = calc_prio(rw1, a1);
            const int p2 = calc_prio(rw2, a2);
            int min_prio02 = p0;
            int v02 = 0;
            int v02_age = a0;
            if (p1 < min_prio02) { min_prio02 = p1; v02 = 1; v02_age = a1; }
            if (p2 < min_prio02) { min_prio02 = p2; v02 = 2; v02_age = a2; }

            const int new_prio = (is_exact ? 2048 : 0) +
                                 128 +
                                 static_cast<int>(d_clamped) * 16 +
                                 static_cast<int>(cost_clamped) * 4 -
                                 static_cast<int>(mpc_clamped) * 4;

            if (new_prio >= min_prio02 || v02_age >= 2) {
                victim = v02;
            } else if (!is_exact && d_clamped <= 4u && (new_prio + 16 < min_prio02)) {
                return;
            } else {
                int a3 = 0;
                const int p3 = calc_prio(rw3, a3);
                const bool e3 = ((rw3 >> 36) & 1ULL) != 0ULL;
                const int  d3 = static_cast<int>((rw3 >> 30) & 0x3FULL);
                if (e3 && d3 >= 15 && a3 == 0 && new_prio < p3) {
                    return;
                }
                victim = 3;
            }
        }

        const uint8_t new_best = (move < 64) ? move : MOVE_NONE;
        const uint64_t packed = pack_with_meta(lo, hi, meta, new_best, MOVE_NONE);
        store_u64<Atomic, __ATOMIC_RELAXED>(&b.key_xor_data[victim], key ^ packed);
        store_u64<Atomic, __ATOMIC_RELAXED>(&b.data[victim], packed);
    }

    static_assert(SCORE_INF <= 16383, "SCORE_INF must fit in 15-bit signed");

    static uint64_t encode_score15(int16_t s) noexcept {
        int32_t v = static_cast<int32_t>(s);
        if (v > SCORE_INF) v = SCORE_INF;
        if (v < -SCORE_INF) v = -SCORE_INF;
        return static_cast<uint64_t>(static_cast<uint32_t>(v) & 0x7FFFu);
    }

    static int16_t decode_score15(uint32_t u15) noexcept {
        return static_cast<int16_t>(static_cast<int32_t>(u15 << 17) >> 17);
    }

    static uint64_t pack_with_meta(int16_t lo, int16_t hi, uint64_t meta,
                                   uint8_t best_move, uint8_t second_move) noexcept {
        return encode_score15(lo) |
               (encode_score15(hi) << 15) |
               (static_cast<uint64_t>(best_move & 0x7FU) << 40) |
               (static_cast<uint64_t>(second_move & 0x7FU) << 47) |
               meta;
    }

    static TTData unpack(uint64_t d) noexcept {
        TTData out;
        out.score_lo    = static_cast<int16_t>(static_cast<int64_t>(d << 49) >> 49);
        out.score_hi    = static_cast<int16_t>(static_cast<int64_t>(d << 34) >> 49);
        out.depth       = static_cast<uint8_t>((d >> 30) & 0x3FULL);
        out.is_exact    = ((d >> 36) & 1ULL) != 0ULL;
        out.mpc_level   = static_cast<uint8_t>((d >> 37) & 0x7ULL);
        out.best_move   = static_cast<uint8_t>((d >> 40) & 0x7FULL);
        out.second_move = static_cast<uint8_t>((d >> 47) & 0x7FULL);
        out.gen         = static_cast<uint8_t>((d >> 54) & 0x0FULL);
        out.cost        = static_cast<uint8_t>((d >> 58) & 0x1FULL);
        return out;
    }

    size_t num_buckets_ = 0;
    size_t mask_ = 0;
    HugePageBuffer<TTBucket> buckets_;
};

} // namespace p2c::search
