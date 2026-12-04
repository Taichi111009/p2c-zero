#pragma once

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <memory>

#include "core/types.hpp"

namespace p2c::search {

struct TTEntry {
    std::atomic<uint64_t> key_xor_data;
    std::atomic<uint64_t> data;
};
static_assert(sizeof(TTEntry) == 16, "TTEntry must be 16 bytes");

struct alignas(64) TTBucket {
    TTEntry entries[4];
};
static_assert(sizeof(TTBucket) == 64, "TTBucket must be 64 bytes");

struct TTData {
    int16_t score_lo;
    int16_t score_hi;
    uint8_t depth;
    bool    is_exact;
    uint8_t mpc_level;
    uint8_t best_move;
    uint8_t second_move;
    uint8_t gen;
};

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
        for (size_t i = 0; i < num_buckets_; ++i) {
            for (int w = 0; w < 4; ++w) {
                buckets_[i].entries[w].key_xor_data.store(0ULL, std::memory_order_relaxed);
                buckets_[i].entries[w].data.store(0ULL, std::memory_order_relaxed);
            }
        }
    }

    size_t bucket_index(uint64_t key) const noexcept {
        return static_cast<size_t>((key >> 1) & mask_);
    }

    void prefetch(uint64_t key) const noexcept {
        __builtin_prefetch(&buckets_[bucket_index(key)], 0, 1);
    }

    bool probe(uint64_t key, TTData& out) const noexcept {
        const TTBucket& b = buckets_[bucket_index(key)];
        for (int w = 0; w < 4; ++w) {
            uint64_t d = b.entries[w].data.load(std::memory_order_relaxed);
            uint64_t k = b.entries[w].key_xor_data.load(std::memory_order_relaxed);
            if (((k ^ d) == key) && ((d >> 63) != 0ULL)) {
                out = unpack(d);
                return true;
            }
        }
        return false;
    }

    void store(uint64_t key, uint8_t depth, bool is_exact, uint8_t mpc_level,
               int16_t lo, int16_t hi, uint8_t move, uint8_t gen) noexcept {
        TTBucket& b = buckets_[bucket_index(key)];
        const uint8_t g = static_cast<uint8_t>(gen & 0x7FU);
        const uint8_t d_clamped = static_cast<uint8_t>(depth & 0x3FU);
        const uint8_t mpc_clamped = static_cast<uint8_t>(mpc_level & 0x7U);
        const bool is_lower_proved = (lo > -SCORE_INF);

        // 1. Check for existing slot with matching key
        for (int w = 0; w < 4; ++w) {
            uint64_t raw_d = b.entries[w].data.load(std::memory_order_relaxed);
            uint64_t raw_k = b.entries[w].key_xor_data.load(std::memory_order_relaxed);
            if (((raw_k ^ raw_d) == key) && ((raw_d >> 63) != 0ULL)) {
                TTData old = unpack(raw_d);
                const bool same_cond = (old.depth == d_clamped) &&
                                       (old.is_exact == is_exact) &&
                                       (old.mpc_level == mpc_clamped);
                if (same_cond) {
                    int16_t new_lo = std::max(old.score_lo, lo);
                    int16_t new_hi = std::min(old.score_hi, hi);
                    if (new_lo > new_hi) {
                        new_lo = lo;
                        new_hi = hi;
                    }
                    uint8_t new_best = old.best_move;
                    uint8_t new_sec  = old.second_move;
                    if (move < 64) {
                        if (old.best_move >= 64) {
                            new_best = move;
                        } else if (is_lower_proved && move != old.best_move) {
                            new_sec  = old.best_move;
                            new_best = move;
                        }
                    }
                    uint64_t packed = pack(new_lo, new_hi, d_clamped, is_exact,
                                           mpc_clamped, new_best, new_sec, g);
                    b.entries[w].data.store(packed, std::memory_order_relaxed);
                    b.entries[w].key_xor_data.store(key ^ packed, std::memory_order_relaxed);
                    return;
                }

                // Different condition: overwrite only if higher priority or stale gen
                const bool overwrite =
                    (old.gen != g) ||
                    (is_exact && !old.is_exact) ||
                    (is_exact == old.is_exact &&
                     (d_clamped > old.depth ||
                      (d_clamped == old.depth && mpc_clamped <= old.mpc_level)));

                if (!overwrite) {
                    return;
                }

                // CRITICAL: reset stale opposite bound (never inherit old bounds!)
                // Also protect valid old.best_move when storing a fail-low bound.
                uint8_t new_best = old.best_move;
                uint8_t new_sec  = old.second_move;
                if (move < 64) {
                    if (old.best_move >= 64) {
                        new_best = move;
                    } else if (is_lower_proved && move != old.best_move) {
                        new_sec  = old.best_move;
                        new_best = move;
                    }
                }
                uint64_t packed = pack(lo, hi, d_clamped, is_exact,
                                       mpc_clamped, new_best, new_sec, g);
                b.entries[w].data.store(packed, std::memory_order_relaxed);
                b.entries[w].key_xor_data.store(key ^ packed, std::memory_order_relaxed);
                return;
            }
        }

        // 2. Find empty slot or lowest-priority victim
        int victim = 0;
        int min_prio = 0x7FFFFFFF;
        for (int w = 0; w < 4; ++w) {
            uint64_t raw_d = b.entries[w].data.load(std::memory_order_relaxed);
            if ((raw_d >> 63) == 0ULL) {
                victim = w;
                break;
            }
            TTData old = unpack(raw_d);
            int prio = ((old.gen == g) ? 1024 : 0) +
                       (old.is_exact ? 512 : 0) +
                       static_cast<int>(old.depth) * 4 -
                       static_cast<int>(old.mpc_level);
            if (prio < min_prio) {
                min_prio = prio;
                victim = w;
            }
        }

        uint8_t new_best = (move < 64) ? move : MOVE_NONE;
        uint64_t packed = pack(lo, hi, d_clamped, is_exact,
                               mpc_clamped, new_best, MOVE_NONE, g);
        b.entries[victim].data.store(packed, std::memory_order_relaxed);
        b.entries[victim].key_xor_data.store(key ^ packed, std::memory_order_relaxed);
    }

    size_t num_buckets() const noexcept { return num_buckets_; }
    const TTBucket* data_ptr() const noexcept { return buckets_.data(); }

private:
    void init_buckets(size_t pow2_buckets) {
        num_buckets_ = (pow2_buckets == 0) ? 1 : pow2_buckets;
        mask_ = num_buckets_ - 1;
        buckets_.clear();
        buckets_.resize(num_buckets_);
        clear();
    }

    static uint64_t pack(int16_t lo, int16_t hi, uint8_t depth, bool is_exact,
                         uint8_t mpc_level, uint8_t best_move, uint8_t second_move,
                         uint8_t gen) noexcept {
        return (static_cast<uint64_t>(static_cast<uint16_t>(lo))) |
               (static_cast<uint64_t>(static_cast<uint16_t>(hi)) << 16) |
               (static_cast<uint64_t>(depth & 0x3FU) << 32) |
               (static_cast<uint64_t>(is_exact ? 1ULL : 0ULL) << 38) |
               (static_cast<uint64_t>(mpc_level & 0x7U) << 39) |
               (static_cast<uint64_t>(best_move & 0x7FU) << 42) |
               (static_cast<uint64_t>(second_move & 0x7FU) << 49) |
               (static_cast<uint64_t>(gen & 0x7FU) << 56) |
               (1ULL << 63);
    }

    static TTData unpack(uint64_t d) noexcept {
        TTData out;
        out.score_lo    = static_cast<int16_t>(static_cast<uint16_t>(d & 0xFFFFULL));
        out.score_hi    = static_cast<int16_t>(static_cast<uint16_t>((d >> 16) & 0xFFFFULL));
        out.depth       = static_cast<uint8_t>((d >> 32) & 0x3FULL);
        out.is_exact    = ((d >> 38) & 1ULL) != 0ULL;
        out.mpc_level   = static_cast<uint8_t>((d >> 39) & 0x7ULL);
        out.best_move   = static_cast<uint8_t>((d >> 42) & 0x7FULL);
        out.second_move = static_cast<uint8_t>((d >> 49) & 0x7FULL);
        out.gen         = static_cast<uint8_t>((d >> 56) & 0x7FULL);
        return out;
    }

    size_t num_buckets_ = 0;
    size_t mask_ = 0;
    HugePageBuffer<TTBucket> buckets_;
};

} // namespace p2c::search
