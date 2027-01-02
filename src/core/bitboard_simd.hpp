#pragma once

#include <array>
#include <cstdint>
#include <utility>

#if defined(__ARM_NEON) || defined(__aarch64__)
#include <arm_neon.h>
#elif defined(__AVX2__)
#include <immintrin.h>
#endif

namespace p2c::bb {

// -----------------------------------------------------------------------------
// Compile-time helpers & ray tables (sq = row * 8 + col, bit 0 = a1)
// -----------------------------------------------------------------------------
namespace detail {

constexpr uint64_t bitreverse64_ce(uint64_t x) noexcept {
    uint64_t r = 0;
    for (int i = 0; i < 64; ++i) {
        if ((x >> i) & 1ULL) {
            r |= (1ULL << (63 - i));
        }
    }
    return r;
}

struct RayTables {
    std::array<std::array<uint64_t, 4>, 64> ray_hi{};
    std::array<std::array<uint64_t, 4>, 64> rev_ray_hi{};
};

constexpr RayTables make_ray_tables() noexcept {
    // 4 line directions in positive-index direction:
    // d=0: +col (+1), d=1: +row (+8), d=2: +row-col (+7), d=3: +row+col (+9)
    constexpr int dr[4] = {0, 1, 1, 1};
    constexpr int dc[4] = {1, 0, -1, 1};
    RayTables t{};
    for (int sq = 0; sq < 64; ++sq) {
        int r0 = sq >> 3;
        int c0 = sq & 7;
        for (int d = 0; d < 4; ++d) {
            uint64_t hi = 0;
            int r = r0 + dr[d];
            int c = c0 + dc[d];
            while (r >= 0 && r < 8 && c >= 0 && c < 8) {
                hi |= (1ULL << (r * 8 + c));
                r += dr[d];
                c += dc[d];
            }
            uint64_t lo = 0;
            r = r0 - dr[d];
            c = c0 - dc[d];
            while (r >= 0 && r < 8 && c >= 0 && c < 8) {
                lo |= (1ULL << (r * 8 + c));
                r -= dr[d];
                c -= dc[d];
            }
            t.ray_hi[sq][d] = hi;
            t.rev_ray_hi[sq][d] = bitreverse64_ce(lo);
        }
    }
    return t;
}

inline constexpr RayTables RAY_TABLES = make_ray_tables();

constexpr int ce_popcount64(uint64_t x) noexcept {
    int cnt = 0;
    while (x) {
        x &= (x - 1);
        ++cnt;
    }
    return cnt;
}

struct alignas(64) DirectRayMasks {
    uint64_t hi[4]{};
    uint64_t lo[4]{};
};

constexpr std::array<DirectRayMasks, 64> make_direct_ray_masks() noexcept {
    std::array<DirectRayMasks, 64> arr{};
    constexpr int dr[4] = {0, 1, 1, 1};
    constexpr int dc[4] = {1, 0, -1, 1};
    for (int sq = 0; sq < 64; ++sq) {
        const int r0 = sq >> 3;
        const int c0 = sq & 7;
        for (int d = 0; d < 4; ++d) {
            uint64_t hi = 0;
            int r = r0 + dr[d];
            int c = c0 + dc[d];
            while (r >= 0 && r < 8 && c >= 0 && c < 8) {
                hi |= (1ULL << (r * 8 + c));
                r += dr[d];
                c += dc[d];
            }
            arr[sq].hi[d] = (ce_popcount64(hi) >= 2) ? hi : 0ULL;

            uint64_t lo = 0;
            r = r0 - dr[d];
            c = c0 - dc[d];
            while (r >= 0 && r < 8 && c >= 0 && c < 8) {
                lo |= (1ULL << (r * 8 + c));
                r -= dr[d];
                c -= dc[d];
            }
            arr[sq].lo[d] = (ce_popcount64(lo) >= 2) ? lo : 0ULL;
        }
    }
    return arr;
}

inline constexpr std::array<DirectRayMasks, 64> DIRECT_RAY_MASKS = make_direct_ray_masks();

struct alignas(64) DirectRayMasksRev {
    uint64_t hi[4]{};     // +1, +8, +7, +9 rays (0 if len < 2)
    uint64_t rev_lo[4]{}; // bitreverse64(-1, -8, -7, -9 rays) (0 if len < 2)
};
static_assert(sizeof(DirectRayMasksRev) == 64, "DirectRayMasksRev must be 64 bytes");

constexpr std::array<DirectRayMasksRev, 64> make_direct_ray_masks_rev() noexcept {
    std::array<DirectRayMasksRev, 64> arr{};
    for (int sq = 0; sq < 64; ++sq) {
        for (int d = 0; d < 4; ++d) {
            arr[sq].hi[d]     = DIRECT_RAY_MASKS[sq].hi[d];
            arr[sq].rev_lo[d] = bitreverse64_ce(DIRECT_RAY_MASKS[sq].lo[d]);
        }
    }
    return arr;
}

inline constexpr std::array<DirectRayMasksRev, 64> DIRECT_RAY_MASKS_REV = make_direct_ray_masks_rev();

// Phase E44-C: 64-square specialized non-zero-direction GPR flip table (eliminates zero-ray work & NEON transfer)
template <int Sq>
uint64_t calc_flip_sq_impl(uint64_t P, uint64_t O) noexcept {
    constexpr DirectRayMasks rm = DIRECT_RAY_MASKS[Sq];
    const uint64_t notO = ~O;
    uint64_t fl = 0ULL;
    if constexpr (rm.hi[0] != 0ULL) {
        const uint64_t oh  = rm.hi[0] & notO;
        const uint64_t out = (oh & (~oh + 1ULL)) & P;
        fl |= out ? (rm.hi[0] & (out - 1ULL)) : 0ULL;
    }
    if constexpr (rm.hi[1] != 0ULL) {
        const uint64_t oh  = rm.hi[1] & notO;
        const uint64_t out = (oh & (~oh + 1ULL)) & P;
        fl |= out ? (rm.hi[1] & (out - 1ULL)) : 0ULL;
    }
    if constexpr (rm.hi[2] != 0ULL) {
        const uint64_t oh  = rm.hi[2] & notO;
        const uint64_t out = (oh & (~oh + 1ULL)) & P;
        fl |= out ? (rm.hi[2] & (out - 1ULL)) : 0ULL;
    }
    if constexpr (rm.hi[3] != 0ULL) {
        const uint64_t oh  = rm.hi[3] & notO;
        const uint64_t out = (oh & (~oh + 1ULL)) & P;
        fl |= out ? (rm.hi[3] & (out - 1ULL)) : 0ULL;
    }
    if constexpr (rm.lo[0] != 0ULL) {
        const uint64_t out = (0x8000000000000000ULL >> __builtin_clzll((notO & rm.lo[0]) | 1ULL)) & (rm.lo[0] & P);
        fl |= rm.lo[0] & (0ULL - (out << 1));
    }
    if constexpr (rm.lo[1] != 0ULL) {
        const uint64_t out = (0x8000000000000000ULL >> __builtin_clzll((notO & rm.lo[1]) | 1ULL)) & (rm.lo[1] & P);
        fl |= rm.lo[1] & (0ULL - (out << 1));
    }
    if constexpr (rm.lo[2] != 0ULL) {
        const uint64_t out = (0x8000000000000000ULL >> __builtin_clzll((notO & rm.lo[2]) | 1ULL)) & (rm.lo[2] & P);
        fl |= rm.lo[2] & (0ULL - (out << 1));
    }
    if constexpr (rm.lo[3] != 0ULL) {
        const uint64_t out = (0x8000000000000000ULL >> __builtin_clzll((notO & rm.lo[3]) | 1ULL)) & (rm.lo[3] & P);
        fl |= rm.lo[3] & (0ULL - (out << 1));
    }
    return fl;
}

using FlipSqFn = uint64_t (*)(uint64_t, uint64_t) noexcept;

template <size_t... Is>
constexpr std::array<FlipSqFn, 64> make_flip_sq_table(std::index_sequence<Is...>) noexcept {
    return {{ &calc_flip_sq_impl<static_cast<int>(Is)>... }};
}

inline constexpr std::array<FlipSqFn, 64> FLIP_SQ_TABLE =
    make_flip_sq_table(std::make_index_sequence<64>{});

} // namespace detail

inline uint64_t calc_flip_sq_table(uint64_t P, uint64_t O, int sq) noexcept {
    return detail::FLIP_SQ_TABLE[static_cast<size_t>(sq)](P, O);
}

// -----------------------------------------------------------------------------
// Portable CTZ
// -----------------------------------------------------------------------------
inline int ctz(uint64_t x) noexcept {
    return __builtin_ctzll(x);
}

inline uint64_t rbit64_portable(uint64_t x) noexcept {
#if defined(__aarch64__)
    uint64_t r;
    __asm__("rbit %0, %1" : "=r"(r) : "r"(x));
    return r;
#else
    x = __builtin_bswap64(x);
    x = ((x & 0x0F0F0F0F0F0F0F0FULL) << 4) | ((x >> 4) & 0x0F0F0F0F0F0F0F0FULL);
    x = ((x & 0x3333333333333333ULL) << 2) | ((x >> 2) & 0x3333333333333333ULL);
    x = ((x & 0x5555555555555555ULL) << 1) | ((x >> 1) & 0x5555555555555555ULL);
    return x;
#endif
}

// Bit-exact 5-shift pure GPR potential mobility (fixes A/H-file omissions, zero NEON V1 pressure)
inline uint64_t get_potential_mobility_bb(uint64_t P, uint64_t O) noexcept {
    constexpr uint64_t kNotH = 0x7F7F7F7F7F7F7F7FULL;
    constexpr uint64_t kNotA = 0xFEFEFEFEFEFEFEFEULL;
    const uint64_t h   = ((O & kNotH) << 1) | ((O & kNotA) >> 1);
    const uint64_t oh  = O | h;
    const uint64_t adj = h | (oh << 8) | (oh >> 8);
    return adj & ~(P | O);
}

// Pure GPR 5-instruction corner bit count (0x8100000000000081ULL -> 0..4).
// Avoids GPR<->NEON crossing and ASIMD V1 pipe contention on ARM64 Neoverse N1.
inline int popcount_corners(uint64_t b) noexcept {
    const uint64_t c = b & 0x8100000000000081ULL;
    const uint64_t t = (c >> 56) + (c & 0xFFULL); // bits 0 and 7 each hold 0..2
    return static_cast<int>((t & 3ULL) + (t >> 7));
}

inline int get_weighted_potential_mobility(uint64_t P, uint64_t O) noexcept {
    const uint64_t pot = get_potential_mobility_bb(P, O);
    return __builtin_popcountll(pot) + popcount_corners(pot);
}

// -----------------------------------------------------------------------------
// Scalar Reference Oracle (zero SIMD, coordinate-stepping flip logic)
// -----------------------------------------------------------------------------
namespace scalar {

inline int popcount(uint64_t x) noexcept {
    x = x - ((x >> 1) & 0x5555555555555555ULL);
    x = (x & 0x3333333333333333ULL) + ((x >> 2) & 0x3333333333333333ULL);
    x = (x + (x >> 4)) & 0x0F0F0F0F0F0F0F0FULL;
    return static_cast<int>((x * 0x0101010101010101ULL) >> 56);
}

inline uint64_t calc_flip(uint64_t P, uint64_t O, int sq) noexcept {
    if (((P | O) >> sq) & 1ULL) return 0ULL;
    constexpr int dr[8] = {-1, -1, -1,  0, 0,  1, 1, 1};
    constexpr int dc[8] = {-1,  0,  1, -1, 1, -1, 0, 1};
    int r0 = sq >> 3;
    int c0 = sq & 7;
    uint64_t flips = 0ULL;
    for (int d = 0; d < 8; ++d) {
        uint64_t line = 0ULL;
        int r = r0 + dr[d];
        int c = c0 + dc[d];
        while (r >= 0 && r < 8 && c >= 0 && c < 8) {
            uint64_t bit = 1ULL << (r * 8 + c);
            if (O & bit) {
                line |= bit;
            } else if (P & bit) {
                flips |= line;
                break;
            } else {
                break;
            }
            r += dr[d];
            c += dc[d];
        }
    }
    return flips;
}

inline uint64_t get_moves(uint64_t P, uint64_t O) noexcept {
    uint64_t empty = ~(P | O);
    uint64_t moves = 0ULL;
    while (empty) {
        int sq = ctz(empty);
        if (calc_flip(P, O, sq) != 0ULL) {
            moves |= (1ULL << sq);
        }
        empty &= (empty - 1);
    }
    return moves;
}

} // namespace scalar

// -----------------------------------------------------------------------------
// ARM64 NEON Backend
// -----------------------------------------------------------------------------
#if defined(__ARM_NEON) || defined(__aarch64__)
namespace neon {

inline int popcount(uint64_t x) noexcept {
    return static_cast<int>(vaddv_u8(vcnt_u8(vcreate_u8(x))));
}

__attribute__((always_inline)) inline uint64_t rbit64(uint64_t x) noexcept {
#if defined(__aarch64__)
    uint64_t r;
    __asm__("rbit %0, %1" : "=r"(r) : "r"(x));
    return r;
#else
    return detail::bitreverse64_ce(x);
#endif
}

__attribute__((always_inline)) inline uint64x2_t rbit64q(uint64x2_t v) noexcept {
    return vreinterpretq_u64_u8(vrbitq_u8(vrev64q_u8(vreinterpretq_u8_u64(v))));
}

// Okuhara-style ARM64 64-bit scalar get_moves (zero NEON V0/V1 vector pressure):
//   +1/-1 use carry-propagation addition (with rbit64 for -1);
//   +/-8, +/-7, +/-9 use 64-bit GPR Kogge-Stone.
// Forced-inline variant dedicated to leaf kernels (e.g. eval_ds32_pure_q3_from_regs)
// so they emit bl==0 without affecting L1I across the other 300+ call sites.
__attribute__((always_inline)) constexpr inline uint64_t ks_pair_inline(uint64_t p, uint64_t mO, int s) noexcept {
    uint64_t fl_p = mO & (p << s);
    fl_p |= mO & (fl_p << s);
    uint64_t fl_n = mO & (p >> s);
    fl_n |= mO & (fl_n >> s);
    const uint64_t adj_p = mO & (mO << s);
    fl_p |= adj_p & (fl_p << (2 * s));
    fl_n |= (adj_p & (fl_n >> s)) >> s;
    fl_p |= adj_p & (fl_p << (2 * s));
    fl_n |= (adj_p & (fl_n >> s)) >> s;
    return (fl_p << s) | (fl_n >> s);
}

__attribute__((always_inline)) inline uint64_t get_moves_okuhara_inline(uint64_t P, uint64_t O) noexcept {
    constexpr uint64_t kMaskH = 0x7E7E7E7E7E7E7E7EULL;
    const uint64_t mO_h = O & kMaskH;

    // +1 (East) & -1 (West) via carry-propagation addition
    const uint64_t east  = mO_h + (mO_h & (P << 1));
    const uint64_t rmO_h = rbit64(mO_h);
    const uint64_t rP    = rbit64(P);
    const uint64_t west  = rbit64(rmO_h + (rmO_h & (rP << 1)));

    const uint64_t raw = east | west
                       | ks_pair_inline(P, O,    8)
                       | ks_pair_inline(P, mO_h, 7)
                       | ks_pair_inline(P, mO_h, 9);
    return raw & ~(P | O);
}

inline uint64_t get_moves_okuhara(uint64_t P, uint64_t O) noexcept {
    return get_moves_okuhara_inline(P, O);
}

template <int S>
__attribute__((always_inline)) static inline uint64x2_t ks_pos_imm(uint64x2_t p, uint64x2_t mO) noexcept {
    uint64x2_t fl        = vandq_u64(mO, vshlq_n_u64(p, S));
    fl                   = vorrq_u64(fl, vandq_u64(mO, vshlq_n_u64(fl, S)));
    const uint64x2_t adj = vandq_u64(mO, vshlq_n_u64(mO, S));
    fl                   = vorrq_u64(fl, vandq_u64(adj, vshlq_n_u64(fl, 2 * S)));
    fl                   = vorrq_u64(fl, vandq_u64(adj, vshlq_n_u64(fl, 2 * S)));
    return vshlq_n_u64(fl, S);
}

// Phase E44-B: Constant-immediate-shift 128-bit {x, rbit64(x)} legal move generator
inline uint64_t get_moves_neon_rbit(uint64_t P, uint64_t O) noexcept {
    const uint64x2_t vP  = vcombine_u64(vcreate_u64(P), vcreate_u64(rbit64(P)));
    const uint64x2_t vO  = vcombine_u64(vcreate_u64(O), vcreate_u64(rbit64(O)));
    const uint64x2_t vOh = vandq_u64(vO, vdupq_n_u64(0x7E7E7E7E7E7E7E7EULL));
    const uint64x2_t ew  = vaddq_u64(vOh, vandq_u64(vOh, vshlq_n_u64(vP, 1)));
    const uint64x2_t acc = vorrq_u64(
        vorrq_u64(ew, ks_pos_imm<8>(vP, vO)),
        vorrq_u64(ks_pos_imm<7>(vP, vOh), ks_pos_imm<9>(vP, vOh))
    );
    const uint64_t raw = vgetq_lane_u64(acc, 0) | rbit64(vgetq_lane_u64(acc, 1));
    return raw & ~(P | O);
}

#ifndef P2C_USE_NEON_RBIT_MOVES
#define P2C_USE_NEON_RBIT_MOVES 0
#endif
inline uint64_t get_moves(uint64_t P, uint64_t O) noexcept {
#if P2C_USE_NEON_RBIT_MOVES
    return get_moves_neon_rbit(P, O);
#else
    return get_moves_okuhara(P, O);
#endif
}

// 4x uint64x2_t Kogge-Stone across all 8 directions:
// lane pairs: (+1, -1), (+8, -8), (+7, -7), (+9, -9)
inline uint64_t get_moves_neon_ks(uint64_t P, uint64_t O) noexcept {
    constexpr uint64_t kMaskH = 0x7E7E7E7E7E7E7E7EULL;
    const uint64x2_t vP = vdupq_n_u64(P);
    const uint64x2_t vO_h = vdupq_n_u64(O & kMaskH);
    const uint64x2_t vO_v = vdupq_n_u64(O);

    const int64x2_t s1_h  = { 1, -1};
    const int64x2_t s2_h  = { 2, -2};
    const int64x2_t s1_v  = { 8, -8};
    const int64x2_t s2_v  = {16, -16};
    const int64x2_t s1_d1 = { 7, -7};
    const int64x2_t s2_d1 = {14, -14};
    const int64x2_t s1_d2 = { 9, -9};
    const int64x2_t s2_d2 = {18, -18};

    auto dir2_moves = [&](uint64x2_t mO, int64x2_t s1, int64x2_t s2) -> uint64x2_t {
        uint64x2_t fl = vandq_u64(mO, vshlq_u64(vP, s1));
        fl = vorrq_u64(fl, vandq_u64(mO, vshlq_u64(fl, s1)));
        uint64x2_t adj = vandq_u64(mO, vshlq_u64(mO, s1));
        fl = vorrq_u64(fl, vandq_u64(adj, vshlq_u64(fl, s2)));
        fl = vorrq_u64(fl, vandq_u64(adj, vshlq_u64(fl, s2)));
        return vshlq_u64(fl, s1);
    };

    uint64x2_t acc = vorrq_u64(
        vorrq_u64(dir2_moves(vO_h, s1_h, s2_h), dir2_moves(vO_v, s1_v, s2_v)),
        vorrq_u64(dir2_moves(vO_h, s1_d1, s2_d1), dir2_moves(vO_h, s1_d2, s2_d2))
    );
    uint64_t raw = vgetq_lane_u64(acc, 0) | vgetq_lane_u64(acc, 1);
    return raw & ~(P | O);
}

inline uint64_t get_moves_and_potential(uint64_t P, uint64_t O, uint64_t& out_pot) noexcept {
    out_pot = get_potential_mobility_bb(P, O);
    return get_moves(P, O);
}

// Zero-LUT hybrid NEON+GPR 8-direction last-empty flip count (single 64B cacheline load)
inline int count_last_flip_neon(uint64_t P, int pos) noexcept {
    const detail::DirectRayMasks& rm = detail::DIRECT_RAY_MASKS[static_cast<size_t>(pos)];
    const uint64x2_t vP  = vdupq_n_u64(P);
    const uint64x2_t one = vdupq_n_u64(1ULL);

    const uint64x2_t m01 = vld1q_u64(&rm.hi[0]);
    const uint64x2_t m23 = vld1q_u64(&rm.hi[2]);
    uint64x2_t o01 = vandq_u64(m01, vP);
    uint64x2_t o23 = vandq_u64(m23, vP);
    o01 = vbicq_u64(o01, vsubq_u64(o01, one));
    o23 = vbicq_u64(o23, vsubq_u64(o23, one));
    const uint64x2_t f_hi = vorrq_u64(vandq_u64(m01, vqsubq_u64(o01, one)),
                                      vandq_u64(m23, vqsubq_u64(o23, one)));

    auto lo_step = [P](uint64_t m) noexcept -> uint64_t {
        const uint64_t mp  = m & P;
        const uint64_t out = (0x8000000000000000ULL >> __builtin_clzll(mp | 1ULL)) & mp;
        return m & (0ULL - (out << 1));
    };
    const uint64_t f_lo = lo_step(rm.lo[0]) | lo_step(rm.lo[1]) | lo_step(rm.lo[2]) | lo_step(rm.lo[3]);
    return static_cast<int>(vaddvq_u8(vcntq_u8(vreinterpretq_u8_u64(f_hi)))) + __builtin_popcountll(f_lo);
}

inline uint64_t calc_flip_neon_ks(uint64_t P, uint64_t O, int sq) noexcept {
    if (((P | O) >> sq) & 1ULL) return 0ULL;
    constexpr uint64_t kMaskH = 0x7E7E7E7E7E7E7E7EULL;
    const uint64x2_t vPos = vdupq_n_u64(1ULL << sq);
    const uint64x2_t vP   = vdupq_n_u64(P);
    const uint64x2_t vO_h = vdupq_n_u64(O & kMaskH);
    const uint64x2_t vO_v = vdupq_n_u64(O);

    const int64x2_t s1_h  = { 1, -1};
    const int64x2_t s2_h  = { 2, -2};
    const int64x2_t s1_v  = { 8, -8};
    const int64x2_t s2_v  = {16, -16};
    const int64x2_t s1_d1 = { 7, -7};
    const int64x2_t s2_d1 = {14, -14};
    const int64x2_t s1_d2 = { 9, -9};
    const int64x2_t s2_d2 = {18, -18};

    auto dir2_flip = [&](uint64x2_t mO, int64x2_t s1, int64x2_t s2) -> uint64x2_t {
        uint64x2_t fl = vandq_u64(mO, vshlq_u64(vPos, s1));
        fl = vorrq_u64(fl, vandq_u64(mO, vshlq_u64(fl, s1)));
        uint64x2_t adj = vandq_u64(mO, vshlq_u64(mO, s1));
        fl = vorrq_u64(fl, vandq_u64(adj, vshlq_u64(fl, s2)));
        fl = vorrq_u64(fl, vandq_u64(adj, vshlq_u64(fl, s2)));
        uint64x2_t outflank = vandq_u64(vshlq_u64(fl, s1), vP);
        uint64x2_t valid = vtstq_u64(outflank, outflank);
        return vandq_u64(fl, valid);
    };

    uint64x2_t acc = vorrq_u64(
        vorrq_u64(dir2_flip(vO_h, s1_h, s2_h), dir2_flip(vO_v, s1_v, s2_v)),
        vorrq_u64(dir2_flip(vO_h, s1_d1, s2_d1), dir2_flip(vO_h, s1_d2, s2_d2))
    );
    return vgetq_lane_u64(acc, 0) | vgetq_lane_u64(acc, 1);
}

inline uint64_t calc_flip_rbit_hq(uint64_t P, uint64_t O, int sq) noexcept {
    if (((P | O) >> sq) & 1ULL) return 0ULL;
    const uint64_t notO   = ~O;
    const uint64_t r_notO = rbit64(notO);
    const uint64_t r_P    = rbit64(P);
    const auto& hi_rays   = detail::RAY_TABLES.ray_hi[sq];
    const auto& rev_rays  = detail::RAY_TABLES.rev_ray_hi[sq];

    uint64_t flips_hi   = 0ULL;
    uint64_t r_flips_lo = 0ULL;
    for (int d = 0; d < 4; ++d) {
        const uint64_t m   = hi_rays[d];
        uint64_t out       = m & notO;
        out               &= (~out + 1ULL);
        flips_hi          |= (out & P) ? (m & (out - 1ULL)) : 0ULL;

        const uint64_t rm  = rev_rays[d];
        uint64_t rout      = rm & r_notO;
        rout              &= (~rout + 1ULL);
        r_flips_lo        |= (rout & r_P) ? (rm & (rout - 1ULL)) : 0ULL;
    }
    return flips_hi | rbit64(r_flips_lo);
}

// Phase E44-B: Pure-NEON 8-direction flip using 64B DirectRayMasksRev + rbit64q
__attribute__((always_inline)) inline uint64_t calc_flip_neon_rbit_pre(
    uint64x2_t vP, uint64x2_t vO, uint64x2_t vP_rev, uint64x2_t vO_rev, uint64x2_t one, int sq) noexcept {
    const detail::DirectRayMasksRev& rm = detail::DIRECT_RAY_MASKS_REV[static_cast<size_t>(sq)];
    const uint64x2_t m01  = vld1q_u64(&rm.hi[0]);
    const uint64x2_t m23  = vld1q_u64(&rm.hi[2]);
    const uint64x2_t rm01 = vld1q_u64(&rm.rev_lo[0]);
    const uint64x2_t rm23 = vld1q_u64(&rm.rev_lo[2]);
    auto ray2 = [&](uint64x2_t m, uint64x2_t vp, uint64x2_t vo) noexcept -> uint64x2_t {
        uint64x2_t o = vbicq_u64(m, vo);
        o = vandq_u64(vbicq_u64(o, vsubq_u64(o, one)), vp);
        return vandq_u64(m, vqsubq_u64(o, one));
    };
    const uint64x2_t f_hi  = vorrq_u64(ray2(m01, vP, vO), ray2(m23, vP, vO));
    const uint64x2_t f_rlo = vorrq_u64(ray2(rm01, vP_rev, vO_rev), ray2(rm23, vP_rev, vO_rev));
    const uint64x2_t f_all = vorrq_u64(f_hi, rbit64q(f_rlo));
    return vget_lane_u64(vorr_u64(vget_low_u64(f_all), vget_high_u64(f_all)), 0);
}

inline uint64_t calc_flip_neon_rbit(uint64_t P, uint64_t O, int sq) noexcept {
    const uint64x2_t vP     = vdupq_n_u64(P);
    const uint64x2_t vO     = vdupq_n_u64(O);
    const uint64x2_t vP_rev = rbit64q(vP);
    const uint64x2_t vO_rev = rbit64q(vO);
    const uint64x2_t one    = vdupq_n_u64(1ULL);
    return calc_flip_neon_rbit_pre(vP, vO, vP_rev, vO_rev, one, sq);
}

// Phase E44-B: Zero-LUT, zero-un-rbit 1-empty leaf flip counter
inline int count_last_flip_rbit_one(uint64_t P, int pos) noexcept {
    const detail::DirectRayMasksRev& rm = detail::DIRECT_RAY_MASKS_REV[static_cast<size_t>(pos)];
    const uint64x2_t vP     = vdupq_n_u64(P);
    const uint64x2_t vP_rev = rbit64q(vP);
    const uint64x2_t one    = vdupq_n_u64(1ULL);
    const uint64x2_t m01    = vld1q_u64(&rm.hi[0]);
    const uint64x2_t m23    = vld1q_u64(&rm.hi[2]);
    const uint64x2_t rm01   = vld1q_u64(&rm.rev_lo[0]);
    const uint64x2_t rm23   = vld1q_u64(&rm.rev_lo[2]);
    auto ray2_last = [&](uint64x2_t m, uint64x2_t vp) noexcept -> uint64x2_t {
        uint64x2_t o = vandq_u64(m, vp);
        o = vbicq_u64(o, vsubq_u64(o, one));
        return vandq_u64(m, vqsubq_u64(o, one));
    };
    const uint64x2_t f_hi  = vorrq_u64(ray2_last(m01, vP), ray2_last(m23, vP));
    const uint64x2_t f_rlo = vorrq_u64(ray2_last(rm01, vP_rev), ray2_last(rm23, vP_rev));
    return static_cast<int>(vaddvq_u8(vaddq_u8(vcntq_u8(vreinterpretq_u8_u64(f_hi)),
                                               vcntq_u8(vreinterpretq_u8_u64(f_rlo)))));
}

template <bool CheckPassCutoff>
inline int eval_last1_rbit_pair(uint64_t P, int pos, int score, int pass_sc, int alpha) noexcept {
    const detail::DirectRayMasksRev& rm = detail::DIRECT_RAY_MASKS_REV[static_cast<size_t>(pos)];
    const uint64x2_t vP     = vdupq_n_u64(P);
    const uint64x2_t vP_rev = rbit64q(vP);
    const uint64x2_t one    = vdupq_n_u64(1ULL);
    const uint64x2_t m01    = vld1q_u64(&rm.hi[0]);
    const uint64x2_t m23    = vld1q_u64(&rm.hi[2]);
    const uint64x2_t rm01   = vld1q_u64(&rm.rev_lo[0]);
    const uint64x2_t rm23   = vld1q_u64(&rm.rev_lo[2]);
    auto ray2_last = [&](uint64x2_t m, uint64x2_t vp) noexcept -> uint64x2_t {
        uint64x2_t o = vandq_u64(m, vp);
        o = vbicq_u64(o, vsubq_u64(o, one));
        return vandq_u64(m, vqsubq_u64(o, one));
    };
    const uint64x2_t f_hi  = vorrq_u64(ray2_last(m01, vP), ray2_last(m23, vP));
    const uint64x2_t f_rlo = vorrq_u64(ray2_last(rm01, vP_rev), ray2_last(rm23, vP_rev));
    const int n_flips = static_cast<int>(vaddvq_u8(vaddq_u8(
        vcntq_u8(vreinterpretq_u8_u64(f_hi)),
        vcntq_u8(vreinterpretq_u8_u64(f_rlo)))));
    if (n_flips != 0) return score + (n_flips << 1);
    if constexpr (CheckPassCutoff) {
        if (pass_sc <= alpha) return pass_sc;
    } else {
        (void)alpha;
    }
    const uint64x2_t vO     = vreinterpretq_u64_u8(vmvnq_u8(vreinterpretq_u8_u64(vP)));
    const uint64x2_t vO_rev = vreinterpretq_u64_u8(vmvnq_u8(vreinterpretq_u8_u64(vP_rev)));
    const uint64x2_t o_hi   = vorrq_u64(ray2_last(m01, vO), ray2_last(m23, vO));
    const uint64x2_t o_rlo  = vorrq_u64(ray2_last(rm01, vO_rev), ray2_last(rm23, vO_rev));
    const int o_flips = static_cast<int>(vaddvq_u8(vaddq_u8(
        vcntq_u8(vreinterpretq_u8_u64(o_hi)),
        vcntq_u8(vreinterpretq_u8_u64(o_rlo)))));
    return (o_flips != 0) ? (score - 2 - (o_flips << 1)) : pass_sc;
}

#ifndef P2C_USE_NEON_RBIT_FLIP
#define P2C_USE_NEON_RBIT_FLIP 0
#endif

inline uint64_t calc_flip_unchecked(uint64_t P, uint64_t O, int sq) noexcept {
#if P2C_USE_NEON_RBIT_FLIP
    return calc_flip_neon_rbit(P, O, sq);
#else
    const detail::DirectRayMasks& rm = detail::DIRECT_RAY_MASKS[static_cast<size_t>(sq)];
    const uint64x2_t vP = vdupq_n_u64(P);
    const uint64x2_t vO = vdupq_n_u64(O);
    const uint64x2_t one = vdupq_n_u64(1ULL);

    const uint64x2_t m01 = vld1q_u64(&rm.hi[0]);
    const uint64x2_t m23 = vld1q_u64(&rm.hi[2]);
    uint64x2_t o01 = vbicq_u64(m01, vO);
    uint64x2_t o23 = vbicq_u64(m23, vO);
    o01 = vandq_u64(vbicq_u64(o01, vsubq_u64(o01, one)), vP);
    o23 = vandq_u64(vbicq_u64(o23, vsubq_u64(o23, one)), vP);
    const uint64x2_t f01 = vandq_u64(m01, vqsubq_u64(o01, one));
    const uint64x2_t f23 = vandq_u64(m23, vqsubq_u64(o23, one));
    const uint64x2_t f_hi = vorrq_u64(f01, f23);

    const uint64_t notO = ~O;
    auto lo_step = [&](uint64_t m) noexcept -> uint64_t {
        const int c = __builtin_clzll((notO & m) | 1ULL);
        const uint64_t hit = static_cast<uint64_t>(static_cast<int64_t>((m & P) << c) >> 63);
        return m & ~(~0ULL >> c) & hit;
    };
    const uint64_t f_lo = lo_step(rm.lo[0]) | lo_step(rm.lo[1]) | lo_step(rm.lo[2]) | lo_step(rm.lo[3]);
    const uint64_t hi_bits = vget_lane_u64(vorr_u64(vget_low_u64(f_hi), vget_high_u64(f_hi)), 0);
    return f_lo | hi_bits;
#endif
}

// Default selected after Neoverse N1 benchmark (verified in bench_bitboard)
inline uint64_t calc_flip(uint64_t P, uint64_t O, int sq) noexcept {
    if (((P | O) >> sq) & 1ULL) return 0ULL;
    return calc_flip_unchecked(P, O, sq);
}

} // namespace neon
#endif // __ARM_NEON || __aarch64__

// -----------------------------------------------------------------------------
// x86-64 AVX2 Backend
// -----------------------------------------------------------------------------
#if defined(__AVX2__)
namespace avx2 {

inline int popcount(uint64_t x) noexcept {
    return static_cast<int>(__builtin_popcountll(x));
}

inline uint64_t get_moves(uint64_t P, uint64_t O) noexcept {
    const __m256i vP = _mm256_set1_epi64x(static_cast<long long>(P));
    const __m256i vMask = _mm256_set_epi64x(
        0x7E7E7E7E7E7E7E7ELL, 0x7E7E7E7E7E7E7E7ELL, -1LL, 0x7E7E7E7E7E7E7E7ELL);
    const __m256i vO = _mm256_and_si256(_mm256_set1_epi64x(static_cast<long long>(O)), vMask);
    const __m256i s1 = _mm256_set_epi64x(9, 7, 8, 1);
    const __m256i s2 = _mm256_set_epi64x(18, 14, 16, 2);

    auto sweep = [&](bool left) -> __m256i {
        auto sh = [&](__m256i x, __m256i cnt) {
            return left ? _mm256_sllv_epi64(x, cnt) : _mm256_srlv_epi64(x, cnt);
        };
        __m256i fl = _mm256_and_si256(vO, sh(vP, s1));
        fl = _mm256_or_si256(fl, _mm256_and_si256(vO, sh(fl, s1)));
        __m256i adj = _mm256_and_si256(vO, sh(vO, s1));
        fl = _mm256_or_si256(fl, _mm256_and_si256(adj, sh(fl, s2)));
        fl = _mm256_or_si256(fl, _mm256_and_si256(adj, sh(fl, s2)));
        return sh(fl, s1);
    };

    __m256i acc = _mm256_or_si256(sweep(true), sweep(false));
    __m128i hi = _mm256_extracti128_si256(acc, 1);
    __m128i lo = _mm256_castsi256_si128(acc);
    __m128i m  = _mm_or_si128(lo, hi);
    uint64_t raw = static_cast<uint64_t>(_mm_cvtsi128_si64(m)) |
                   static_cast<uint64_t>(_mm_extract_epi64(m, 1));
    return raw & ~(P | O);
}

inline uint64_t calc_flip(uint64_t P, uint64_t O, int sq) noexcept {
    if (((P | O) >> sq) & 1ULL) return 0ULL;
    const __m256i vPos = _mm256_set1_epi64x(static_cast<long long>(1ULL << sq));
    const __m256i vP   = _mm256_set1_epi64x(static_cast<long long>(P));
    const __m256i vZero = _mm256_setzero_si256();
    const __m256i vMask = _mm256_set_epi64x(
        0x7E7E7E7E7E7E7E7ELL, 0x7E7E7E7E7E7E7E7ELL, -1LL, 0x7E7E7E7E7E7E7E7ELL);
    const __m256i vO = _mm256_and_si256(_mm256_set1_epi64x(static_cast<long long>(O)), vMask);
    const __m256i s1 = _mm256_set_epi64x(9, 7, 8, 1);
    const __m256i s2 = _mm256_set_epi64x(18, 14, 16, 2);

    auto sweep = [&](bool left) -> __m256i {
        auto sh = [&](__m256i x, __m256i cnt) {
            return left ? _mm256_sllv_epi64(x, cnt) : _mm256_srlv_epi64(x, cnt);
        };
        __m256i fl = _mm256_and_si256(vO, sh(vPos, s1));
        fl = _mm256_or_si256(fl, _mm256_and_si256(vO, sh(fl, s1)));
        __m256i adj = _mm256_and_si256(vO, sh(vO, s1));
        fl = _mm256_or_si256(fl, _mm256_and_si256(adj, sh(fl, s2)));
        fl = _mm256_or_si256(fl, _mm256_and_si256(adj, sh(fl, s2)));
        __m256i outflank = _mm256_and_si256(sh(fl, s1), vP);
        __m256i invalid  = _mm256_cmpeq_epi64(outflank, vZero);
        return _mm256_andnot_si256(invalid, fl);
    };

    __m256i acc = _mm256_or_si256(sweep(true), sweep(false));
    __m128i hi = _mm256_extracti128_si256(acc, 1);
    __m128i lo = _mm256_castsi256_si128(acc);
    __m128i m  = _mm_or_si128(lo, hi);
    return static_cast<uint64_t>(_mm_cvtsi128_si64(m)) |
           static_cast<uint64_t>(_mm_extract_epi64(m, 1));
}

} // namespace avx2
#endif // __AVX2__

// -----------------------------------------------------------------------------
// Active Backend Dispatch
// -----------------------------------------------------------------------------
inline int popcount(uint64_t x) noexcept {
#if defined(__ARM_NEON) || defined(__aarch64__)
    return neon::popcount(x);
#elif defined(__AVX2__)
    return avx2::popcount(x);
#else
    return scalar::popcount(x);
#endif
}

inline uint64_t get_moves(uint64_t P, uint64_t O) noexcept {
#if defined(__ARM_NEON) || defined(__aarch64__)
    return neon::get_moves(P, O);
#elif defined(__AVX2__)
    return avx2::get_moves(P, O);
#else
    return scalar::get_moves(P, O);
#endif
}

inline uint64_t calc_flip(uint64_t P, uint64_t O, int sq) noexcept {
#if defined(__ARM_NEON) || defined(__aarch64__)
    return neon::calc_flip(P, O, sq);
#elif defined(__AVX2__)
    return avx2::calc_flip(P, O, sq);
#else
    return scalar::calc_flip(P, O, sq);
#endif
}

inline uint64_t calc_flip_unchecked(uint64_t P, uint64_t O, int sq) noexcept {
#if defined(__ARM_NEON) || defined(__aarch64__)
    return neon::calc_flip_unchecked(P, O, sq);
#else
    return calc_flip(P, O, sq);
#endif
}

inline uint64_t get_moves_and_potential(uint64_t P, uint64_t O, uint64_t& out_pot) noexcept {
    out_pot = get_potential_mobility_bb(P, O);
    return get_moves(P, O);
}

__attribute__((always_inline)) inline uint64_t rbit64(uint64_t x) noexcept {
#if defined(__aarch64__)
    return neon::rbit64(x);
#else
    return rbit64_portable(x);
#endif
}

// Branchless pure-GPR lone-empty quadrant extractor (returns bits belonging to 1-empty quadrants).
inline uint64_t lone_empties_gpr(uint64_t emp) noexcept {
    const uint64_t eL = emp & 0x0F0F0F0F0F0F0F0FULL;
    const uint64_t eR = emp & 0xF0F0F0F0F0F0F0F0ULL;
    auto keep_lone = [](uint32_t w) noexcept -> uint32_t {
        return ((w & (w - 1u)) == 0u) ? w : 0u;
    };
    const uint32_t r0 = keep_lone(static_cast<uint32_t>(eL));
    const uint32_t r1 = keep_lone(static_cast<uint32_t>(eL >> 32));
    const uint32_t r2 = keep_lone(static_cast<uint32_t>(eR));
    const uint32_t r3 = keep_lone(static_cast<uint32_t>(eR >> 32));
    return static_cast<uint64_t>(r0 | r2) | (static_cast<uint64_t>(r1 | r3) << 32);
}

inline int count_last_flip_rbit_one(uint64_t P, int pos) noexcept {
#if defined(__ARM_NEON) || defined(__aarch64__)
    return neon::count_last_flip_rbit_one(P, pos);
#else
    const detail::DirectRayMasksRev& rm = detail::DIRECT_RAY_MASKS_REV[static_cast<size_t>(pos)];
    const uint64_t P_rev = rbit64(P);
    uint64_t f_hi  = 0ULL;
    uint64_t f_rlo = 0ULL;
    for (int d = 0; d < 4; ++d) {
        const uint64_t mh    = rm.hi[d];
        const uint64_t mph   = mh & P;
        const uint64_t out_h = mph & (~mph + 1ULL);
        f_hi |= out_h ? (mh & (out_h - 1ULL)) : 0ULL;

        const uint64_t mr    = rm.rev_lo[d];
        const uint64_t mpr   = mr & P_rev;
        const uint64_t out_r = mpr & (~mpr + 1ULL);
        f_rlo |= out_r ? (mr & (out_r - 1ULL)) : 0ULL;
    }
    return popcount(f_hi) + popcount(f_rlo);
#endif
}

template <bool CheckPassCutoff>
inline int eval_last1_rbit_pair(uint64_t P, int pos, int score, int pass_sc, int alpha) noexcept {
#if defined(__ARM_NEON) || defined(__aarch64__)
    return neon::eval_last1_rbit_pair<CheckPassCutoff>(P, pos, score, pass_sc, alpha);
#else
    const int n_flips = count_last_flip_rbit_one(P, pos);
    if (n_flips != 0) return score + (n_flips << 1);
    if constexpr (CheckPassCutoff) {
        if (pass_sc <= alpha) return pass_sc;
    } else {
        (void)alpha;
    }
    const int o_flips = count_last_flip_rbit_one(~P, pos);
    return (o_flips != 0) ? (score - 2 - (o_flips << 1)) : pass_sc;
#endif
}

inline int count_last_flip_fast(uint64_t P, int pos) noexcept {
#if defined(__ARM_NEON) || defined(__aarch64__)
    return neon::count_last_flip_neon(P, pos);
#else
    return count_last_flip_rbit_one(P, pos);
#endif
}

// Node-hoisted flip context: precomputes P_, ~O_, vP_, vO_, one_ once per node (ARM64 NEON)
// eliminating 36 scalar lo_step instructions per square in last2..6 loops.
struct FlipContext {
#if defined(__ARM_NEON) || defined(__aarch64__)
    uint64_t   P_;
    uint64_t   notO_;
    uint64x2_t vP_;
    uint64x2_t vO_;
    uint64x2_t one_;

    FlipContext(uint64_t P, uint64_t O) noexcept
        : P_(P),
          notO_(~O),
          vP_(vdupq_n_u64(P)),
          vO_(vdupq_n_u64(O)),
          one_(vdupq_n_u64(1ULL)) {}

    inline uint64_t calc_flip(int sq) const noexcept {
        const detail::DirectRayMasks& rm = detail::DIRECT_RAY_MASKS[static_cast<size_t>(sq)];
        const uint64x2_t m01 = vld1q_u64(&rm.hi[0]);
        const uint64x2_t m23 = vld1q_u64(&rm.hi[2]);
        uint64x2_t o01 = vbicq_u64(m01, vO_);
        uint64x2_t o23 = vbicq_u64(m23, vO_);
        o01 = vandq_u64(vbicq_u64(o01, vsubq_u64(o01, one_)), vP_);
        o23 = vandq_u64(vbicq_u64(o23, vsubq_u64(o23, one_)), vP_);
        const uint64x2_t f01  = vandq_u64(m01, vqsubq_u64(o01, one_));
        const uint64x2_t f23  = vandq_u64(m23, vqsubq_u64(o23, one_));
        const uint64x2_t f_hi = vorrq_u64(f01, f23);
        const uint64_t hi_bits = vget_lane_u64(vorr_u64(vget_low_u64(f_hi), vget_high_u64(f_hi)), 0);

        const uint64_t P = P_;
        const uint64_t notO = notO_;
        auto lo_step = [P, notO](uint64_t m) noexcept -> uint64_t {
            const int c = __builtin_clzll((notO & m) | 1ULL);
            const uint64_t hit = static_cast<uint64_t>(static_cast<int64_t>((m & P) << c) >> 63);
            return m & ~(~0ULL >> c) & hit;
        };
        const uint64_t lo_bits = lo_step(rm.lo[0]) | lo_step(rm.lo[1]) | lo_step(rm.lo[2]) | lo_step(rm.lo[3]);
        return lo_bits | hi_bits;
    }
#else
    uint64_t P_;
    uint64_t O_;

    FlipContext(uint64_t P, uint64_t O) noexcept : P_(P), O_(O) {}

    inline uint64_t calc_flip(int sq) const noexcept {
        return calc_flip_unchecked(P_, O_, sq);
    }
#endif
};

// Phase E21-A: Neoverse N1 port-balanced node-hoisted hybrid flip context.
// Hoists P_, ~O_, vP_, vO_, one_ once per node; executes hi[0..3] on NEON V0/V1
// (single UMOV via vorr_u64) in parallel with lo[0..3] on GPR I-pipes.
struct FlipContextHybrid {
#if defined(__ARM_NEON) || defined(__aarch64__)
    uint64_t   P_;
    uint64_t   notO_;
    uint64x2_t vP_;
    uint64x2_t vO_;
    uint64x2_t one_;

    FlipContextHybrid(uint64_t P, uint64_t O) noexcept
        : P_(P),
          notO_(~O),
          vP_(vdupq_n_u64(P)),
          vO_(vdupq_n_u64(O)),
          one_(vdupq_n_u64(1ULL)) {}

    __attribute__((always_inline))
    inline uint64_t calc_flip_unchecked(int sq) const noexcept {
        const detail::DirectRayMasks& rm = detail::DIRECT_RAY_MASKS[static_cast<size_t>(sq)];
        const uint64x2_t m01 = vld1q_u64(&rm.hi[0]);
        const uint64x2_t m23 = vld1q_u64(&rm.hi[2]);
        uint64x2_t o01 = vbicq_u64(m01, vO_);
        uint64x2_t o23 = vbicq_u64(m23, vO_);
        o01 = vandq_u64(vbicq_u64(o01, vsubq_u64(o01, one_)), vP_);
        o23 = vandq_u64(vbicq_u64(o23, vsubq_u64(o23, one_)), vP_);
        const uint64x2_t f01  = vandq_u64(m01, vqsubq_u64(o01, one_));
        const uint64x2_t f23  = vandq_u64(m23, vqsubq_u64(o23, one_));
        const uint64x2_t f_hi = vorrq_u64(f01, f23);
        const uint64_t hi_bits = vget_lane_u64(vorr_u64(vget_low_u64(f_hi), vget_high_u64(f_hi)), 0);

        const uint64_t P = P_;
        const uint64_t notO = notO_;
        auto lo_step = [P, notO](uint64_t m) noexcept -> uint64_t {
            const int c = __builtin_clzll((notO & m) | 1ULL);
            const uint64_t hit = static_cast<uint64_t>(static_cast<int64_t>((m & P) << c) >> 63);
            return m & ~(~0ULL >> c) & hit;
        };
        const uint64_t lo_bits = lo_step(rm.lo[0]) | lo_step(rm.lo[1]) | lo_step(rm.lo[2]) | lo_step(rm.lo[3]);
        return lo_bits | hi_bits;
    }
#else
    uint64_t P_;
    uint64_t notO_;

    FlipContextHybrid(uint64_t P, uint64_t O) noexcept : P_(P), notO_(~O) {}

    __attribute__((always_inline))
    inline uint64_t calc_flip_unchecked(int sq) const noexcept {
        const detail::DirectRayMasks& rm = detail::DIRECT_RAY_MASKS[static_cast<size_t>(sq)];
        const uint64_t P    = P_;
        const uint64_t notO = notO_;
        uint64_t f = 0ULL;
        for (int d = 0; d < 4; ++d) {
            const uint64_t mh    = rm.hi[d];
            const uint64_t oh    = mh & notO;
            const uint64_t out_h = (oh & (~oh + 1ULL)) & P;
            f |= out_h ? (mh & (out_h - 1ULL)) : 0ULL;

            const uint64_t ml    = rm.lo[d];
            const uint64_t out_l = (0x8000000000000000ULL >> __builtin_clzll((notO & ml) | 1ULL)) & (ml & P);
            f |= ml & (0ULL - (out_l << 1));
        }
        return f;
    }
#endif
};

// Phase E44-B: Pure-NEON node-hoisted flip context using DirectRayMasksRev + rbit64q
struct FlipContextNeonRbit {
#if defined(__ARM_NEON) || defined(__aarch64__)
    uint64x2_t vP_;
    uint64x2_t vO_;
    uint64x2_t vP_rev_;
    uint64x2_t vO_rev_;
    uint64x2_t one_;

    FlipContextNeonRbit(uint64_t P, uint64_t O) noexcept
        : vP_(vdupq_n_u64(P)),
          vO_(vdupq_n_u64(O)),
          vP_rev_(neon::rbit64q(vP_)),
          vO_rev_(neon::rbit64q(vO_)),
          one_(vdupq_n_u64(1ULL)) {}

    inline uint64_t calc_flip_unchecked(int sq) const noexcept {
        return neon::calc_flip_neon_rbit_pre(vP_, vO_, vP_rev_, vO_rev_, one_, sq);
    }
#else
    uint64_t P_;
    uint64_t O_;

    FlipContextNeonRbit(uint64_t P, uint64_t O) noexcept : P_(P), O_(O) {}

    inline uint64_t calc_flip_unchecked(int sq) const noexcept {
        return calc_flip_unchecked_portable(sq);
    }

private:
    inline uint64_t calc_flip_unchecked_portable(int sq) const noexcept {
        const detail::DirectRayMasksRev& rm = detail::DIRECT_RAY_MASKS_REV[static_cast<size_t>(sq)];
        const uint64_t notO  = ~O_;
        const uint64_t rP    = rbit64(P_);
        const uint64_t rNotO = rbit64(notO);
        uint64_t f_hi  = 0ULL;
        uint64_t f_rlo = 0ULL;
        for (int d = 0; d < 4; ++d) {
            const uint64_t mh = rm.hi[d];
            uint64_t oh = mh & notO;
            oh = (oh & (~oh + 1ULL)) & P_;
            f_hi |= oh ? (mh & (oh - 1ULL)) : 0ULL;

            const uint64_t mr = rm.rev_lo[d];
            uint64_t orv = mr & rNotO;
            orv = (orv & (~orv + 1ULL)) & rP;
            f_rlo |= orv ? (mr & (orv - 1ULL)) : 0ULL;
        }
        return f_hi | rbit64(f_rlo);
    }
#endif
};

// Phase E44-C: Zero-setup GPR flip context backed by 64-square specialized FLIP_SQ_TABLE
struct FlipContextSqTable {
    uint64_t P_;
    uint64_t O_;

    FlipContextSqTable(uint64_t P, uint64_t O) noexcept : P_(P), O_(O) {}

    __attribute__((always_inline))
    inline uint64_t calc_flip_unchecked(int sq) const noexcept {
        return calc_flip_sq_table(P_, O_, sq);
    }
};

#ifndef P2C_USE_FLIP_SQ_TABLE
#define P2C_USE_FLIP_SQ_TABLE 0
#endif
#ifndef P2C_USE_NEON_RBIT_FLIP
#define P2C_USE_NEON_RBIT_FLIP 0
#endif
using FastFlipContext =
#if P2C_USE_FLIP_SQ_TABLE
    FlipContextSqTable;
#elif (defined(__ARM_NEON) || defined(__aarch64__)) && P2C_USE_NEON_RBIT_FLIP
    FlipContextNeonRbit;
#else
    FlipContextHybrid;
#endif

} // namespace p2c::bb
