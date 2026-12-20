#pragma once

#include <array>
#include <cstdint>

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

} // namespace detail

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

inline uint64_t rbit64(uint64_t x) noexcept {
#if defined(__aarch64__)
    uint64_t r;
    __asm__("rbit %0, %1" : "=r"(r) : "r"(x));
    return r;
#else
    return detail::bitreverse64_ce(x);
#endif
}

// Okuhara-style ARM64 64-bit scalar get_moves (zero NEON V0/V1 vector pressure):
//   +1/-1 use carry-propagation addition (with rbit64 for -1);
//   +/-8, +/-7, +/-9 use 64-bit GPR Kogge-Stone.
inline uint64_t get_moves_okuhara(uint64_t P, uint64_t O) noexcept {
    constexpr uint64_t kMaskH = 0x7E7E7E7E7E7E7E7EULL;
    const uint64_t mO_h = O & kMaskH;

    // +1 (East) & -1 (West) via carry-propagation addition
    const uint64_t east  = mO_h + (mO_h & (P << 1));
    const uint64_t rmO_h = rbit64(mO_h);
    const uint64_t rP    = rbit64(P);
    const uint64_t west  = rbit64(rmO_h + (rmO_h & (rP << 1)));

    auto ks_pos = [](uint64_t p, uint64_t mO, int s) constexpr noexcept -> uint64_t {
        uint64_t fl = mO & (p << s);
        fl |= mO & (fl << s);
        const uint64_t adj = mO & (mO << s);
        fl |= adj & (fl << (2 * s));
        fl |= adj & (fl << (2 * s));
        return fl << s;
    };
    auto ks_neg = [](uint64_t p, uint64_t mO, int s) constexpr noexcept -> uint64_t {
        uint64_t fl = mO & (p >> s);
        fl |= mO & (fl >> s);
        const uint64_t adj = mO & (mO >> s);
        fl |= adj & (fl >> (2 * s));
        fl |= adj & (fl >> (2 * s));
        return fl >> s;
    };

    const uint64_t raw = east | west
                       | ks_pos(P, O,    8) | ks_neg(P, O,    8)
                       | ks_pos(P, mO_h, 7) | ks_neg(P, mO_h, 7)
                       | ks_pos(P, mO_h, 9) | ks_neg(P, mO_h, 9);
    return raw & ~(P | O);
}

inline uint64_t get_moves(uint64_t P, uint64_t O) noexcept {
    return get_moves_okuhara(P, O);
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
    return get_moves_okuhara(P, O);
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

inline uint64_t calc_flip_unchecked(uint64_t P, uint64_t O, int sq) noexcept {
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
        const uint64_t out = (0x8000000000000000ULL >> __builtin_clzll((notO & m) | 1ULL)) & m & P;
        return m & (0ULL - (out << 1));
    };
    const uint64_t f_lo = lo_step(rm.lo[0]) | lo_step(rm.lo[1]) | lo_step(rm.lo[2]) | lo_step(rm.lo[3]);
    const uint64_t hi_bits = vget_lane_u64(vorr_u64(vget_low_u64(f_hi), vget_high_u64(f_hi)), 0);
    return f_lo | hi_bits;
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

inline uint64_t rbit64(uint64_t x) noexcept {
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

inline int count_last_flip_fast(uint64_t P, int pos) noexcept {
#if defined(__ARM_NEON) || defined(__aarch64__)
    return neon::count_last_flip_neon(P, pos);
#else
    const detail::DirectRayMasks& rm = detail::DIRECT_RAY_MASKS[static_cast<size_t>(pos)];
    uint64_t f_hi = 0ULL;
    uint64_t f_lo = 0ULL;
    for (int d = 0; d < 4; ++d) {
        const uint64_t mh    = rm.hi[d];
        const uint64_t mph   = mh & P;
        const uint64_t out_h = mph & (~mph + 1ULL);
        f_hi |= out_h ? (mh & (out_h - 1ULL)) : 0ULL;

        const uint64_t ml    = rm.lo[d];
        const uint64_t mpl   = ml & P;
        const uint64_t out_l = (0x8000000000000000ULL >> __builtin_clzll(mpl | 1ULL)) & mpl;
        f_lo |= ml & (0ULL - (out_l << 1));
    }
    return popcount(f_hi | f_lo);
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
            const uint64_t mp  = m & P;
            const uint64_t out = (0x8000000000000000ULL >> __builtin_clzll((notO & m) | 1ULL)) & mp;
            return m & (0ULL - (out << 1));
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
            const uint64_t mp  = m & P;
            const uint64_t out = (0x8000000000000000ULL >> __builtin_clzll((notO & m) | 1ULL)) & mp;
            return m & (0ULL - (out << 1));
        };
        const uint64_t lo_bits = lo_step(rm.lo[0]) | lo_step(rm.lo[1]) | lo_step(rm.lo[2]) | lo_step(rm.lo[3]);
        return lo_bits | hi_bits;
    }
#else
    uint64_t P_;
    uint64_t notO_;

    FlipContextHybrid(uint64_t P, uint64_t O) noexcept : P_(P), notO_(~O) {}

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

} // namespace p2c::bb
