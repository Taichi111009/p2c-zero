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

} // namespace detail

// -----------------------------------------------------------------------------
// Portable CTZ
// -----------------------------------------------------------------------------
inline int ctz(uint64_t x) noexcept {
    return __builtin_ctzll(x);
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

// 4x uint64x2_t Kogge-Stone across all 8 directions:
// lane pairs: (+1, -1), (+8, -8), (+7, -7), (+9, -9)
inline uint64_t get_moves(uint64_t P, uint64_t O) noexcept {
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

// Default selected after Neoverse N1 benchmark (verified in bench_bitboard)
inline uint64_t calc_flip(uint64_t P, uint64_t O, int sq) noexcept {
    return calc_flip_rbit_hq(P, O, sq);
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

} // namespace p2c::bb
