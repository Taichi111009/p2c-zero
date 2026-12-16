#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>

#if defined(__ARM_NEON) || defined(__aarch64__)
#include <arm_neon.h>
#endif

#include "core/bitboard_simd.hpp"
#include "core/types.hpp"

namespace p2c::eval {

using p2c::HugePageBuffer;

// -----------------------------------------------------------------------------
// .p2z quantized binary weights header (64 bytes)
// -----------------------------------------------------------------------------
struct alignas(8) P2zHeader {
    char     magic[8];        // "P2CZERO\0"
    uint32_t version;         // 1
    uint32_t model_type;      // 1 = FusedNTupleEval (Cand A), 2 = L2HybridEval (Cand B)
    uint32_t sub_config;      // Cand A: 0=linear, 1=full; Cand B: PatchProjDim (8 or 16)
    uint32_t num_plies;       // 60
    uint64_t payload_bytes;   // byte size of payload following header
    uint64_t checksum_fnv1a64;
    uint8_t  reserved[24];
};
static_assert(sizeof(P2zHeader) == 64, "P2zHeader must be 64 bytes");

inline uint64_t fnv1a64(const void* data, size_t len) noexcept {
    const auto* p = static_cast<const uint8_t*>(data);
    uint64_t h = 0xCBF29CE484222325ULL;
    for (size_t i = 0; i < len; ++i) {
        h ^= static_cast<uint64_t>(p[i]);
        h *= 0x100000001B3ULL;
    }
    return h;
}

inline P2zHeader make_p2z_header(uint32_t model_type, uint32_t sub_config,
                                 uint64_t payload_bytes, uint64_t checksum) noexcept {
    P2zHeader h{};
    std::memcpy(h.magic, "P2CZERO\0", 8);
    h.version         = 1u;
    h.model_type      = model_type;
    h.sub_config      = sub_config;
    h.num_plies       = 60u;
    h.payload_bytes   = payload_bytes;
    h.checksum_fnv1a64 = checksum;
    return h;
}

inline bool validate_p2z_header(const P2zHeader& h, uint32_t expected_model_type,
                                uint32_t expected_sub_config, uint64_t expected_payload) noexcept {
    if (std::memcmp(h.magic, "P2CZERO\0", 8) != 0) return false;
    if (h.version != 1u) return false;
    if (h.model_type != expected_model_type) return false;
    if (h.sub_config != expected_sub_config) return false;
    if (h.num_plies != 60u) return false;
    if (h.payload_bytes != expected_payload) return false;
    return true;
}

// -----------------------------------------------------------------------------
// Bit-exact arithmetic right shifts matching ARM64 NEON vshrq_n_s32 / vshrq_n_s16
// (floor toward -infinity, completely free of signed shift UB)
// -----------------------------------------------------------------------------
template <int Shift>
inline constexpr int32_t asr32(int32_t x) noexcept {
    static_assert(Shift >= 1 && Shift <= 30, "Shift out of range");
    if (x >= 0) {
        return static_cast<int32_t>(static_cast<uint32_t>(x) >> Shift);
    }
    const uint32_t neg = 0u - static_cast<uint32_t>(x);
    const uint32_t q   = (neg + ((1u << Shift) - 1u)) >> Shift;
    return -static_cast<int32_t>(q);
}

template <int Shift>
inline constexpr int16_t asr16(int16_t x) noexcept {
    static_assert(Shift >= 1 && Shift <= 14, "Shift out of range");
    return static_cast<int16_t>(asr32<Shift>(static_cast<int32_t>(x)));
}

inline constexpr int8_t clamp_s8_sym(int32_t x) noexcept {
    if (x > 127) return 127;
    if (x < -127) return -127;
    return static_cast<int8_t>(x);
}

inline constexpr int8_t clamp_u7(int32_t x) noexcept {
    if (x > 127) return 127;
    if (x < 0) return 0;
    return static_cast<int8_t>(x);
}

inline constexpr uint8_t screlu_s8(int32_t a_u7) noexcept {
    return static_cast<uint8_t>((a_u7 * a_u7) >> 7);
}

// -----------------------------------------------------------------------------
// Integer-only exp LUT for leaf sigma: logit == 0 -> sigma = 0 (Zero-Init MPC fallback)
// Otherwise maps clamp(asr32(logit, 7), -127, 127) -> [64, 4096] around 640.
// -----------------------------------------------------------------------------
inline const std::array<uint16_t, 256>& sigma_lut() noexcept {
    static const std::array<uint16_t, 256> lut = []() {
        std::array<uint16_t, 256> t{};
        for (int i = 0; i < 256; ++i) {
            const double val = 640.0 * std::exp(static_cast<double>(i - 128) / 64.0);
            const long r     = std::lround(val);
            t[static_cast<size_t>(i)] = static_cast<uint16_t>(std::clamp<long>(r, 64L, 4096L));
        }
        return t;
    }();
    return lut;
}

inline uint16_t logit_to_sigma(int32_t logit) noexcept {
    if (logit == 0) return 0;
    const int32_t q = std::clamp<int32_t>(asr32<7>(logit), -127, 127);
    return sigma_lut()[static_cast<size_t>(q + 128)];
}

// -----------------------------------------------------------------------------
// Exact D4 square & bitboard symmetries (sym in 0..7)
// sym bit 2 = horizontal mirror (c -> 7 - c); bits 0..1 = rot90 CW times (r,c)->(c,7-r).
// Notably sym == 7 is exact main-diagonal transpose (r, c) <-> (c, r).
// -----------------------------------------------------------------------------
inline constexpr int d4_sq(int sq, int sym) noexcept {
    int r = sq >> 3;
    int c = sq & 7;
    if ((sym >> 2) & 1) {
        c = 7 - c;
    }
    const int rot = sym & 3;
    for (int k = 0; k < rot; ++k) {
        int nr = c;
        int nc = 7 - r;
        r = nr;
        c = nc;
    }
    return (r << 3) | c;
}

inline uint64_t transform_bb(uint64_t b, int sym) noexcept {
    uint64_t out = 0ULL;
    while (b) {
        int sq = bb::ctz(b);
        b &= (b - 1);
        out |= (1ULL << d4_sq(sq, sym));
    }
    return out;
}

// -----------------------------------------------------------------------------
// Bit-exact 16 mobility & positional features (zero Flood-Fill, strictly D4 x Z2 invariant)
// -----------------------------------------------------------------------------
inline uint64_t dilate8(uint64_t x) noexcept {
    constexpr uint64_t kNotFileA = 0xFEFEFEFEFEFEFEFEULL;
    constexpr uint64_t kNotFileH = 0x7F7F7F7F7F7F7F7FULL;
    const uint64_t h = x | ((x << 1) & kNotFileA) | ((x >> 1) & kNotFileH);
    return (h | (h << 8) | (h >> 8)) & ~x;
}

inline void pack_mobility_features(int c_mP, int c_mO, int c_potP, int c_potO,
                                   int c_fP, int c_fO, int c_P, int c_O,
                                   int c_mcP, int c_mcO, int c_corP, int c_corO,
                                   int c_xP, int c_xO, int c_cP, int c_cO,
                                   int c_cenP, int c_cenO, int c_shared,
                                   int8_t out[16]) noexcept {
    out[0]  = clamp_u7(c_mP * 4);
    out[1]  = clamp_u7(c_mO * 4);
    out[2]  = clamp_s8_sym((c_mP - c_mO) * 4);
    out[3]  = clamp_u7(c_potP * 3);
    out[4]  = clamp_u7(c_potO * 3);
    out[5]  = clamp_s8_sym((c_potP - c_potO) * 3);
    out[6]  = clamp_u7(c_fP * 3);
    out[7]  = clamp_u7(c_fO * 3);
    out[8]  = clamp_s8_sym((c_P - c_O) * 2);
    out[9]  = clamp_u7(c_mcP * 31);
    out[10] = clamp_u7(c_mcO * 31);
    out[11] = clamp_s8_sym((c_corP - c_corO) * 31);
    out[12] = clamp_s8_sym((c_xP - c_xO) * 31);
    out[13] = clamp_s8_sym((c_cP - c_cO) * 15);
    out[14] = clamp_s8_sym((c_cenP - c_cenO) * 8);
    out[15] = clamp_u7(c_shared * 4);
}

inline void extract_mobility_features_16_scalar(uint64_t P, uint64_t O, int8_t out[16]) noexcept {
    constexpr uint64_t kCornerMask   = 0x8100000000000081ULL;
    constexpr uint64_t kXSquareMask  = 0x0042000000004200ULL;
    constexpr uint64_t kCSquareMask  = 0x4281000000008142ULL;
    constexpr uint64_t kCenter16Mask = 0x00003C3C3C3C0000ULL;

    const uint64_t E    = ~(P | O);
    const uint64_t mP   = bb::scalar::get_moves(P, O);
    const uint64_t mO   = bb::scalar::get_moves(O, P);
    const uint64_t potP = dilate8(O) & E;
    const uint64_t potO = dilate8(P) & E;
    const uint64_t adjE = dilate8(E);

    pack_mobility_features(
        bb::scalar::popcount(mP), bb::scalar::popcount(mO),
        bb::scalar::popcount(potP), bb::scalar::popcount(potO),
        bb::scalar::popcount(P & adjE), bb::scalar::popcount(O & adjE),
        bb::scalar::popcount(P), bb::scalar::popcount(O),
        bb::scalar::popcount(mP & kCornerMask), bb::scalar::popcount(mO & kCornerMask),
        bb::scalar::popcount(P & kCornerMask), bb::scalar::popcount(O & kCornerMask),
        bb::scalar::popcount(P & kXSquareMask), bb::scalar::popcount(O & kXSquareMask),
        bb::scalar::popcount(P & kCSquareMask), bb::scalar::popcount(O & kCSquareMask),
        bb::scalar::popcount(P & kCenter16Mask), bb::scalar::popcount(O & kCenter16Mask),
        bb::scalar::popcount(mP & mO),
        out
    );
}

inline void extract_mobility_features_16_neon(uint64_t P, uint64_t O, int8_t out[16],
                                              uint64_t mP_known = ~0ULL) noexcept {
#if defined(__ARM_NEON) || defined(__aarch64__)
    constexpr uint64_t kCornerMask   = 0x8100000000000081ULL;
    constexpr uint64_t kXSquareMask  = 0x0042000000004200ULL;
    constexpr uint64_t kCSquareMask  = 0x4281000000008142ULL;
    constexpr uint64_t kCenter16Mask = 0x00003C3C3C3C0000ULL;

    const uint64_t E  = ~(P | O);
    const uint64_t mP = (mP_known != ~0ULL) ? mP_known : bb::neon::get_moves(P, O);
    const uint64_t mO = bb::neon::get_moves(O, P);

    // 128-bit NEON parallel 8-neighbor dilation for {O, P} simultaneously
    const uint64x2_t vNotFileA = vdupq_n_u64(0xFEFEFEFEFEFEFEFEULL);
    const uint64x2_t vNotFileH = vdupq_n_u64(0x7F7F7F7F7F7F7F7FULL);
    const uint64x2_t vOP       = {O, P};
    const uint64x2_t hOP       = vorrq_u64(
        vOP,
        vorrq_u64(vandq_u64(vshlq_n_u64(vOP, 1), vNotFileA),
                  vandq_u64(vshrq_n_u64(vOP, 1), vNotFileH))
    );
    const uint64x2_t dilOP = vbicq_u64(
        vorrq_u64(hOP, vorrq_u64(vshlq_n_u64(hOP, 8), vshrq_n_u64(hOP, 8))),
        vOP
    );
    const uint64x2_t vE    = vdupq_n_u64(E);
    const uint64x2_t vPot  = vandq_u64(dilOP, vE); // {potP, potO}
    const uint64_t   adjE  = dilate8(E);

    const uint64x2_t vM    = {mP, mO};
    const uint64x2_t vPO   = {P, O};
    const uint64x2_t vFr   = vandq_u64(vPO, vdupq_n_u64(adjE));

    const uint64x2_t vCorner = vdupq_n_u64(kCornerMask);
    const uint64x2_t vMC     = vandq_u64(vM,  vCorner);
    const uint64x2_t vCor    = vandq_u64(vPO, vCorner);
    const uint64x2_t vX      = vandq_u64(vPO, vdupq_n_u64(kXSquareMask));
    const uint64x2_t vC      = vandq_u64(vPO, vdupq_n_u64(kCSquareMask));
    const uint64x2_t vCen    = vandq_u64(vPO, vdupq_n_u64(kCenter16Mask));
    const uint64x2_t vSh     = {mP & mO, 0ULL};

    // 8x uint64_t -> uint8x8_t popcount in 7 NEON instructions (zero GPR transfer)
    auto pop8 = [](uint64x2_t b0, uint64x2_t b1,
                   uint64x2_t b2, uint64x2_t b3) noexcept -> uint8x8_t {
        const uint8x16_t c0  = vcntq_u8(vreinterpretq_u8_u64(b0));
        const uint8x16_t c1  = vcntq_u8(vreinterpretq_u8_u64(b1));
        const uint8x16_t c2  = vcntq_u8(vreinterpretq_u8_u64(b2));
        const uint8x16_t c3  = vcntq_u8(vreinterpretq_u8_u64(b3));
        const uint8x16_t p01 = vpaddq_u8(c0, c1);
        const uint8x16_t p23 = vpaddq_u8(c2, c3);
        const uint8x16_t q   = vpaddq_u8(p01, p23);
        return vget_low_u8(vpaddq_u8(q, q));
    };

    // t0 (16B): [0]=mP [1]=mO [2]=potP [3]=potO [4]=fP [5]=fO [6]=P [7]=O
    //           [8]=mcP [9]=mcO [10]=corP [11]=corO [12]=xP [13]=xO [14]=cP [15]=cO
    // t1 (16B): [16]=cenP [17]=cenO [18]=shared [19..31]=0
    const uint8x16_t t0 = vcombine_u8(pop8(vM, vPot, vFr, vPO),
                                      pop8(vMC, vCor, vX, vC));
    const uint8x8_t  p2 = pop8(vCen, vSh, vdupq_n_u64(0), vdupq_n_u64(0));
    const uint8x16_t t1 = vcombine_u8(p2, vdup_n_u8(0));
    const uint8x16x2_t tbl = {{t0, t1}};

    // Gather positive and negative terms for all 16 features via 2x vqtbl2q_u8 (index 31 = 0)
    const uint8x16_t idx_pos = {0, 1, 0, 2, 3, 2, 4, 5, 6, 8, 9, 10, 12, 14, 16, 18};
    const uint8x16_t idx_neg = {31, 31, 1, 31, 31, 3, 31, 31, 7, 31, 31, 11, 13, 15, 17, 31};
    const uint8x16_t vpos = vqtbl2q_u8(tbl, idx_pos);
    const uint8x16_t vneg = vqtbl2q_u8(tbl, idx_neg);

    const int16x8_t diff_lo = vsubq_s16(vreinterpretq_s16_u16(vmovl_u8(vget_low_u8(vpos))),
                                        vreinterpretq_s16_u16(vmovl_u8(vget_low_u8(vneg))));
    const int16x8_t diff_hi = vsubq_s16(vreinterpretq_s16_u16(vmovl_high_u8(vpos)),
                                        vreinterpretq_s16_u16(vmovl_high_u8(vneg)));

    const int16x8_t sc_lo = {4, 4, 4, 3, 3, 3, 3, 3};
    const int16x8_t sc_hi = {2, 31, 31, 31, 31, 15, 8, 4};

    const int16x8_t prod_lo = vmulq_s16(diff_lo, sc_lo);
    const int16x8_t prod_hi = vmulq_s16(diff_hi, sc_hi);

    // Saturating narrow to [-128, 127], then clamp -128 -> -127 (bit-exact with clamp_u7 / clamp_s8_sym)
    const int8x16_t packed = vmaxq_s8(
        vcombine_s8(vqmovn_s16(prod_lo), vqmovn_s16(prod_hi)),
        vdupq_n_s8(-127)
    );
    vst1q_s8(out, packed);
#else
    (void)mP_known;
    extract_mobility_features_16_scalar(P, O, out);
#endif
}

// -----------------------------------------------------------------------------
// Transposed-weight SDOT linear layer (vdotq_laneq_s32) + bit-exact scalar ref
// Layout: W_packed[out_blk][in_grp][4 * o + k], where
//   out_blk = out_idx >> 2, o = out_idx & 3
//   in_grp  = in_idx  >> 2, k = in_idx  & 3
// Require IN % 16 == 0 and OUT % 4 == 0.
// -----------------------------------------------------------------------------
inline constexpr size_t sdot_weight_offset(int in_dim, int out_idx, int in_idx) noexcept {
    const size_t out_blk = static_cast<size_t>(out_idx >> 2);
    const size_t o       = static_cast<size_t>(out_idx & 3);
    const size_t in_grp  = static_cast<size_t>(in_idx >> 2);
    const size_t k       = static_cast<size_t>(in_idx & 3);
    return ((out_blk * static_cast<size_t>(in_dim >> 2) + in_grp) << 4) + (o << 2) + k;
}

template <int IN, int OUT>
inline void sdot_linear_scalar(const int8_t* x, const int8_t* w_packed,
                               const int32_t* bias, int32_t* out) noexcept {
    static_assert(IN % 16 == 0 && OUT % 4 == 0, "SDOT dims must align to 16 in / 4 out");
    constexpr int kOutBlocks = OUT / 4;
    constexpr int kInGroups  = IN / 4;
    for (int ob = 0; ob < kOutBlocks; ++ob) {
        int32_t acc[4] = {
            bias[ob * 4 + 0],
            bias[ob * 4 + 1],
            bias[ob * 4 + 2],
            bias[ob * 4 + 3]
        };
        const int8_t* wp = w_packed + static_cast<size_t>(ob * kInGroups) * 16u;
        for (int ig = 0; ig < kInGroups; ++ig) {
            const int32_t x0 = x[ig * 4 + 0];
            const int32_t x1 = x[ig * 4 + 1];
            const int32_t x2 = x[ig * 4 + 2];
            const int32_t x3 = x[ig * 4 + 3];
            for (int o = 0; o < 4; ++o) {
                acc[o] += static_cast<int32_t>(wp[o * 4 + 0]) * x0
                        + static_cast<int32_t>(wp[o * 4 + 1]) * x1
                        + static_cast<int32_t>(wp[o * 4 + 2]) * x2
                        + static_cast<int32_t>(wp[o * 4 + 3]) * x3;
            }
            wp += 16;
        }
        for (int o = 0; o < 4; ++o) {
            out[ob * 4 + o] = acc[o];
        }
    }
}

template <int IN, int OUT>
inline void sdot_linear_neon(const int8_t* x, const int8_t* w_packed,
                             const int32_t* bias, int32_t* out) noexcept {
#if defined(__ARM_FEATURE_DOTPROD)
    static_assert(IN % 16 == 0 && OUT % 4 == 0, "SDOT dims must align to 16 in / 4 out");
    constexpr int kOutBlocks  = OUT / 4;
    constexpr int kInBlocks16 = IN / 16;
    constexpr int kInGroups   = IN / 4;

    int ob = 0;
    for (; ob + 3 < kOutBlocks; ob += 4) {
        int32x4_t acc0 = vld1q_s32(bias + (ob + 0) * 4);
        int32x4_t acc1 = vld1q_s32(bias + (ob + 1) * 4);
        int32x4_t acc2 = vld1q_s32(bias + (ob + 2) * 4);
        int32x4_t acc3 = vld1q_s32(bias + (ob + 3) * 4);
        const size_t stride = static_cast<size_t>(kInGroups) * 16u;
        const int8_t* wp0 = w_packed + static_cast<size_t>(ob + 0) * stride;
        const int8_t* wp1 = w_packed + static_cast<size_t>(ob + 1) * stride;
        const int8_t* wp2 = w_packed + static_cast<size_t>(ob + 2) * stride;
        const int8_t* wp3 = w_packed + static_cast<size_t>(ob + 3) * stride;
        for (int ib = 0; ib < kInBlocks16; ++ib) {
            const int8x16_t vx = vld1q_s8(x + ib * 16);
            acc0 = vdotq_laneq_s32(acc0, vld1q_s8(wp0 + 0),  vx, 0);
            acc0 = vdotq_laneq_s32(acc0, vld1q_s8(wp0 + 16), vx, 1);
            acc0 = vdotq_laneq_s32(acc0, vld1q_s8(wp0 + 32), vx, 2);
            acc0 = vdotq_laneq_s32(acc0, vld1q_s8(wp0 + 48), vx, 3);

            acc1 = vdotq_laneq_s32(acc1, vld1q_s8(wp1 + 0),  vx, 0);
            acc1 = vdotq_laneq_s32(acc1, vld1q_s8(wp1 + 16), vx, 1);
            acc1 = vdotq_laneq_s32(acc1, vld1q_s8(wp1 + 32), vx, 2);
            acc1 = vdotq_laneq_s32(acc1, vld1q_s8(wp1 + 48), vx, 3);

            acc2 = vdotq_laneq_s32(acc2, vld1q_s8(wp2 + 0),  vx, 0);
            acc2 = vdotq_laneq_s32(acc2, vld1q_s8(wp2 + 16), vx, 1);
            acc2 = vdotq_laneq_s32(acc2, vld1q_s8(wp2 + 32), vx, 2);
            acc2 = vdotq_laneq_s32(acc2, vld1q_s8(wp2 + 48), vx, 3);

            acc3 = vdotq_laneq_s32(acc3, vld1q_s8(wp3 + 0),  vx, 0);
            acc3 = vdotq_laneq_s32(acc3, vld1q_s8(wp3 + 16), vx, 1);
            acc3 = vdotq_laneq_s32(acc3, vld1q_s8(wp3 + 32), vx, 2);
            acc3 = vdotq_laneq_s32(acc3, vld1q_s8(wp3 + 48), vx, 3);

            wp0 += 64;
            wp1 += 64;
            wp2 += 64;
            wp3 += 64;
        }
        vst1q_s32(out + (ob + 0) * 4, acc0);
        vst1q_s32(out + (ob + 1) * 4, acc1);
        vst1q_s32(out + (ob + 2) * 4, acc2);
        vst1q_s32(out + (ob + 3) * 4, acc3);
    }
    for (; ob < kOutBlocks; ++ob) {
        int32x4_t acc = vld1q_s32(bias + ob * 4);
        const int8_t* wp = w_packed + static_cast<size_t>(ob * kInGroups) * 16u;
        for (int ib = 0; ib < kInBlocks16; ++ib) {
            const int8x16_t vx = vld1q_s8(x + ib * 16);
            acc = vdotq_laneq_s32(acc, vld1q_s8(wp + 0),  vx, 0);
            acc = vdotq_laneq_s32(acc, vld1q_s8(wp + 16), vx, 1);
            acc = vdotq_laneq_s32(acc, vld1q_s8(wp + 32), vx, 2);
            acc = vdotq_laneq_s32(acc, vld1q_s8(wp + 48), vx, 3);
            wp += 64;
        }
        vst1q_s32(out + ob * 4, acc);
    }
#else
    sdot_linear_scalar<IN, OUT>(x, w_packed, bias, out);
#endif
}

} // namespace p2c::eval
