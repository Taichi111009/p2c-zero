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

inline void extract_mobility_features_16_neon(uint64_t P, uint64_t O, int8_t out[16]) noexcept {
#if defined(__ARM_NEON) || defined(__aarch64__)
    constexpr uint64_t kCornerMask   = 0x8100000000000081ULL;
    constexpr uint64_t kXSquareMask  = 0x0042000000004200ULL;
    constexpr uint64_t kCSquareMask  = 0x4281000000008142ULL;
    constexpr uint64_t kCenter16Mask = 0x00003C3C3C3C0000ULL;

    const uint64_t E    = ~(P | O);
    const uint64_t mP   = bb::neon::get_moves(P, O);
    const uint64_t mO   = bb::neon::get_moves(O, P);
    const uint64_t potP = dilate8(O) & E;
    const uint64_t potO = dilate8(P) & E;
    const uint64_t adjE = dilate8(E);

    auto pop2 = [](uint64_t a, uint64_t b, int& ca, int& cb) noexcept {
        uint64x2_t v   = {a, b};
        uint8x16_t cnt = vcntq_u8(vreinterpretq_u8_u64(v));
        uint64x2_t sum = vpaddlq_u32(vpaddlq_u16(vpaddlq_u8(cnt)));
        ca = static_cast<int>(vgetq_lane_u64(sum, 0));
        cb = static_cast<int>(vgetq_lane_u64(sum, 1));
    };

    int c_mP, c_mO, c_potP, c_potO, c_fP, c_fO, c_P, c_O;
    int c_mcP, c_mcO, c_corP, c_corO, c_xP, c_xO, c_cP, c_cO;
    int c_cenP, c_cenO;
    pop2(mP, mO, c_mP, c_mO);
    pop2(potP, potO, c_potP, c_potO);
    pop2(P & adjE, O & adjE, c_fP, c_fO);
    pop2(P, O, c_P, c_O);
    pop2(mP & kCornerMask, mO & kCornerMask, c_mcP, c_mcO);
    pop2(P & kCornerMask, O & kCornerMask, c_corP, c_corO);
    pop2(P & kXSquareMask, O & kXSquareMask, c_xP, c_xO);
    pop2(P & kCSquareMask, O & kCSquareMask, c_cP, c_cO);
    pop2(P & kCenter16Mask, O & kCenter16Mask, c_cenP, c_cenO);
    const int c_shared = bb::neon::popcount(mP & mO);

    pack_mobility_features(
        c_mP, c_mO, c_potP, c_potO, c_fP, c_fO, c_P, c_O,
        c_mcP, c_mcO, c_corP, c_corO, c_xP, c_xO, c_cP, c_cO,
        c_cenP, c_cenO, c_shared, out
    );
#else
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

    for (int ob = 0; ob < kOutBlocks; ++ob) {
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
