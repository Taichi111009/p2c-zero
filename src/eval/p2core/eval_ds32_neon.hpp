// Responsibility: ARM64 NEON linear, global-feature, FM16, DS16, and DS32 evaluation kernels.
// Included inside class P2CoreEvalBase; complete #if/#endif-balanced member functions only.

#if defined(__ARM_NEON) || defined(__aarch64__)
    inline void compute_d1_regs(const PreInvertedState& st, int sq, uint64_t flipped,
                                uint16x8_t v[kNumNeonRegs], uint8_t& out_nf) const noexcept {
        const auto& tbl = active_tables();
        const uintptr_t tbl_base = reinterpret_cast<uintptr_t>(tbl.delta_pow3.data());
        const uintptr_t tbl_x2_base = reinterpret_cast<uintptr_t>(tbl.delta_pow3_x2.data());
        constexpr uintptr_t kRowBytes = sizeof(tbl.delta_pow3[0]);
        const uint16_t* dp_sq = reinterpret_cast<const uint16_t*>(tbl_base + static_cast<uintptr_t>(sq) * kRowBytes);
        const uint64_t f0 = ctz_or_64(flipped);
        const uint64_t f1_mask = flipped & (flipped - 1ULL);
        const uint64_t f1 = ctz_or_64(f1_mask);
        uint64_t f2_mask = f1_mask & (f1_mask - 1ULL);
        const uint16_t* dp2_0 = reinterpret_cast<const uint16_t*>(tbl_x2_base + static_cast<uintptr_t>(f0) * kRowBytes);
        const uint16_t* dp2_1 = reinterpret_cast<const uint16_t*>(tbl_x2_base + static_cast<uintptr_t>(f1) * kRowBytes);
        for (int k = 0; k < kNumNeonRegs; ++k) {
            const int off = k * 8;
            const uint16x8_t sum_f = vaddq_u16(vld1q_u16(dp2_0 + off), vld1q_u16(dp2_1 + off));
            v[k] = vaddq_u16(vaddq_u16(vld1q_u16(st.base + off), vld1q_u16(dp_sq + off)), sum_f);
        }
        out_nf = static_cast<uint8_t>((flipped != 0ULL) + (f1_mask != 0ULL));
        if (__builtin_expect(f2_mask != 0ULL, 0)) {
            out_nf = static_cast<uint8_t>(2 + __builtin_popcountll(f2_mask));
            do {
                const int fsq = __builtin_ctzll(f2_mask);
                f2_mask &= (f2_mask - 1ULL);
                const uint16_t* dp2 = reinterpret_cast<const uint16_t*>(tbl_x2_base + static_cast<uintptr_t>(fsq) * kRowBytes);
                for (int k = 0; k < kNumNeonRegs; ++k) {
                    v[k] = vaddq_u16(v[k], vld1q_u16(dp2 + k * 8));
                }
            } while (f2_mask);
        }
    }

    inline void compute_d2_to_d1_regs(const PreInvertedState& e2, int sq, uint64_t flipped,
                                      uint16x8_t v[kNumNeonRegs], uint8_t& out_nf) const noexcept {
        const auto& tbl = active_tables();
        const uintptr_t tbl_base = reinterpret_cast<uintptr_t>(tbl.delta_pow3.data());
        const uintptr_t tbl_x2_base = reinterpret_cast<uintptr_t>(tbl.delta_pow3_x2.data());
        constexpr uintptr_t kRowBytes = sizeof(tbl.delta_pow3[0]);
        const uint16_t* dp_sq = reinterpret_cast<const uint16_t*>(tbl_base + static_cast<uintptr_t>(sq) * kRowBytes);
        const uint64_t f0 = ctz_or_64(flipped);
        const uint64_t f1_mask = flipped & (flipped - 1ULL);
        const uint64_t f1 = ctz_or_64(f1_mask);
        uint64_t f2_mask = f1_mask & (f1_mask - 1ULL);
        const uint16_t* dp2_0 = reinterpret_cast<const uint16_t*>(tbl_x2_base + static_cast<uintptr_t>(f0) * kRowBytes);
        const uint16_t* dp2_1 = reinterpret_cast<const uint16_t*>(tbl_x2_base + static_cast<uintptr_t>(f1) * kRowBytes);
        for (int k = 0; k < kNumNeonRegs; ++k) {
            const int off = k * 8;
            const uint16x8_t sum_f = vaddq_u16(vld1q_u16(dp2_0 + off), vld1q_u16(dp2_1 + off));
            v[k] = vsubq_u16(vsubq_u16(vld1q_u16(e2.base + off), vld1q_u16(dp_sq + off)), sum_f);
        }
        out_nf = static_cast<uint8_t>((flipped != 0ULL) + (f1_mask != 0ULL));
        if (__builtin_expect(f2_mask != 0ULL, 0)) {
            out_nf = static_cast<uint8_t>(2 + __builtin_popcountll(f2_mask));
            do {
                const int fsq = __builtin_ctzll(f2_mask);
                f2_mask &= (f2_mask - 1ULL);
                const uint16_t* dp2 = reinterpret_cast<const uint16_t*>(tbl_x2_base + static_cast<uintptr_t>(fsq) * kRowBytes);
                for (int k = 0; k < kNumNeonRegs; ++k) {
                    v[k] = vsubq_u16(v[k], vld1q_u16(dp2 + k * 8));
                }
            } while (f2_mask);
        }
    }

    __attribute__((always_inline)) static inline int32_t sum4_same_type(const int16_t* base, uint64_t q) noexcept {
        return static_cast<int32_t>(base[static_cast<uint16_t>(q)])
             + static_cast<int32_t>(base[static_cast<uint16_t>(q >> 16)])
             + static_cast<int32_t>(base[static_cast<uint16_t>(q >> 32)])
             + static_cast<int32_t>(base[static_cast<uint16_t>(q >> 48)]);
    }

    __attribute__((always_inline)) static inline int32_t sum4_same_type_i8(const int8_t* base, uint64_t q) noexcept {
        return static_cast<int32_t>(base[static_cast<uint16_t>(q)])
             + static_cast<int32_t>(base[static_cast<uint16_t>(q >> 16)])
             + static_cast<int32_t>(base[static_cast<uint16_t>(q >> 32)])
             + static_cast<int32_t>(base[static_cast<uint16_t>(q >> 48)]);
    }
    __attribute__((always_inline)) static inline int32_t sum4_canon_lr5_i8(const int8_t* base, uint64_t q) noexcept {
        return static_cast<int32_t>(base[canon_lr5(static_cast<uint16_t>(q))])
             + static_cast<int32_t>(base[canon_lr5(static_cast<uint16_t>(q >> 16))])
             + static_cast<int32_t>(base[canon_lr5(static_cast<uint16_t>(q >> 32))])
             + static_cast<int32_t>(base[canon_lr5(static_cast<uint16_t>(q >> 48))]);
    }
    __attribute__((always_inline)) static inline int32_t sum4_canon_f4lr3_i8(const int8_t* base, uint64_t q) noexcept {
        return static_cast<int32_t>(base[canon_f4lr3(static_cast<uint16_t>(q))])
             + static_cast<int32_t>(base[canon_f4lr3(static_cast<uint16_t>(q >> 16))])
             + static_cast<int32_t>(base[canon_f4lr3(static_cast<uint16_t>(q >> 32))])
             + static_cast<int32_t>(base[canon_f4lr3(static_cast<uint16_t>(q >> 48))]);
    }
    __attribute__((always_inline)) static inline int32_t sum4_canon_f2lr4_i8(const int8_t* base, uint64_t q) noexcept {
        return static_cast<int32_t>(base[canon_f2lr4(static_cast<uint16_t>(q))])
             + static_cast<int32_t>(base[canon_f2lr4(static_cast<uint16_t>(q >> 16))])
             + static_cast<int32_t>(base[canon_f2lr4(static_cast<uint16_t>(q >> 32))])
             + static_cast<int32_t>(base[canon_f2lr4(static_cast<uint16_t>(q >> 48))]);
    }

    static inline uint32_t sum4_same_type_u8(const uint8_t* base, uint64_t q) noexcept {
        return static_cast<uint32_t>(base[static_cast<uint16_t>(q)])
             + static_cast<uint32_t>(base[static_cast<uint16_t>(q >> 16)])
             + static_cast<uint32_t>(base[static_cast<uint16_t>(q >> 32)])
             + static_cast<uint32_t>(base[static_cast<uint16_t>(q >> 48)]);
    }

    static inline int32_t sum4_split22(const int16_t* b0, const int16_t* b1, uint64_t q) noexcept {
        return static_cast<int32_t>(b0[static_cast<uint16_t>(q)])
             + static_cast<int32_t>(b0[static_cast<uint16_t>(q >> 16)])
             + static_cast<int32_t>(b1[static_cast<uint16_t>(q >> 32)])
             + static_cast<int32_t>(b1[static_cast<uint16_t>(q >> 48)]);
    }

    template <typename TabT>
    static inline int32_t eval_nl_head_neon(const TabT& tab, int32x4_t vg0, int32x4_t vg1) noexcept {
        const int32x4_t vmin = vdupq_n_s32(-255);
        const int32x4_t vmax = vdupq_n_s32(255);
        const int32x4_t x0 = vminq_s32(vmaxq_s32(vrshrq_n_s32(vg0, 7), vmin), vmax);
        const int32x4_t x1 = vminq_s32(vmaxq_s32(vrshrq_n_s32(vg1, 7), vmin), vmax);
        const int16x8_t vx = vcombine_s16(vqmovn_s32(x0), vqmovn_s32(x1));
        int32_t nl_q3 = 0;
        for (int j = 0; j < kNlHidden; ++j) {
            const int16x8_t vw = vld1q_s16(tab.nl_w1[j]);
            int32x4_t prod = vmull_s16(vget_low_s16(vw), vget_low_s16(vx));
            prod           = vmlal_high_s16(prod, vw, vx);
            const int32_t z = tab.nl_b1[j] + vaddvq_s32(prod);
            const int32_t a = std::clamp<int32_t>(asr32<8>(z), 0, 127);
            const int32_t s = (a * a) >> 3;
            nl_q3 += static_cast<int32_t>(tab.nl_w2[j]) * s;
        }
        return asr32<4>(nl_q3 + 8);
    }

    __attribute__((always_inline)) static inline int32_t v3_linear_q3_from_regs_8(
        const StageTableV3& tab,
        uint16x8_t v0, uint16x8_t v1, uint16x8_t v2, uint16x8_t v3,
        uint16x8_t v4, uint16x8_t v5, uint16x8_t v6, uint16x8_t v7,
        uint8_t disc_p,
        const StageMetaV3* meta = nullptr) noexcept {
        constexpr uintptr_t kS  = 59049u;
        constexpr uintptr_t k2S = 2u * kS;
        const int8_t*  p0  = tab.w_i8;
        const int8_t*  p1  = p0 + kS;
        const int16_t* w16 = tab.w_i16;

        auto pin_pair = [](uint64_t& a, uint64_t& b) noexcept {
#if defined(__aarch64__)
            __asm__("" : "+r"(a), "+r"(b));
#else
            (void)a; (void)b;
#endif
        };

        uint64_t ql = vgetq_lane_u64(vreinterpretq_u64_u16(v0), 0);
        uint64_t qh = vgetq_lane_u64(vreinterpretq_u64_u16(v0), 1);
        pin_pair(ql, qh);
        int32_t sum_a = sum4_same_type_i8(p0, ql) + sum4_same_type_i8(p1, qh);
        p0 += k2S; p1 += k2S; // T2, T3

        ql = vgetq_lane_u64(vreinterpretq_u64_u16(v1), 0);
        qh = vgetq_lane_u64(vreinterpretq_u64_u16(v1), 1);
        pin_pair(ql, qh);
        int32_t sum_b = sum4_same_type_i8(p0, ql);
        sum_a        += sum4_same_type_i8(p1, qh);
        p0 += k2S; p1 += k2S; // T4, T5

        ql = vgetq_lane_u64(vreinterpretq_u64_u16(v2), 0);
        qh = vgetq_lane_u64(vreinterpretq_u64_u16(v2), 1);
        pin_pair(ql, qh);
        sum_a += sum4_same_type_i8(p0, ql) + sum4_same_type_i8(p0, qh);
        p0 += k2S; // T6

        ql = vgetq_lane_u64(vreinterpretq_u64_u16(v3), 0);
        qh = vgetq_lane_u64(vreinterpretq_u64_u16(v3), 1);
        pin_pair(ql, qh);
        sum_b        += sum4_same_type_i8(p1, ql);
        int32_t sum_c = sum4_same_type_i8(p0, qh);
        p0 += k2S; p1 += k2S; // T8, T7

        ql = vgetq_lane_u64(vreinterpretq_u64_u16(v4), 0);
        qh = vgetq_lane_u64(vreinterpretq_u64_u16(v4), 1);
        pin_pair(ql, qh);
        sum_c += sum4_same_type_i8(p1, ql) + sum4_same_type_i8(p0, qh);
        p0 += k2S; p1 += k2S; // T10 (10*kS), T9 (9*kS)

        ql = vgetq_lane_u64(vreinterpretq_u64_u16(v5), 0);
        qh = vgetq_lane_u64(vreinterpretq_u64_u16(v5), 1);
        pin_pair(ql, qh);
        sum_c += sum4_same_type_i8(p1, ql);
        sum_c += static_cast<int32_t>(p0[static_cast<uint16_t>(qh)])
               + static_cast<int32_t>(p0[static_cast<uint16_t>(qh >> 16)]);
        p1 += k2S; // T14 (11*kS)
        p0 += k2S; // T15 (12*kS)

        uint64_t q7_0 = vgetq_lane_u64(vreinterpretq_u64_u16(v7), 0);
        uint64_t q7_1 = vgetq_lane_u64(vreinterpretq_u64_u16(v7), 1);
        pin_pair(q7_0, q7_1);
        sum_a += sum4_same_type_i8(p1, q7_0);
        sum_c += sum4_same_type_i8(p0, q7_1);

        uint64_t q6_0 = vgetq_lane_u64(vreinterpretq_u64_u16(v6), 0);
        uint64_t q6_1 = vgetq_lane_u64(vreinterpretq_u64_u16(v6), 1);
        pin_pair(q6_0, q6_1);
        const int32_t sum_i16 =
              static_cast<int32_t>(w16[kV3I16Off[11] + static_cast<uint16_t>(qh >> 32)])
            + static_cast<int32_t>(w16[kV3I16Off[11] + static_cast<uint16_t>(qh >> 48)])
            + sum4_same_type(w16 + kV3I16Off[12], q6_0)
            + sum4_same_type(w16 + kV3I16Off[13], q6_1);

        if (meta != nullptr) {
            return meta->linear_bias + sum_i16
                 + static_cast<int32_t>(static_cast<uint32_t>(sum_a) << meta->stage_shift_a)
                 + static_cast<int32_t>(static_cast<uint32_t>(sum_b) << meta->stage_shift_b)
                 + static_cast<int32_t>(static_cast<uint32_t>(sum_c) << meta->stage_shift_c)
                 + static_cast<int32_t>(meta->surplus[disc_p]);
        }
        return tab.linear_bias + sum_i16
             + static_cast<int32_t>(static_cast<uint32_t>(sum_a) << tab.stage_shift_a)
             + static_cast<int32_t>(static_cast<uint32_t>(sum_b) << tab.stage_shift_b)
             + static_cast<int32_t>(static_cast<uint32_t>(sum_c) << tab.stage_shift_c)
             + static_cast<int32_t>(tab.surplus[disc_p]);
    }

    template <typename TabT>
    static inline int32_t v3_linear_q3_from_regs(const TabT& tab,
                                                 const uint16x8_t v[kNumNeonRegs],
                                                 uint8_t disc_p,
                                                 const StageMetaV3* meta = nullptr) noexcept {
        (void)meta;
        const int8_t*  w8  = tab.w_i8;
        const int16_t* w16 = tab.w_i16;
        const uint64x2_t q0 = vreinterpretq_u64_u16(v[0]);
        const uint64x2_t q1 = vreinterpretq_u64_u16(v[1]);
        const uint64x2_t q2 = vreinterpretq_u64_u16(v[2]);
        const uint64x2_t q3 = vreinterpretq_u64_u16(v[3]);
        const uint64x2_t q4 = vreinterpretq_u64_u16(v[4]);

        if constexpr (PatternVer == 4) {
            // Group A: T0 (4), T1 (4), T2 (8) -> 16 insts
            const int32_t sum_i8_a =
                  sum4_same_type_i8(w8 + kV3I8Off[0], vgetq_lane_u64(q0, 0))
                + sum4_same_type_i8(w8 + kV3I8Off[1], vgetq_lane_u64(q0, 1))
                + sum4_same_type_i8(w8 + kV3I8Off[2], vgetq_lane_u64(q1, 0))
                + sum4_same_type_i8(w8 + kV3I8Off[2], vgetq_lane_u64(q1, 1));
            // Group B: T3 (4)
            const int32_t sum_i8_b = sum4_same_type_i8(w8 + kV3I8Off[3], vgetq_lane_u64(q2, 0));
            // Group C: T4 (4)
            const int32_t sum_i8_c = sum4_same_type_i8(w8 + kV3I8Off[4], vgetq_lane_u64(q2, 1));
            // int16: T5 (4), T6 (4), T7 (2), T8 (2), T9 (4) -> 16 insts
            const uint64_t q4_lo = vgetq_lane_u64(q4, 0);
            const int32_t sum_i16 =
                  sum4_same_type(w16 + kV3I16Off[5], vgetq_lane_u64(q3, 0))
                + sum4_same_type(w16 + kV3I16Off[6], vgetq_lane_u64(q3, 1))
                + sum4_split22(w16 + kV3I16Off[7], w16 + kV3I16Off[8], q4_lo)
                + sum4_same_type(w16 + kV3I16Off[9], vgetq_lane_u64(q4, 1));
            return tab.linear_bias + sum_i16
                 + static_cast<int32_t>(static_cast<uint32_t>(sum_i8_a) << tab.stage_shift_a)
                 + static_cast<int32_t>(static_cast<uint32_t>(sum_i8_b) << tab.stage_shift_b)
                 + static_cast<int32_t>(static_cast<uint32_t>(sum_i8_c) << tab.stage_shift_c)
                 + static_cast<int32_t>(tab.surplus[disc_p]);
        } else {
            const uint64x2_t q5 = vreinterpretq_u64_u16(v[5]);
            const uint64x2_t q6 = vreinterpretq_u64_u16(v[6]);
            const uint64x2_t q7 = vreinterpretq_u64_u16(v[7]);

            const uint64_t q5_hi = vgetq_lane_u64(q5, 1);
            int32_t sum_i8_a = 0, s16_0 = 0, s16_1 = 0, s16_2 = 0, s16_3 = 0;
            if constexpr (CanonD4) {
                const int32_t s8_0 = sum4_canon_lr5_i8(w8 + kV3CanonI8Off[0],   vgetq_lane_u64(q0, 0))
                                   + sum4_canon_lr5_i8(w8 + kV3CanonI8Off[1],   vgetq_lane_u64(q0, 1));
                const int32_t s8_1 = sum4_canon_f4lr3_i8(w8 + kV3CanonI8Off[3], vgetq_lane_u64(q1, 1))
                                   + sum4_canon_lr5_i8(w8 + kV3CanonI8Off[14],  vgetq_lane_u64(q7, 0));
                const int32_t s8_2 = sum4_same_type_i8(w8 + kV3CanonI8Off[4],   vgetq_lane_u64(q2, 0))
                                   + sum4_same_type_i8(w8 + kV3CanonI8Off[4],   vgetq_lane_u64(q2, 1));
                sum_i8_a = s8_0 + s8_1 + s8_2;
                s16_0 = sum4_canon_f4lr3_i8(w8 + kV3CanonI8Off[2], vgetq_lane_u64(q1, 0))
                      + sum4_canon_f2lr4_i8(w8 + kV3CanonI8Off[5], vgetq_lane_u64(q3, 0));
                s16_1 = sum4_canon_f4lr3_i8(w8 + kV3CanonI8Off[6], vgetq_lane_u64(q3, 1))
                      + sum4_canon_lr5_i8(w8 + kV3CanonI8Off[7],   vgetq_lane_u64(q4, 0));
                s16_2 = sum4_canon_lr5_i8(w8 + kV3CanonI8Off[8],   vgetq_lane_u64(q4, 1))
                      + sum4_canon_lr5_i8(w8 + kV3CanonI8Off[9],   vgetq_lane_u64(q5, 0));
                s16_3 = sum4_canon_lr5_i8(w8 + kV3CanonI8Off[15],  vgetq_lane_u64(q7, 1))
                      + static_cast<int32_t>(w8[kV3CanonI8Off[10] + canon_lr5(static_cast<uint16_t>(q5_hi))])
                      + static_cast<int32_t>(w8[kV3CanonI8Off[10] + canon_lr5(static_cast<uint16_t>(q5_hi >> 16))]);
            } else {
                // Group A types: 0, 1, 3, 4 (8 insts), 14 -> shift << tab.stage_shift_a to Q3
                if constexpr (PatternVer == 3) {
                    return v3_linear_q3_from_regs_8(tab,
                        v[0], v[1], v[2], v[3], v[4], v[5], v[6], v[7], disc_p, meta);
                }
                const int32_t s8_0 = sum4_same_type_i8(w8 + kV3I8Off[0],  vgetq_lane_u64(q0, 0))
                                   + sum4_same_type_i8(w8 + kV3I8Off[1],  vgetq_lane_u64(q0, 1));
                const int32_t s8_1 = sum4_same_type_i8(w8 + kV3I8Off[3],  vgetq_lane_u64(q1, 1))
                                   + sum4_same_type_i8(w8 + kV3I8Off[14], vgetq_lane_u64(q7, 0));
                const int32_t s8_2 = sum4_same_type_i8(w8 + kV3I8Off[4],  vgetq_lane_u64(q2, 0))
                                   + sum4_same_type_i8(w8 + kV3I8Off[4],  vgetq_lane_u64(q2, 1));
                sum_i8_a = s8_0 + s8_1 + s8_2;

                // Group B types: 2, 5 -> shift << tab.stage_shift_b to Q3
                // Group C types: 6, 7, 8, 9, 10 (2 insts), 15 -> shift << tab.stage_shift_c to Q3
                s16_0 = sum4_same_type_i8(w8 + kV3I8Off[2],  vgetq_lane_u64(q1, 0))
                      + sum4_same_type_i8(w8 + kV3I8Off[5],  vgetq_lane_u64(q3, 0));
                s16_1 = sum4_same_type_i8(w8 + kV3I8Off[6],  vgetq_lane_u64(q3, 1))
                      + sum4_same_type_i8(w8 + kV3I8Off[7],  vgetq_lane_u64(q4, 0));
                s16_2 = sum4_same_type_i8(w8 + kV3I8Off[8],  vgetq_lane_u64(q4, 1))
                      + sum4_same_type_i8(w8 + kV3I8Off[9],  vgetq_lane_u64(q5, 0));
                s16_3 = sum4_same_type_i8(w8 + kV3I8Off[15], vgetq_lane_u64(q7, 1))
                      + static_cast<int32_t>(w8[kV3I8Off[10] + static_cast<uint16_t>(q5_hi)])
                      + static_cast<int32_t>(w8[kV3I8Off[10] + static_cast<uint16_t>(q5_hi >> 16)]);
            }
            const int32_t sum_i8_b = s16_0;
            const int32_t sum_i8_c = s16_1 + s16_2 + s16_3;

            // Scale 1024/disc (int16) types: 11 (2 insts), 12 (4 insts), 13 (4 insts)
            const int32_t sum_i16 =
                  static_cast<int32_t>(w16[kV3I16Off[11] + static_cast<uint16_t>(q5_hi >> 32)])
                + static_cast<int32_t>(w16[kV3I16Off[11] + static_cast<uint16_t>(q5_hi >> 48)])
                + sum4_same_type(w16 + kV3I16Off[12], vgetq_lane_u64(q6, 0))
                + sum4_same_type(w16 + kV3I16Off[13], vgetq_lane_u64(q6, 1));

            return tab.linear_bias + sum_i16
                 + static_cast<int32_t>(static_cast<uint32_t>(sum_i8_a) << tab.stage_shift_a)
                 + static_cast<int32_t>(static_cast<uint32_t>(sum_i8_b) << tab.stage_shift_b)
                 + static_cast<int32_t>(static_cast<uint32_t>(sum_i8_c) << tab.stage_shift_c)
                 + static_cast<int32_t>(tab.surplus[disc_p]);
        }
    }

    static inline int32_t v3_linear_and_qb_q3_from_regs(const StageTableV3& tab,
                                                         const uint16x8_t v[kNumNeonRegs],
                                                         uint8_t pmask,
                                                         uint8_t disc_p,
                                                         uint8_t disc_o) noexcept {
        const int8_t*  w8  = tab.w_i8;
        const int16_t* w16 = tab.w_i16;
        const uint64_t q0_lo = vgetq_lane_u64(vreinterpretq_u64_u16(v[0]), 0);
        const uint64_t q0_hi = vgetq_lane_u64(vreinterpretq_u64_u16(v[0]), 1);
        const uint64_t q1_lo = vgetq_lane_u64(vreinterpretq_u64_u16(v[1]), 0);
        const uint64_t q1_hi = vgetq_lane_u64(vreinterpretq_u64_u16(v[1]), 1);
        const uint64_t q2_lo = vgetq_lane_u64(vreinterpretq_u64_u16(v[2]), 0);
        const uint64_t q2_hi = vgetq_lane_u64(vreinterpretq_u64_u16(v[2]), 1);
        const uint64_t q3_lo = vgetq_lane_u64(vreinterpretq_u64_u16(v[3]), 0);
        const uint64_t q3_hi = vgetq_lane_u64(vreinterpretq_u64_u16(v[3]), 1);
        const uint64_t q4_lo = vgetq_lane_u64(vreinterpretq_u64_u16(v[4]), 0);
        const uint64_t q4_hi = vgetq_lane_u64(vreinterpretq_u64_u16(v[4]), 1);
        const uint64_t q5_lo = vgetq_lane_u64(vreinterpretq_u64_u16(v[5]), 0);
        const uint64_t q5_hi = vgetq_lane_u64(vreinterpretq_u64_u16(v[5]), 1);
        const uint64_t q6_lo = vgetq_lane_u64(vreinterpretq_u64_u16(v[6]), 0);
        const uint64_t q6_hi = vgetq_lane_u64(vreinterpretq_u64_u16(v[6]), 1);
        const uint64_t q7_lo = vgetq_lane_u64(vreinterpretq_u64_u16(v[7]), 0);
        const uint64_t q7_hi = vgetq_lane_u64(vreinterpretq_u64_u16(v[7]), 1);

        const int32_t e_side_i8[4] = {
            static_cast<int32_t>(w8[kV3I8Off[0] + static_cast<uint16_t>(q0_lo)])
          + static_cast<int32_t>(w8[kV3I8Off[1] + static_cast<uint16_t>(q0_hi)])
          + static_cast<int32_t>(w8[kV3I8Off[14] + static_cast<uint16_t>(q7_lo)]),
            static_cast<int32_t>(w8[kV3I8Off[0] + static_cast<uint16_t>(q0_lo >> 16)])
          + static_cast<int32_t>(w8[kV3I8Off[1] + static_cast<uint16_t>(q0_hi >> 16)])
          + static_cast<int32_t>(w8[kV3I8Off[14] + static_cast<uint16_t>(q7_lo >> 16)]),
            static_cast<int32_t>(w8[kV3I8Off[0] + static_cast<uint16_t>(q0_lo >> 32)])
          + static_cast<int32_t>(w8[kV3I8Off[1] + static_cast<uint16_t>(q0_hi >> 32)])
          + static_cast<int32_t>(w8[kV3I8Off[14] + static_cast<uint16_t>(q7_lo >> 32)]),
            static_cast<int32_t>(w8[kV3I8Off[0] + static_cast<uint16_t>(q0_lo >> 48)])
          + static_cast<int32_t>(w8[kV3I8Off[1] + static_cast<uint16_t>(q0_hi >> 48)])
          + static_cast<int32_t>(w8[kV3I8Off[14] + static_cast<uint16_t>(q7_lo >> 48)])
        };

        const int32_t t3[4] = {
            static_cast<int32_t>(w8[kV3I8Off[3] + static_cast<uint16_t>(q1_hi)]),
            static_cast<int32_t>(w8[kV3I8Off[3] + static_cast<uint16_t>(q1_hi >> 16)]),
            static_cast<int32_t>(w8[kV3I8Off[3] + static_cast<uint16_t>(q1_hi >> 32)]),
            static_cast<int32_t>(w8[kV3I8Off[3] + static_cast<uint16_t>(q1_hi >> 48)])
        };
        const int32_t t4a[4] = {
            static_cast<int32_t>(w8[kV3I8Off[4] + static_cast<uint16_t>(q2_lo)]),
            static_cast<int32_t>(w8[kV3I8Off[4] + static_cast<uint16_t>(q2_lo >> 16)]),
            static_cast<int32_t>(w8[kV3I8Off[4] + static_cast<uint16_t>(q2_lo >> 32)]),
            static_cast<int32_t>(w8[kV3I8Off[4] + static_cast<uint16_t>(q2_lo >> 48)])
        };
        const int32_t t4b[4] = {
            static_cast<int32_t>(w8[kV3I8Off[4] + static_cast<uint16_t>(q2_hi)]),
            static_cast<int32_t>(w8[kV3I8Off[4] + static_cast<uint16_t>(q2_hi >> 16)]),
            static_cast<int32_t>(w8[kV3I8Off[4] + static_cast<uint16_t>(q2_hi >> 32)]),
            static_cast<int32_t>(w8[kV3I8Off[4] + static_cast<uint16_t>(q2_hi >> 48)])
        };
        const int32_t c8_i8[4] = {
            t3[0] + t4a[0] + t4b[3],
            t3[1] + t4a[1] + t4b[0],
            t3[2] + t4a[2] + t4b[1],
            t3[3] + t4a[3] + t4b[2]
        };
        const int32_t sum_i8_a =
            (e_side_i8[0] + e_side_i8[1] + e_side_i8[2] + e_side_i8[3]) +
            (c8_i8[0] + c8_i8[1] + c8_i8[2] + c8_i8[3]);

        const int32_t c16_i8[4] = {
            static_cast<int32_t>(w8[kV3I8Off[2] + static_cast<uint16_t>(q1_lo)])
          + static_cast<int32_t>(w8[kV3I8Off[5] + static_cast<uint16_t>(q3_lo)]),
            static_cast<int32_t>(w8[kV3I8Off[2] + static_cast<uint16_t>(q1_lo >> 16)])
          + static_cast<int32_t>(w8[kV3I8Off[5] + static_cast<uint16_t>(q3_lo >> 16)]),
            static_cast<int32_t>(w8[kV3I8Off[2] + static_cast<uint16_t>(q1_lo >> 32)])
          + static_cast<int32_t>(w8[kV3I8Off[5] + static_cast<uint16_t>(q3_lo >> 32)]),
            static_cast<int32_t>(w8[kV3I8Off[2] + static_cast<uint16_t>(q1_lo >> 48)])
          + static_cast<int32_t>(w8[kV3I8Off[5] + static_cast<uint16_t>(q3_lo >> 48)])
        };
        const int32_t sum_i8_b = c16_i8[0] + c16_i8[1] + c16_i8[2] + c16_i8[3];

        const int32_t in_i8[4] = {
            static_cast<int32_t>(w8[kV3I8Off[6] + static_cast<uint16_t>(q3_hi)]),
            static_cast<int32_t>(w8[kV3I8Off[6] + static_cast<uint16_t>(q3_hi >> 16)]),
            static_cast<int32_t>(w8[kV3I8Off[6] + static_cast<uint16_t>(q3_hi >> 32)]),
            static_cast<int32_t>(w8[kV3I8Off[6] + static_cast<uint16_t>(q3_hi >> 48)])
        };
        const int32_t sum_i8_c =
            (in_i8[0] + in_i8[1] + in_i8[2] + in_i8[3])
          + sum4_same_type_i8(w8 + kV3I8Off[7],  q4_lo)
          + sum4_same_type_i8(w8 + kV3I8Off[8],  q4_hi)
          + sum4_same_type_i8(w8 + kV3I8Off[9],  q5_lo)
          + sum4_same_type_i8(w8 + kV3I8Off[15], q7_hi)
          + static_cast<int32_t>(w8[kV3I8Off[10] + static_cast<uint16_t>(q5_hi)])
          + static_cast<int32_t>(w8[kV3I8Off[10] + static_cast<uint16_t>(q5_hi >> 16)]);

        const int32_t t12_0 = static_cast<int32_t>(w16[kV3I16Off[12] + static_cast<uint16_t>(q6_lo)]);
        const int32_t t12_1 = static_cast<int32_t>(w16[kV3I16Off[12] + static_cast<uint16_t>(q6_lo >> 16)]);
        const int32_t t12_2 = static_cast<int32_t>(w16[kV3I16Off[12] + static_cast<uint16_t>(q6_lo >> 32)]);
        const int32_t t12_3 = static_cast<int32_t>(w16[kV3I16Off[12] + static_cast<uint16_t>(q6_lo >> 48)]);
        const int32_t d7_main_i16 = t12_0 + t12_2;
        const int32_t d7_anti_i16 = t12_1 + t12_3;
        const int32_t sum_i16 =
              static_cast<int32_t>(w16[kV3I16Off[11] + static_cast<uint16_t>(q5_hi >> 32)])
            + static_cast<int32_t>(w16[kV3I16Off[11] + static_cast<uint16_t>(q5_hi >> 48)])
            + (d7_main_i16 + d7_anti_i16)
            + sum4_same_type(w16 + kV3I16Off[13], q6_hi);

        const int32_t lin_q3 = tab.linear_bias + sum_i16
            + static_cast<int32_t>(static_cast<uint32_t>(sum_i8_a) << tab.stage_shift_a)
            + static_cast<int32_t>(static_cast<uint32_t>(sum_i8_b) << tab.stage_shift_b)
            + static_cast<int32_t>(static_cast<uint32_t>(sum_i8_c) << tab.stage_shift_c)
            + static_cast<int32_t>(tab.surplus[disc_p]);

        // Exact dyadic double QuadBilinear residual (identical arithmetic to eval_quad_bilinear_q3)
        const double sA = static_cast<double>(1u << tab.stage_shift_a) / 1024.0;
        const double sB = static_cast<double>(1u << tab.stage_shift_b) / 1024.0;
        const double sC = static_cast<double>(1u << tab.stage_shift_c) / 1024.0;

        const double e_side[4] = {
            static_cast<double>(e_side_i8[0]) * sA,
            static_cast<double>(e_side_i8[1]) * sA,
            static_cast<double>(e_side_i8[2]) * sA,
            static_cast<double>(e_side_i8[3]) * sA
        };
        const double d7_main = static_cast<double>(d7_main_i16) * (0.5 / 1024.0);
        const double d7_anti = static_cast<double>(d7_anti_i16) * (0.5 / 1024.0);

        double vc[4], ve[4], vi[4], vp[4];
        for (int q = 0; q < 4; ++q) {
            const int q_prev = (q + 3) & 3;
            vc[q] = std::clamp(static_cast<double>(c8_i8[q]) * sA + static_cast<double>(c16_i8[q]) * sB, -16.0, 16.0);
            ve[q] = std::clamp(0.5 * (e_side[q] + e_side[q_prev]), -16.0, 16.0);
            const double in_val = static_cast<double>(in_i8[q]) * sC + ((q & 1) ? d7_anti : d7_main);
            vi[q] = std::clamp(in_val, -16.0, 16.0);
            vp[q] = ((pmask >> q) & 1u) ? 1.0 : -1.0;
        }
        const double m_ctx = static_cast<double>(static_cast<int>(disc_p) - static_cast<int>(disc_o)) * 0.0625;
        double f[kQuadBilinearDim];
        f[0] = 0.25 * (vc[0] * ve[0] + vc[1] * ve[1] + vc[2] * ve[2] + vc[3] * ve[3]);
        f[1] = 0.25 * (vc[0] * vi[0] + vc[1] * vi[1] + vc[2] * vi[2] + vc[3] * vi[3]);
        f[2] = 0.25 * (ve[0] * vi[0] + ve[1] * vi[1] + ve[2] * vi[2] + ve[3] * vi[3]);
        f[3] = 0.25 * (vc[0] * vp[0] + vc[1] * vp[1] + vc[2] * vp[2] + vc[3] * vp[3]);
        f[4] = 0.25 * (ve[0] * vp[0] + ve[1] * vp[1] + ve[2] * vp[2] + ve[3] * vp[3]);
        f[5] = 0.25 * (vc[0] * vc[1] + vc[1] * vc[2] + vc[2] * vc[3] + vc[3] * vc[0]);
        f[6] = 0.50 * (vc[0] * vc[2] + vc[1] * vc[3]);
        f[7] = 0.25 * (vc[0] + vc[1] + vc[2] + vc[3]) * m_ctx;

        double res = 0.0;
        for (int i = 0; i < kQuadBilinearDim; ++i) {
            res += static_cast<double>(tab.qb_w[i]) * f[i];
        }
        res = std::clamp(res, -12.0, 12.0);
        return lin_q3 + static_cast<int32_t>(std::lround(res * 1024.0));
    }

    template <typename FmTable, typename V2Head,
              std::enable_if_t<sizeof(FmTable::fm_bias[0]) == 16 * sizeof(int16_t), int> = 0>
    static inline int32_t eval_folded_fm_q3_from_regs(const FmTable& fm,
                                                       int st,
                                                       const uint16x8_t v[kNumNeonRegs],
                                                       uint8_t disc_p,
                                                       uint8_t pmask,
                                                       uint8_t pot_idx,
                                                       uint8_t stab_idx,
                                                       const V2Head* v2 = nullptr) noexcept {
        if (fm.stage_enabled[st] == 0u) return 0;
        const int8_t *p0, *p1, *p2, *p3, *p4, *p5, *p6, *p7;
        const int8_t *p8, *p9, *p10, *p11, *p12, *p13, *p14, *p15;
        if constexpr (PatternVer == 4) {
            const uint64_t q0_lo = vgetq_lane_u64(vreinterpretq_u64_u16(v[0]), 0);
            const uint64_t q0_hi = vgetq_lane_u64(vreinterpretq_u64_u16(v[0]), 1);
            const uint64_t q2_hi = vgetq_lane_u64(vreinterpretq_u64_u16(v[2]), 1);
            const uint64_t q4_lo = vgetq_lane_u64(vreinterpretq_u64_u16(v[4]), 0);
            p0  = fm.v_pat[0][fast_mod_6561(static_cast<uint16_t>(q0_lo))];
            p1  = fm.v_pat[0][fast_mod_6561(static_cast<uint16_t>(q0_lo >> 16))];
            p2  = fm.v_pat[0][fast_mod_6561(static_cast<uint16_t>(q0_lo >> 32))];
            p3  = fm.v_pat[0][fast_mod_6561(static_cast<uint16_t>(q0_lo >> 48))];
            p4  = fm.v_pat[1][fast_mod_6561(static_cast<uint16_t>(q0_hi))];
            p5  = fm.v_pat[1][fast_mod_6561(static_cast<uint16_t>(q0_hi >> 16))];
            p6  = fm.v_pat[1][fast_mod_6561(static_cast<uint16_t>(q0_hi >> 32))];
            p7  = fm.v_pat[1][fast_mod_6561(static_cast<uint16_t>(q0_hi >> 48))];
            p8  = fm.v_pat[2][fast_mod_6561(static_cast<uint16_t>(q2_hi))];
            p9  = fm.v_pat[2][fast_mod_6561(static_cast<uint16_t>(q2_hi >> 16))];
            p10 = fm.v_pat[2][fast_mod_6561(static_cast<uint16_t>(q2_hi >> 32))];
            p11 = fm.v_pat[2][fast_mod_6561(static_cast<uint16_t>(q2_hi >> 48))];
            p12 = fm.v_pat[3][static_cast<uint16_t>(q4_lo)];
            p13 = fm.v_pat[3][static_cast<uint16_t>(q4_lo >> 16)];
            p14 = fm.v_pat[4][static_cast<uint16_t>(q4_lo >> 32)];
            p15 = fm.v_pat[4][static_cast<uint16_t>(q4_lo >> 48)];
        } else {
            const uint64_t q0_lo = vgetq_lane_u64(vreinterpretq_u64_u16(v[0]), 0);
            const uint64_t q1_hi = vgetq_lane_u64(vreinterpretq_u64_u16(v[1]), 1);
            const uint64_t q4_lo = vgetq_lane_u64(vreinterpretq_u64_u16(v[4]), 0);
            const uint64_t q5_hi = vgetq_lane_u64(vreinterpretq_u64_u16(v[5]), 1);
            p0  = fm.v_pat[0][fm_idx_lr5(static_cast<uint16_t>(q0_lo))];
            p1  = fm.v_pat[0][fm_idx_lr5(static_cast<uint16_t>(q0_lo >> 16))];
            p2  = fm.v_pat[0][fm_idx_lr5(static_cast<uint16_t>(q0_lo >> 32))];
            p3  = fm.v_pat[0][fm_idx_lr5(static_cast<uint16_t>(q0_lo >> 48))];
            p4  = fm.v_pat[1][fm_idx_t3(static_cast<uint16_t>(q1_hi))];
            p5  = fm.v_pat[1][fm_idx_t3(static_cast<uint16_t>(q1_hi >> 16))];
            p6  = fm.v_pat[1][fm_idx_t3(static_cast<uint16_t>(q1_hi >> 32))];
            p7  = fm.v_pat[1][fm_idx_t3(static_cast<uint16_t>(q1_hi >> 48))];
            p8  = fm.v_pat[2][fm_idx_lr5(static_cast<uint16_t>(q4_lo))];
            p9  = fm.v_pat[2][fm_idx_lr5(static_cast<uint16_t>(q4_lo >> 16))];
            p10 = fm.v_pat[2][fm_idx_lr5(static_cast<uint16_t>(q4_lo >> 32))];
            p11 = fm.v_pat[2][fm_idx_lr5(static_cast<uint16_t>(q4_lo >> 48))];
            p12 = fm.v_pat[3][fm_idx_lr5(static_cast<uint16_t>(q5_hi))];
            p13 = fm.v_pat[3][fm_idx_lr5(static_cast<uint16_t>(q5_hi >> 16))];
            p14 = fm.v_pat[4][static_cast<uint16_t>(q5_hi >> 32)];
            p15 = fm.v_pat[4][static_cast<uint16_t>(q5_hi >> 48)];
        }

        __builtin_prefetch(p8,  0, 1);
        __builtin_prefetch(p9,  0, 1);
        __builtin_prefetch(p10, 0, 1);
        __builtin_prefetch(p11, 0, 1);
        __builtin_prefetch(p12, 0, 1);
        __builtin_prefetch(p13, 0, 1);
        __builtin_prefetch(p14, 0, 1);
        __builtin_prefetch(p15, 0, 1);

        int16x8_t a_lo = vdupq_n_s16(0), a_hi = vdupq_n_s16(0);
        int16x8_t b_lo = vdupq_n_s16(0), b_hi = vdupq_n_s16(0);
        auto add_pair = [&](const int8_t* px, const int8_t* py, int16x8_t& lo, int16x8_t& hi) noexcept {
            const int8x16_t vx = vld1q_s8(px);
            const int8x16_t vy = vld1q_s8(py);
            lo = vaddq_s16(lo, vaddl_s8(vget_low_s8(vx), vget_low_s8(vy)));
            hi = vaddq_s16(hi, vaddl_high_s8(vx, vy));
        };
        add_pair(p0,  p1,  a_lo, a_hi);
        add_pair(p2,  p3,  b_lo, b_hi);
        add_pair(p4,  p5,  a_lo, a_hi);
        add_pair(p6,  p7,  b_lo, b_hi);
        add_pair(p8,  p9,  a_lo, a_hi);
        add_pair(p10, p11, b_lo, b_hi);
        add_pair(p12, p13, a_lo, a_hi);
        add_pair(p14, p15, b_lo, b_hi);
        add_pair(fm.v_surplus[disc_p], fm.v_parity[pmask],   a_lo, a_hi);
        add_pair(fm.v_potmob[pot_idx], fm.v_estab[stab_idx], b_lo, b_hi);

        int16x8_t s_lo = vaddq_s16(vaddq_s16(a_lo, b_lo), vld1q_s16(fm.fm_bias[st]));
        int16x8_t s_hi = vaddq_s16(vaddq_s16(a_hi, b_hi), vld1q_s16(fm.fm_bias[st] + 8));

        const int16x8_t vmin = vdupq_n_s16(-1024);
        const int16x8_t vmax = vdupq_n_s16(1024);
        s_lo = vminq_s16(vmaxq_s16(s_lo, vmin), vmax);
        s_hi = vminq_s16(vmaxq_s16(s_hi, vmin), vmax);

        const int16x8_t sq_lo = vqrshrn_high_n_s32(
            vqrshrn_n_s32(vmull_s16(vget_low_s16(s_lo), vget_low_s16(s_lo)), 5),
            vmull_high_s16(s_lo, s_lo), 5);
        const int16x8_t sq_hi = vqrshrn_high_n_s32(
            vqrshrn_n_s32(vmull_s16(vget_low_s16(s_hi), vget_low_s16(s_hi)), 5),
            vmull_high_s16(s_hi, s_hi), 5);

        const int16x8_t a_lo_w = vld1q_s16(fm.alpha[st]);
        const int16x8_t a_hi_w = vld1q_s16(fm.alpha[st] + 8);
        int32x4_t acc = vmlal_s16(vmull_s16(vget_low_s16(a_lo_w), vget_low_s16(sq_lo)),
                                  vget_low_s16(a_hi_w), vget_low_s16(sq_hi));
        acc = vmlal_high_s16(acc, a_lo_w, sq_lo);
        acc = vmlal_high_s16(acc, a_hi_w, sq_hi);
        const int32_t dot = vaddvq_s32(acc);
        int32_t q3 = asr32<8>(dot + 128);
        if constexpr (false) { (void)v2; }
        return q3;
    }

    template <typename FmTable, typename V2Head,
              std::enable_if_t<sizeof(FmTable::fm_bias[0]) == 8 * sizeof(int16_t), int> = 0>
    static inline int32_t eval_folded_fm_q3_from_regs(const FmTable& fm,
                                                       int st,
                                                       const uint16x8_t v[kNumNeonRegs],
                                                       uint8_t disc_p,
                                                       uint8_t pmask,
                                                       uint8_t pot_idx,
                                                       uint8_t stab_idx,
                                                       const V2Head* v2 = nullptr) noexcept {
        if (fm.stage_enabled[st] == 0u) return 0;
        const int8_t *p0, *p1, *p2, *p3, *p4, *p5, *p6, *p7;
        const int8_t *p8, *p9, *p10, *p11, *p12, *p13, *p14, *p15;
        if constexpr (PatternVer == 4) {
            const uint64_t q0_lo = vgetq_lane_u64(vreinterpretq_u64_u16(v[0]), 0);
            const uint64_t q0_hi = vgetq_lane_u64(vreinterpretq_u64_u16(v[0]), 1);
            const uint64_t q2_hi = vgetq_lane_u64(vreinterpretq_u64_u16(v[2]), 1);
            const uint64_t q4_lo = vgetq_lane_u64(vreinterpretq_u64_u16(v[4]), 0);
            p0  = fm.v_pat[0][fast_mod_6561(static_cast<uint16_t>(q0_lo))];
            p1  = fm.v_pat[0][fast_mod_6561(static_cast<uint16_t>(q0_lo >> 16))];
            p2  = fm.v_pat[0][fast_mod_6561(static_cast<uint16_t>(q0_lo >> 32))];
            p3  = fm.v_pat[0][fast_mod_6561(static_cast<uint16_t>(q0_lo >> 48))];
            p4  = fm.v_pat[1][fast_mod_6561(static_cast<uint16_t>(q0_hi))];
            p5  = fm.v_pat[1][fast_mod_6561(static_cast<uint16_t>(q0_hi >> 16))];
            p6  = fm.v_pat[1][fast_mod_6561(static_cast<uint16_t>(q0_hi >> 32))];
            p7  = fm.v_pat[1][fast_mod_6561(static_cast<uint16_t>(q0_hi >> 48))];
            p8  = fm.v_pat[2][fast_mod_6561(static_cast<uint16_t>(q2_hi))];
            p9  = fm.v_pat[2][fast_mod_6561(static_cast<uint16_t>(q2_hi >> 16))];
            p10 = fm.v_pat[2][fast_mod_6561(static_cast<uint16_t>(q2_hi >> 32))];
            p11 = fm.v_pat[2][fast_mod_6561(static_cast<uint16_t>(q2_hi >> 48))];
            p12 = fm.v_pat[3][static_cast<uint16_t>(q4_lo)];
            p13 = fm.v_pat[3][static_cast<uint16_t>(q4_lo >> 16)];
            p14 = fm.v_pat[4][static_cast<uint16_t>(q4_lo >> 32)];
            p15 = fm.v_pat[4][static_cast<uint16_t>(q4_lo >> 48)];
        } else {
            const uint64_t q0_lo = vgetq_lane_u64(vreinterpretq_u64_u16(v[0]), 0);
            const uint64_t q1_hi = vgetq_lane_u64(vreinterpretq_u64_u16(v[1]), 1);
            const uint64_t q4_lo = vgetq_lane_u64(vreinterpretq_u64_u16(v[4]), 0);
            const uint64_t q5_hi = vgetq_lane_u64(vreinterpretq_u64_u16(v[5]), 1);
            p0  = fm.v_pat[0][fm_idx_lr5(static_cast<uint16_t>(q0_lo))];
            p1  = fm.v_pat[0][fm_idx_lr5(static_cast<uint16_t>(q0_lo >> 16))];
            p2  = fm.v_pat[0][fm_idx_lr5(static_cast<uint16_t>(q0_lo >> 32))];
            p3  = fm.v_pat[0][fm_idx_lr5(static_cast<uint16_t>(q0_lo >> 48))];
            p4  = fm.v_pat[1][fm_idx_t3(static_cast<uint16_t>(q1_hi))];
            p5  = fm.v_pat[1][fm_idx_t3(static_cast<uint16_t>(q1_hi >> 16))];
            p6  = fm.v_pat[1][fm_idx_t3(static_cast<uint16_t>(q1_hi >> 32))];
            p7  = fm.v_pat[1][fm_idx_t3(static_cast<uint16_t>(q1_hi >> 48))];
            p8  = fm.v_pat[2][fm_idx_lr5(static_cast<uint16_t>(q4_lo))];
            p9  = fm.v_pat[2][fm_idx_lr5(static_cast<uint16_t>(q4_lo >> 16))];
            p10 = fm.v_pat[2][fm_idx_lr5(static_cast<uint16_t>(q4_lo >> 32))];
            p11 = fm.v_pat[2][fm_idx_lr5(static_cast<uint16_t>(q4_lo >> 48))];
            p12 = fm.v_pat[3][fm_idx_lr5(static_cast<uint16_t>(q5_hi))];
            p13 = fm.v_pat[3][fm_idx_lr5(static_cast<uint16_t>(q5_hi >> 16))];
            p14 = fm.v_pat[4][static_cast<uint16_t>(q5_hi >> 32)];
            p15 = fm.v_pat[4][static_cast<uint16_t>(q5_hi >> 48)];
        }

        __builtin_prefetch(p8,  0, 1);
        __builtin_prefetch(p9,  0, 1);
        __builtin_prefetch(p10, 0, 1);
        __builtin_prefetch(p11, 0, 1);
        __builtin_prefetch(p12, 0, 1);
        __builtin_prefetch(p13, 0, 1);
        __builtin_prefetch(p14, 0, 1);
        __builtin_prefetch(p15, 0, 1);

        auto pair8 = [](const int8_t* px, const int8_t* py) noexcept -> int16x8_t {
            return vaddl_s8(vld1_s8(px), vld1_s8(py));
        };
        int16x8_t s0 = pair8(p0, p1);
        int16x8_t s1 = pair8(p2, p3);
        int16x8_t s2 = pair8(p4, p5);
        int16x8_t s3 = pair8(p6, p7);
        s0 = vaddq_s16(s0, pair8(p8,  p9));
        s1 = vaddq_s16(s1, pair8(p10, p11));
        s2 = vaddq_s16(s2, pair8(p12, p13));
        s3 = vaddq_s16(s3, pair8(p14, p15));
        s0 = vaddq_s16(s0, pair8(fm.v_surplus[disc_p], fm.v_parity[pmask]));
        s1 = vaddq_s16(s1, pair8(fm.v_potmob[pot_idx], fm.v_estab[stab_idx]));

        int16x8_t s = vaddq_s16(vaddq_s16(vaddq_s16(s0, s1), vaddq_s16(s2, s3)),
                                vld1q_s16(fm.fm_bias[st]));
        s = vminq_s16(vmaxq_s16(s, vdupq_n_s16(-1024)), vdupq_n_s16(1024));
        const int16x8_t sq = vqrshrn_high_n_s32(
            vqrshrn_n_s32(vmull_s16(vget_low_s16(s), vget_low_s16(s)), 5),
            vmull_high_s16(s, s), 5);
        const int16x8_t a = vld1q_s16(fm.alpha[st]);
        int32x4_t acc = vmull_s16(vget_low_s16(a), vget_low_s16(sq));
        acc = vmlal_high_s16(acc, a, sq);
        int32_t q3 = asr32<8>(vaddvq_s32(acc) + 128);
        if constexpr (false) { (void)v2; }
        return q3;
    }

public:
    template <bool CenterFirst = false>
    __attribute__((noinline))
    static int32_t eval_ds32_pure_q3_from_regs(const DualScreluTable32& ds,
                                               int st,
                                               uint64x2_t q0,
                                               uint64x2_t q1,
                                               uint64x2_t q4,
                                               uint64x2_t q5,
                                               uint64_t packed_meta,
                                               uint64_t cP = 0ULL,
                                               uint64_t cO = 0ULL,
                                               uint64_t pre_my_moves = ~0ULL) noexcept {
        // Extract all 4 GPR index words FIRST so zero Q registers stay live across bb::get_moves()
        const uint16x8_t x0 = vcombine_u16(vget_low_u16(vreinterpretq_u16_u64(q0)),
                                           vget_high_u16(vreinterpretq_u16_u64(q1)));
        const uint16x8_t x1 = vcombine_u16(vget_low_u16(vreinterpretq_u16_u64(q4)),
                                           vget_high_u16(vreinterpretq_u16_u64(q5)));
        const uint16x8_t c20457 = vdupq_n_u16(20457u);
        const uint16x8_t c6561  = vdupq_n_u16(6561u);
        uint16x8_t m0;
        if constexpr (CenterFirst) {
            const uint16x8_t c58255 = vdupq_n_u16(58255u);
            const uint32x4_t d0_lo = vmull_u16(vget_low_u16(x0), vget_low_u16(c58255));
            const uint32x4_t d0_hi = vmull_high_u16(x0, c58255);
            m0 = vcombine_u16(vmovn_u32(vshrq_n_u32(d0_lo, 19)),
                              vmovn_u32(vshrq_n_u32(d0_hi, 19)));
        } else {
            const uint32x4_t p0_lo = vmull_u16(vget_low_u16(x0), vget_low_u16(c20457));
            const uint32x4_t p0_hi = vmull_high_u16(x0, c20457);
            m0 = vmlsq_u16(x0, vcombine_u16(vmovn_u32(vshrq_n_u32(p0_lo, 27)),
                                            vmovn_u32(vshrq_n_u32(p0_hi, 27))), c6561);
        }
        const uint32x4_t p1_lo = vmull_u16(vget_low_u16(x1), vget_low_u16(c20457));
        const uint32x4_t p1_hi = vmull_high_u16(x1, c20457);
        const uint16x8_t m1 = vmlsq_u16(x1, vcombine_u16(vmovn_u32(vshrq_n_u32(p1_lo, 27)),
                                                         vmovn_u32(vshrq_n_u32(p1_hi, 27))), c6561);
        const uint64_t i0 = vgetq_lane_u64(vreinterpretq_u64_u16(m0), 0);
        const uint64_t i1 = vgetq_lane_u64(vreinterpretq_u64_u16(m0), 1);
        const uint64_t i2 = vgetq_lane_u64(vreinterpretq_u64_u16(m1), 0);
        const uint64_t i3 = vgetq_lane_u64(vreinterpretq_u64_u16(m1), 1);

        const uint8_t disc_p      = static_cast<uint8_t>(packed_meta & 0xFFu);
        const uint8_t pmask       = static_cast<uint8_t>((packed_meta >> 8) & 0xFFu);
        const uint8_t pot_idx     = static_cast<uint8_t>((packed_meta >> 16) & 0xFFu);
        const uint8_t stab_idx    = static_cast<uint8_t>((packed_meta >> 24) & 0xFFu);
        uint8_t       my_mob      = static_cast<uint8_t>((packed_meta >> 32) & 0xFFu);
        uint8_t       opp_mob     = static_cast<uint8_t>((packed_meta >> 40) & 0xFFu);
        const bool    has_lin_mob = ((packed_meta >> 48) & 1ULL) != 0ULL;
        if (ds.use_exact_mob != 0u && ((cP | cO) != 0ULL)) {
            const uint64_t my_mv = (pre_my_moves != ~0ULL)
                ? pre_my_moves
                : bb::neon::get_moves_okuhara_inline(cP, cO);
            my_mob  = mob_idx(my_mv);
            opp_mob = mob_idx(bb::neon::get_moves_okuhara_inline(cO, cP));
        }
        const auto& sd = ds.stages[st];

        auto init_pair32 = [](const int8_t* px, const int8_t* py,
                              int16x8_t& l0, int16x8_t& h0,
                              int16x8_t& l1, int16x8_t& h1) noexcept {
            const int8x16_t vx0 = vld1q_s8(px);
            const int8x16_t vy0 = vld1q_s8(py);
            const int8x16_t vx1 = vld1q_s8(px + 16);
            const int8x16_t vy1 = vld1q_s8(py + 16);
            l0 = vaddl_s8(vget_low_s8(vx0), vget_low_s8(vy0));
            h0 = vaddl_high_s8(vx0, vy0);
            l1 = vaddl_s8(vget_low_s8(vx1), vget_low_s8(vy1));
            h1 = vaddl_high_s8(vx1, vy1);
        };
        auto add_pair32 = [](const int8_t* px, const int8_t* py,
                             int16x8_t& l0, int16x8_t& h0,
                             int16x8_t& l1, int16x8_t& h1) noexcept {
            const int8x16_t vx0 = vld1q_s8(px);
            const int8x16_t vy0 = vld1q_s8(py);
            const int8x16_t vx1 = vld1q_s8(px + 16);
            const int8x16_t vy1 = vld1q_s8(py + 16);
            l0 = vaddq_s16(l0, vaddl_s8(vget_low_s8(vx0), vget_low_s8(vy0)));
            h0 = vaddq_s16(h0, vaddl_high_s8(vx0, vy0));
            l1 = vaddq_s16(l1, vaddl_s8(vget_low_s8(vx1), vget_low_s8(vy1)));
            h1 = vaddq_s16(h1, vaddl_high_s8(vx1, vy1));
        };
        int16x8_t a0_lo, a0_hi, a1_lo, a1_hi;
        int16x8_t b0_lo, b0_hi, b1_lo, b1_hi;
        int16x8_t c0_lo, c0_hi, c1_lo, c1_hi;
        int16x8_t d0_lo, d0_hi, d1_lo, d1_hi;
        init_pair32(ds.v_pat[0][static_cast<uint16_t>(i0)],
                    ds.v_pat[0][static_cast<uint16_t>(i0 >> 16)], a0_lo, a0_hi, a1_lo, a1_hi);
        init_pair32(ds.v_pat[0][static_cast<uint16_t>(i0 >> 32)],
                    ds.v_pat[0][static_cast<uint16_t>(i0 >> 48)], b0_lo, b0_hi, b1_lo, b1_hi);
        init_pair32(ds.v_pat[1][static_cast<uint16_t>(i1)],
                    ds.v_pat[1][static_cast<uint16_t>(i1 >> 16)], c0_lo, c0_hi, c1_lo, c1_hi);
        init_pair32(ds.v_pat[1][static_cast<uint16_t>(i1 >> 32)],
                    ds.v_pat[1][static_cast<uint16_t>(i1 >> 48)], d0_lo, d0_hi, d1_lo, d1_hi);
        add_pair32(ds.v_pat[2][static_cast<uint16_t>(i2)],
                   ds.v_pat[2][static_cast<uint16_t>(i2 >> 16)], a0_lo, a0_hi, a1_lo, a1_hi);
        add_pair32(ds.v_pat[2][static_cast<uint16_t>(i2 >> 32)],
                   ds.v_pat[2][static_cast<uint16_t>(i2 >> 48)], b0_lo, b0_hi, b1_lo, b1_hi);
        add_pair32(ds.v_pat[3][static_cast<uint16_t>(i3)],
                   ds.v_pat[3][static_cast<uint16_t>(i3 >> 16)], c0_lo, c0_hi, c1_lo, c1_hi);
        add_pair32(ds.v_pat[4][static_cast<uint16_t>(i3 >> 32)],
                   ds.v_pat[4][static_cast<uint16_t>(i3 >> 48)], d0_lo, d0_hi, d1_lo, d1_hi);
        add_pair32(ds.v_surplus[disc_p], ds.v_parity[pmask],   a0_lo, a0_hi, a1_lo, a1_hi);
        add_pair32(ds.v_potmob[pot_idx], ds.v_estab[stab_idx], b0_lo, b0_hi, b1_lo, b1_hi);
        if (ds.use_exact_mob != 0u) {
            add_pair32(ds.v_mymob[my_mob], ds.v_oppmob[opp_mob], a0_lo, a0_hi, a1_lo, a1_hi);
        }
        a0_lo = vaddq_s16(a0_lo, c0_lo); a0_hi = vaddq_s16(a0_hi, c0_hi);
        a1_lo = vaddq_s16(a1_lo, c1_lo); a1_hi = vaddq_s16(a1_hi, c1_hi);
        b0_lo = vaddq_s16(b0_lo, d0_lo); b0_hi = vaddq_s16(b0_hi, d0_hi);
        b1_lo = vaddq_s16(b1_lo, d1_lo); b1_hi = vaddq_s16(b1_hi, d1_hi);

        const int16x8_t vmin  = vdupq_n_s16(-1024);
        const int16x8_t vmax  = vdupq_n_s16(1024);
        const int16x8_t vzero = vdupq_n_s16(0);

        auto half_dot = [&](int16x8_t a_lo, int16x8_t b_lo,
                            int16x8_t a_hi, int16x8_t b_hi, int off) noexcept -> int32x4_t {
            int16x8_t s_lo = vaddq_s16(vaddq_s16(a_lo, b_lo), vld1q_s16(sd.bias + off));
            int16x8_t s_hi = vaddq_s16(vaddq_s16(a_hi, b_hi), vld1q_s16(sd.bias + off + 8));
            s_lo = vminq_s16(vmaxq_s16(s_lo, vmin), vmax);
            s_hi = vminq_s16(vmaxq_s16(s_hi, vmin), vmax);
            const int16x8_t sq_lo = vqrshrn_high_n_s32(
                vqrshrn_n_s32(vmull_s16(vget_low_s16(s_lo), vget_low_s16(s_lo)), 5),
                vmull_high_s16(s_lo, s_lo), 5);
            const int16x8_t sq_hi = vqrshrn_high_n_s32(
                vqrshrn_n_s32(vmull_s16(vget_low_s16(s_hi), vget_low_s16(s_hi)), 5),
                vmull_high_s16(s_hi, s_hi), 5);
            const int16x8_t w_lo_e = vbslq_s16(vcgeq_s16(s_lo, vzero),
                                               vld1q_s16(sd.w_pos + off), vld1q_s16(sd.w_neg + off));
            const int16x8_t w_hi_e = vbslq_s16(vcgeq_s16(s_hi, vzero),
                                               vld1q_s16(sd.w_pos + off + 8), vld1q_s16(sd.w_neg + off + 8));
            int32x4_t acc = vmlal_s16(vmull_s16(vget_low_s16(w_lo_e), vget_low_s16(sq_lo)),
                                      vget_low_s16(w_hi_e), vget_low_s16(sq_hi));
            acc = vmlal_high_s16(acc, w_lo_e, sq_lo);
            acc = vmlal_high_s16(acc, w_hi_e, sq_hi);
            if (ds.use_pairwise != 0u) {
                const int16x8_t w_pr = vld1q_s16(sd.w_pair + (off >> 1));
                const int16x8_t pq = vqrshrn_high_n_s32(
                    vqrshrn_n_s32(vmull_s16(vget_low_s16(s_lo), vget_low_s16(s_hi)), 5),
                    vmull_high_s16(s_lo, s_hi), 5);
                acc = vmlal_s16(acc, vget_low_s16(w_pr), vget_low_s16(pq));
                acc = vmlal_high_s16(acc, w_pr, pq);
            }
            return acc;
        };
        const int32x4_t acc0 = half_dot(a0_lo, b0_lo, a0_hi, b0_hi, 0);
        const int32x4_t acc1 = half_dot(a1_lo, b1_lo, a1_hi, b1_hi, 16);
        const int64x2_t sum64 = vpadalq_s32(vpaddlq_s32(acc0), acc1);
        const int64_t dot = vaddvq_s64(sum64);
        int32_t out = asr64_8(dot + 128);
        if (has_lin_mob && ds.use_exact_mob != 0u) {
            const int mdiff_i = static_cast<int>(my_mob) - static_cast<int>(opp_mob) + 32;
            out += static_cast<int32_t>(sd.lin_mymob[my_mob])
                 + static_cast<int32_t>(sd.lin_oppmob[opp_mob])
                 + static_cast<int32_t>(sd.lin_mob_diff[mdiff_i]);
        }
        return out;
    }

public:
    template <typename DsTable, typename PatExtT = void, typename L2HeadT = void>
    static inline int32_t eval_dual_screlu_q3_from_regs(const DsTable& ds,
                                                        int st,
                                                        const uint16x8_t v[kNumNeonRegs],
                                                        uint8_t disc_p,
                                                        uint8_t pmask,
                                                        uint8_t pot_idx,
                                                        uint8_t stab_idx,
                                                        uint8_t my_mob = 0u,
                                                        uint8_t opp_mob = 0u,
                                                        const PatExtT* pat_ext = nullptr,
                                                        const L2HeadT* l2_head = nullptr) noexcept {
        if (ds.stage_enabled[st] == 0u) return 0;
        const auto& sd = ds.stages[st];
        const int8_t *p0, *p1, *p2, *p3, *p4, *p5, *p6, *p7;
        const int8_t *p8, *p9, *p10, *p11, *p12, *p13, *p14, *p15;
        if constexpr (PatternVer == 4) {
            const uint64_t q0_lo = vgetq_lane_u64(vreinterpretq_u64_u16(v[0]), 0);
            const uint64_t q0_hi = vgetq_lane_u64(vreinterpretq_u64_u16(v[0]), 1);
            const uint64_t q2_hi = vgetq_lane_u64(vreinterpretq_u64_u16(v[2]), 1);
            const uint64_t q4_lo = vgetq_lane_u64(vreinterpretq_u64_u16(v[4]), 0);
            p0  = ds.v_pat[0][fast_mod_6561(static_cast<uint16_t>(q0_lo))];
            p1  = ds.v_pat[0][fast_mod_6561(static_cast<uint16_t>(q0_lo >> 16))];
            p2  = ds.v_pat[0][fast_mod_6561(static_cast<uint16_t>(q0_lo >> 32))];
            p3  = ds.v_pat[0][fast_mod_6561(static_cast<uint16_t>(q0_lo >> 48))];
            p4  = ds.v_pat[1][fast_mod_6561(static_cast<uint16_t>(q0_hi))];
            p5  = ds.v_pat[1][fast_mod_6561(static_cast<uint16_t>(q0_hi >> 16))];
            p6  = ds.v_pat[1][fast_mod_6561(static_cast<uint16_t>(q0_hi >> 32))];
            p7  = ds.v_pat[1][fast_mod_6561(static_cast<uint16_t>(q0_hi >> 48))];
            p8  = ds.v_pat[2][fast_mod_6561(static_cast<uint16_t>(q2_hi))];
            p9  = ds.v_pat[2][fast_mod_6561(static_cast<uint16_t>(q2_hi >> 16))];
            p10 = ds.v_pat[2][fast_mod_6561(static_cast<uint16_t>(q2_hi >> 32))];
            p11 = ds.v_pat[2][fast_mod_6561(static_cast<uint16_t>(q2_hi >> 48))];
            p12 = ds.v_pat[3][static_cast<uint16_t>(q4_lo)];
            p13 = ds.v_pat[3][static_cast<uint16_t>(q4_lo >> 16)];
            p14 = ds.v_pat[4][static_cast<uint16_t>(q4_lo >> 32)];
            p15 = ds.v_pat[4][static_cast<uint16_t>(q4_lo >> 48)];
        } else {
            const uint64_t q0_lo = vgetq_lane_u64(vreinterpretq_u64_u16(v[0]), 0);
            const uint64_t q1_hi = vgetq_lane_u64(vreinterpretq_u64_u16(v[1]), 1);
            const uint64_t q4_lo = vgetq_lane_u64(vreinterpretq_u64_u16(v[4]), 0);
            const uint64_t q5_hi = vgetq_lane_u64(vreinterpretq_u64_u16(v[5]), 1);
            p0  = ds.v_pat[0][fm_idx_lr5(static_cast<uint16_t>(q0_lo))];
            p1  = ds.v_pat[0][fm_idx_lr5(static_cast<uint16_t>(q0_lo >> 16))];
            p2  = ds.v_pat[0][fm_idx_lr5(static_cast<uint16_t>(q0_lo >> 32))];
            p3  = ds.v_pat[0][fm_idx_lr5(static_cast<uint16_t>(q0_lo >> 48))];
            p4  = ds.v_pat[1][fm_idx_t3(static_cast<uint16_t>(q1_hi))];
            p5  = ds.v_pat[1][fm_idx_t3(static_cast<uint16_t>(q1_hi >> 16))];
            p6  = ds.v_pat[1][fm_idx_t3(static_cast<uint16_t>(q1_hi >> 32))];
            p7  = ds.v_pat[1][fm_idx_t3(static_cast<uint16_t>(q1_hi >> 48))];
            p8  = ds.v_pat[2][fm_idx_lr5(static_cast<uint16_t>(q4_lo))];
            p9  = ds.v_pat[2][fm_idx_lr5(static_cast<uint16_t>(q4_lo >> 16))];
            p10 = ds.v_pat[2][fm_idx_lr5(static_cast<uint16_t>(q4_lo >> 32))];
            p11 = ds.v_pat[2][fm_idx_lr5(static_cast<uint16_t>(q4_lo >> 48))];
            p12 = ds.v_pat[3][fm_idx_lr5(static_cast<uint16_t>(q5_hi))];
            p13 = ds.v_pat[3][fm_idx_lr5(static_cast<uint16_t>(q5_hi >> 16))];
            p14 = ds.v_pat[4][static_cast<uint16_t>(q5_hi >> 32)];
            p15 = ds.v_pat[4][static_cast<uint16_t>(q5_hi >> 48)];
        }

        __builtin_prefetch(p8,  0, 1);
        __builtin_prefetch(p9,  0, 1);
        __builtin_prefetch(p10, 0, 1);
        __builtin_prefetch(p11, 0, 1);
        __builtin_prefetch(p12, 0, 1);
        __builtin_prefetch(p13, 0, 1);
        __builtin_prefetch(p14, 0, 1);
        __builtin_prefetch(p15, 0, 1);

        static constexpr int kRank = DsTable::kRank;
        int32_t out = 0;
        if constexpr (kRank == 16) {
            int16x8_t a_lo = vdupq_n_s16(0), a_hi = vdupq_n_s16(0);
            int16x8_t b_lo = vdupq_n_s16(0), b_hi = vdupq_n_s16(0);
            auto add_pair = [&](const int8_t* px, const int8_t* py, int16x8_t& lo, int16x8_t& hi) noexcept {
                const int8x16_t vx = vld1q_s8(px);
                const int8x16_t vy = vld1q_s8(py);
                lo = vaddq_s16(lo, vaddl_s8(vget_low_s8(vx), vget_low_s8(vy)));
                hi = vaddq_s16(hi, vaddl_high_s8(vx, vy));
            };
            add_pair(p0,  p1,  a_lo, a_hi);
            add_pair(p2,  p3,  b_lo, b_hi);
            add_pair(p4,  p5,  a_lo, a_hi);
            add_pair(p6,  p7,  b_lo, b_hi);
            add_pair(p8,  p9,  a_lo, a_hi);
            add_pair(p10, p11, b_lo, b_hi);
            add_pair(p12, p13, a_lo, a_hi);
            add_pair(p14, p15, b_lo, b_hi);
            add_pair(ds.v_surplus[disc_p], ds.v_parity[pmask],   a_lo, a_hi);
            add_pair(ds.v_potmob[pot_idx], ds.v_estab[stab_idx], b_lo, b_hi);
            if (ds.use_exact_mob != 0u) {
                add_pair(ds.v_mymob[my_mob], ds.v_oppmob[opp_mob], a_lo, a_hi);
            }

            int16x8_t s_lo = vaddq_s16(vaddq_s16(a_lo, b_lo), vld1q_s16(sd.bias));
            int16x8_t s_hi = vaddq_s16(vaddq_s16(a_hi, b_hi), vld1q_s16(sd.bias + 8));

            const int16x8_t vmin = vdupq_n_s16(-1024);
            const int16x8_t vmax = vdupq_n_s16(1024);
            s_lo = vminq_s16(vmaxq_s16(s_lo, vmin), vmax);
            s_hi = vminq_s16(vmaxq_s16(s_hi, vmin), vmax);

            const int16x8_t sq_lo = vqrshrn_high_n_s32(
                vqrshrn_n_s32(vmull_s16(vget_low_s16(s_lo), vget_low_s16(s_lo)), 5),
                vmull_high_s16(s_lo, s_lo), 5);
            const int16x8_t sq_hi = vqrshrn_high_n_s32(
                vqrshrn_n_s32(vmull_s16(vget_low_s16(s_hi), vget_low_s16(s_hi)), 5),
                vmull_high_s16(s_hi, s_hi), 5);

            const int16x8_t vzero  = vdupq_n_s16(0);
            const int16x8_t w_lo_e = vbslq_s16(vcgeq_s16(s_lo, vzero), vld1q_s16(sd.w_pos),     vld1q_s16(sd.w_neg));
            const int16x8_t w_hi_e = vbslq_s16(vcgeq_s16(s_hi, vzero), vld1q_s16(sd.w_pos + 8), vld1q_s16(sd.w_neg + 8));
            int32x4_t acc = vmlal_s16(vmull_s16(vget_low_s16(w_lo_e), vget_low_s16(sq_lo)),
                                      vget_low_s16(w_hi_e), vget_low_s16(sq_hi));
            acc = vmlal_high_s16(acc, w_lo_e, sq_lo);
            acc = vmlal_high_s16(acc, w_hi_e, sq_hi);
            if (ds.use_pairwise != 0u) {
                const int16x8_t w_pr = vld1q_s16(sd.w_pair);
                const int16x8_t pq = vqrshrn_high_n_s32(
                    vqrshrn_n_s32(vmull_s16(vget_low_s16(s_lo), vget_low_s16(s_hi)), 5),
                    vmull_high_s16(s_lo, s_hi), 5);
                acc = vmlal_s16(acc, vget_low_s16(w_pr), vget_low_s16(pq));
                acc = vmlal_high_s16(acc, w_pr, pq);
            }
            (void)pat_ext;
            (void)l2_head;
            out = asr64_8(vaddvq_s64(vpaddlq_s32(acc)) + 128);
        } else {
            static_assert(kRank == 32, "eval_dual_screlu_q3_from_regs supports Rank 16 or 32");
            int16x8_t a0_lo = vdupq_n_s16(0), a0_hi = vdupq_n_s16(0);
            int16x8_t b0_lo = vdupq_n_s16(0), b0_hi = vdupq_n_s16(0);
            int16x8_t a1_lo = vdupq_n_s16(0), a1_hi = vdupq_n_s16(0);
            int16x8_t b1_lo = vdupq_n_s16(0), b1_hi = vdupq_n_s16(0);
            auto add_pair32 = [&](const int8_t* px, const int8_t* py,
                                  int16x8_t& l0, int16x8_t& h0,
                                  int16x8_t& l1, int16x8_t& h1) noexcept {
                const int8x16_t vx0 = vld1q_s8(px);
                const int8x16_t vy0 = vld1q_s8(py);
                const int8x16_t vx1 = vld1q_s8(px + 16);
                const int8x16_t vy1 = vld1q_s8(py + 16);
                l0 = vaddq_s16(l0, vaddl_s8(vget_low_s8(vx0), vget_low_s8(vy0)));
                h0 = vaddq_s16(h0, vaddl_high_s8(vx0, vy0));
                l1 = vaddq_s16(l1, vaddl_s8(vget_low_s8(vx1), vget_low_s8(vy1)));
                h1 = vaddq_s16(h1, vaddl_high_s8(vx1, vy1));
            };
            add_pair32(p0,  p1,  a0_lo, a0_hi, a1_lo, a1_hi);
            add_pair32(p2,  p3,  b0_lo, b0_hi, b1_lo, b1_hi);
            add_pair32(p4,  p5,  a0_lo, a0_hi, a1_lo, a1_hi);
            add_pair32(p6,  p7,  b0_lo, b0_hi, b1_lo, b1_hi);
            add_pair32(p8,  p9,  a0_lo, a0_hi, a1_lo, a1_hi);
            add_pair32(p10, p11, b0_lo, b0_hi, b1_lo, b1_hi);
            add_pair32(p12, p13, a0_lo, a0_hi, a1_lo, a1_hi);
            add_pair32(p14, p15, b0_lo, b0_hi, b1_lo, b1_hi);
            if constexpr (PatternVer == 3) {
                (void)pat_ext;
            }
            add_pair32(ds.v_surplus[disc_p], ds.v_parity[pmask],   a0_lo, a0_hi, a1_lo, a1_hi);
            add_pair32(ds.v_potmob[pot_idx], ds.v_estab[stab_idx], b0_lo, b0_hi, b1_lo, b1_hi);
            if (ds.use_exact_mob != 0u) {
                add_pair32(ds.v_mymob[my_mob], ds.v_oppmob[opp_mob], a0_lo, a0_hi, a1_lo, a1_hi);
            }

            const int16x8_t vmin  = vdupq_n_s16(-1024);
            const int16x8_t vmax  = vdupq_n_s16(1024);
            const int16x8_t vzero = vdupq_n_s16(0);

            int8x16_t u0 = vdupq_n_s8(0), u1 = vdupq_n_s8(0), u2 = vdupq_n_s8(0), u3 = vdupq_n_s8(0);
            const bool use_l2 = (PatternVer == 3 &&
                                 std::is_same_v<L2HeadT, DualScreluL2Table> &&
                                 l2_head != nullptr);
            const int8x16_t vzero8 = vdupq_n_s8(0);

            auto half_dot = [&](int16x8_t a_lo, int16x8_t b_lo,
                                int16x8_t a_hi, int16x8_t b_hi, int off,
                                int8x16_t& out_pos, int8x16_t& out_neg) noexcept -> int32x4_t {
                int16x8_t s_lo = vaddq_s16(vaddq_s16(a_lo, b_lo), vld1q_s16(sd.bias + off));
                int16x8_t s_hi = vaddq_s16(vaddq_s16(a_hi, b_hi), vld1q_s16(sd.bias + off + 8));
                s_lo = vminq_s16(vmaxq_s16(s_lo, vmin), vmax);
                s_hi = vminq_s16(vmaxq_s16(s_hi, vmin), vmax);
                const int16x8_t sq_lo = vqrshrn_high_n_s32(
                    vqrshrn_n_s32(vmull_s16(vget_low_s16(s_lo), vget_low_s16(s_lo)), 5),
                    vmull_high_s16(s_lo, s_lo), 5);
                const int16x8_t sq_hi = vqrshrn_high_n_s32(
                    vqrshrn_n_s32(vmull_s16(vget_low_s16(s_hi), vget_low_s16(s_hi)), 5),
                    vmull_high_s16(s_hi, s_hi), 5);
                const uint16x8_t ge_lo = vcgeq_s16(s_lo, vzero);
                const uint16x8_t ge_hi = vcgeq_s16(s_hi, vzero);
                if constexpr (PatternVer == 3 && std::is_same_v<L2HeadT, DualScreluL2Table>) {
                    if (use_l2) {
                        const int8x16_t mag = vcombine_s8(vqrshrn_n_s16(sq_lo, 8), vqrshrn_n_s16(sq_hi, 8));
                        const uint8x16_t ge_b = vcombine_u8(vmovn_u16(ge_lo), vmovn_u16(ge_hi));
                        out_pos = vbslq_s8(ge_b, mag, vzero8);
                        out_neg = vbslq_s8(ge_b, vzero8, mag);
                    }
                } else {
                    (void)out_pos; (void)out_neg;
                }
                const int16x8_t w_lo_e = vbslq_s16(ge_lo,
                                                   vld1q_s16(sd.w_pos + off), vld1q_s16(sd.w_neg + off));
                const int16x8_t w_hi_e = vbslq_s16(ge_hi,
                                                   vld1q_s16(sd.w_pos + off + 8), vld1q_s16(sd.w_neg + off + 8));
                int32x4_t acc = vmlal_s16(vmull_s16(vget_low_s16(w_lo_e), vget_low_s16(sq_lo)),
                                          vget_low_s16(w_hi_e), vget_low_s16(sq_hi));
                acc = vmlal_high_s16(acc, w_lo_e, sq_lo);
                acc = vmlal_high_s16(acc, w_hi_e, sq_hi);
                if (ds.use_pairwise != 0u) {
                    const int16x8_t w_pr = vld1q_s16(sd.w_pair + (off >> 1));
                    const int16x8_t pq = vqrshrn_high_n_s32(
                        vqrshrn_n_s32(vmull_s16(vget_low_s16(s_lo), vget_low_s16(s_hi)), 5),
                        vmull_high_s16(s_lo, s_hi), 5);
                    acc = vmlal_s16(acc, vget_low_s16(w_pr), vget_low_s16(pq));
                    acc = vmlal_high_s16(acc, w_pr, pq);
                }
                return acc;
            };
            const int32x4_t acc0 = half_dot(a0_lo, b0_lo, a0_hi, b0_hi, 0,  u0, u2);
            const int32x4_t acc1 = half_dot(a1_lo, b1_lo, a1_hi, b1_hi, 16, u1, u3);
            const int64_t dot = vaddvq_s64(vpadalq_s32(vpaddlq_s32(acc0), acc1));
            out = asr64_8(dot + 128);
            if constexpr (PatternVer == 3 && std::is_same_v<L2HeadT, DualScreluL2Table>) {
                if (l2_head != nullptr && l2_head->enabled != 0u) {
                    out += eval_ds32_l2_head_neon(l2_head->stages[st], u0, u1, u2, u3);
                }
            } else {
                (void)l2_head; (void)use_l2; (void)vzero8;
            }
        }
        if (ds.use_exact_mob != 0u) {
            const int mdiff = 32 + static_cast<int>(my_mob) - static_cast<int>(opp_mob);
            out += static_cast<int32_t>(sd.lin_mymob[my_mob])
                 + static_cast<int32_t>(sd.lin_oppmob[opp_mob])
                 + static_cast<int32_t>(sd.lin_mob_diff[mdiff]);
        }
        return out;
    }
private:

    inline int16_t eval_linear_from_regs(int ply, const uint16x8_t v[kNumNeonRegs], uint8_t disc_p) const noexcept {
        const int st_id = stage_idx(ply);
        const auto& tab = active_stage(st_id);
        if constexpr (PatternVer >= 3) {
            const StageMetaV3* mp = (PatternVer == 3 && !CanonD4)
                ? &stage_meta_v3_[static_cast<size_t>(st_id)]
                : nullptr;
            const int32_t total_q3 = v3_linear_q3_from_regs(tab, v, disc_p, mp);
            return static_cast<int16_t>(std::clamp<int32_t>(asr32<3>(total_q3 + 4), -SCORE_MAX, SCORE_MAX));
        } else {
            const int16_t* wp = tab.w;
            const uint64x2_t q0 = vreinterpretq_u64_u16(v[0]);
            const uint64x2_t q1 = vreinterpretq_u64_u16(v[1]);
            const uint64x2_t q2 = vreinterpretq_u64_u16(v[2]);
            const uint64x2_t q3 = vreinterpretq_u64_u16(v[3]);
            const uint64x2_t q4 = vreinterpretq_u64_u16(v[4]);
            const uint64x2_t q5 = vreinterpretq_u64_u16(v[5]);
            const uint64x2_t q6 = vreinterpretq_u64_u16(v[6]);
            const uint64x2_t q7 = vreinterpretq_u64_u16(v[7]);

            const int32_t g0    = sum4_same_type(wp + kTypeOff[0],  vgetq_lane_u64(q0, 0)) + sum4_same_type(wp + kTypeOff[1],  vgetq_lane_u64(q0, 1));
            const int32_t g7_hi = sum4_same_type(wp + kTypeOff[15], vgetq_lane_u64(q7, 1));
            const int32_t g1    = sum4_same_type(wp + kTypeOff[2],  vgetq_lane_u64(q1, 0)) + sum4_same_type(wp + kTypeOff[3],  vgetq_lane_u64(q1, 1));
            const int32_t g2    = sum4_same_type(wp + kTypeOff[4],  vgetq_lane_u64(q2, 0)) + sum4_same_type(wp + kTypeOff[4],  vgetq_lane_u64(q2, 1));
            const int32_t g3    = sum4_same_type(wp + kTypeOff[5],  vgetq_lane_u64(q3, 0)) + sum4_same_type(wp + kTypeOff[6],  vgetq_lane_u64(q3, 1));
            const int32_t g4    = sum4_same_type(wp + kTypeOff[7],  vgetq_lane_u64(q4, 0)) + sum4_same_type(wp + kTypeOff[8],  vgetq_lane_u64(q4, 1));
            const int32_t g5    = sum4_same_type(wp + kTypeOff[9],  vgetq_lane_u64(q5, 0)) + sum4_split22(wp + kTypeOff[10], wp + kTypeOff[11], vgetq_lane_u64(q5, 1));
            const int32_t g6    = sum4_same_type(wp + kTypeOff[12], vgetq_lane_u64(q6, 0)) + sum4_same_type(wp + kTypeOff[13], vgetq_lane_u64(q6, 1));
            const int32_t g7_lo = sum4_same_type(wp + kTypeOff[14], vgetq_lane_u64(q7, 0));
            const int32_t g7    = g7_lo + g7_hi;

            int32_t total_q3 = tab.linear_bias + ((g0 + g1) + (g2 + g3)) + ((g4 + g5) + (g6 + g7));
            if constexpr (kHasSurplus) {
                total_q3 += static_cast<int32_t>(tab.surplus[disc_p]);
            } else {
                (void)disc_p;
            }
            return static_cast<int16_t>(std::clamp<int32_t>(asr32<3>(total_q3 + 4), -SCORE_MAX, SCORE_MAX));
        }
    }

public:
    __attribute__((noinline))
    int16_t eval_score_from_regs_slow(int ply, const uint16x8_t v[kNumNeonRegs],
                                      uint8_t disc_p, uint8_t disc_o,
                                      uint64_t P, uint64_t O,
                                      uint8_t pmask,
                                      uint64_t pre_my_moves) const noexcept {
        const int st_id = stage_idx(ply);
        const auto& tab = active_stage(st_id);
        if constexpr (PatternVer >= 3) {
            const bool use_ds   = use_nl_head_ && weights_->has_dual_screlu();
            const bool use_fm8  = use_nl_head_ && !use_ds && weights_->has_folded_fm8();
            const bool use_fm16 = use_nl_head_ && !use_ds && !use_fm8 && weights_->has_folded_fm16();
            const bool use_fm   = use_ds || use_fm8 || use_fm16;
            int32_t total_q3 = 0;
            if constexpr (kHasQuadBilinear) {
                total_q3 = (use_nl_head_ && !use_fm && tab.qb_enabled)
                    ? v3_linear_and_qb_q3_from_regs(tab, v, pmask, disc_p, disc_o)
                    : v3_linear_q3_from_regs(tab, v, disc_p);
            } else {
                (void)disc_o;
                total_q3 = v3_linear_q3_from_regs(tab, v, disc_p);
            }
            if (use_fm) {
                const uint64_t q0_lo = vgetq_lane_u64(vreinterpretq_u64_u16(v[0]), 0);
                if (use_ds) {
                    auto pref_ds = [&](const auto& ds) noexcept {
                        __builtin_prefetch(ds.v_pat[0][fm_idx_lr5(static_cast<uint16_t>(q0_lo))], 0, 1);
                        __builtin_prefetch(ds.v_pat[0][fm_idx_lr5(static_cast<uint16_t>(q0_lo >> 16))], 0, 1);
                        __builtin_prefetch(ds.v_pat[0][fm_idx_lr5(static_cast<uint16_t>(q0_lo >> 32))], 0, 1);
                        __builtin_prefetch(ds.v_pat[0][fm_idx_lr5(static_cast<uint16_t>(q0_lo >> 48))], 0, 1);
                    };
                    if (weights_->has_dual_screlu_p10()) {
                        // DS32-P10 uses D4-canonical LUTs inside eval_ds32_p10_pure_q3_from_regs; do not touch ds_table[0]
                    } else if (weights_->has_dual_screlu32()) {
                        if (!(rt_v3_ && !rt_v3_->ds32.empty())) {
                            pref_ds(weights_->ds_table32[0]);
                        }
                    } else {
                        pref_ds(weights_->ds_table[0]);
                    }
                } else if (use_fm8) {
                    const auto& fm8 = weights_->fm_table[0];
                    __builtin_prefetch(fm8.v_pat[0][fm_idx_lr5(static_cast<uint16_t>(q0_lo))], 0, 1);
                    __builtin_prefetch(fm8.v_pat[0][fm_idx_lr5(static_cast<uint16_t>(q0_lo >> 16))], 0, 1);
                    __builtin_prefetch(fm8.v_pat[0][fm_idx_lr5(static_cast<uint16_t>(q0_lo >> 32))], 0, 1);
                    __builtin_prefetch(fm8.v_pat[0][fm_idx_lr5(static_cast<uint16_t>(q0_lo >> 48))], 0, 1);
                } else {
                    const auto& fm16 = weights_->fm_table[0];
                    __builtin_prefetch(fm16.v_pat[0][fm_idx_lr5(static_cast<uint16_t>(q0_lo))], 0, 1);
                    __builtin_prefetch(fm16.v_pat[0][fm_idx_lr5(static_cast<uint16_t>(q0_lo >> 16))], 0, 1);
                    __builtin_prefetch(fm16.v_pat[0][fm_idx_lr5(static_cast<uint16_t>(q0_lo >> 32))], 0, 1);
                    __builtin_prefetch(fm16.v_pat[0][fm_idx_lr5(static_cast<uint16_t>(q0_lo >> 48))], 0, 1);
                }
            }
            uint8_t pot_idx = 32u, stab_idx = 16u;
            compute_pot_and_estab_idx_neon(P, O, pot_idx, stab_idx);
            total_q3 += static_cast<int32_t>(tab.parity_lut[pmask])
                      + static_cast<int32_t>(tab.potmob_diff[pot_idx])
                      + static_cast<int32_t>(tab.edge_stab_diff[stab_idx]);
            if (use_ds) {
                auto run_ds = [&](const auto& ds) noexcept -> int32_t {
                    uint8_t my_mob = 0u, opp_mob = 0u;
                    if (ds.use_exact_mob != 0u) {
                        const uint64_t my_mv = (pre_my_moves != ~0ULL) ? pre_my_moves : bb::get_moves(P, O);
                        my_mob  = mob_idx(my_mv);
                        opp_mob = mob_idx(bb::get_moves(O, P));
                    }
                    return eval_dual_screlu_q3_from_regs(
                        ds, st_id, v, disc_p, pmask, pot_idx, stab_idx, my_mob, opp_mob,
                        weights_->ds_pat_ext_ptr(), weights_->ds_l2_ptr());
                };
                if (weights_->has_dual_screlu_p10()) {
                    const auto& ds = weights_->ds_p10_table[0];
                    if (ds.stage_enabled[st_id] != 0u) {
                        uint8_t my_mob = 0u, opp_mob = 0u;
                        if (ds.use_exact_mob != 0u) {
                            const uint64_t my_mv = (pre_my_moves != ~0ULL) ? pre_my_moves : bb::get_moves(P, O);
                            my_mob  = mob_idx(my_mv);
                            opp_mob = mob_idx(bb::get_moves(O, P));
                        }
                        if (rt_v3_ && rt_v3_->p10_luts) {
                            total_q3 += eval_ds32_p10_pure_q3_from_regs(
                                ds, st_id, v[0], v[1], v[4], v[5], v[6], *rt_v3_->p10_luts,
                                pack_ds_meta(disc_p, pmask, pot_idx, stab_idx, my_mob, opp_mob, true));
                        } else {
                            alignas(16) uint16_t eff_tmp[kNumPatterns];
                            for (int k = 0; k < kNumNeonRegs; ++k) vst1q_u16(eff_tmp + k * 8, v[k]);
                            total_q3 += eval_ds32_p10_q3_from_eff(
                                ds, st_id, eff_tmp, disc_p, pmask, pot_idx, stab_idx, my_mob, opp_mob);
                        }
                    }
                } else if (weights_->has_dual_screlu32()) {
                    if (rt_v3_ && !rt_v3_->ds32.empty()) {
                        const auto& ds = rt_v3_->ds32[0];
                        if (ds.stage_enabled[st_id] != 0u) {
                            const auto* l2p = weights_->ds_l2_ptr();
                            if (l2p != nullptr) {
                                total_q3 += eval_ds32_l2_pure_q3_from_regs<true>(
                                    ds, *l2p, st_id,
                                    vreinterpretq_u64_u16(v[0]), vreinterpretq_u64_u16(v[1]),
                                    vreinterpretq_u64_u16(v[4]), vreinterpretq_u64_u16(v[5]),
                                    pack_ds_meta(disc_p, pmask, pot_idx, stab_idx, 0u, 0u, true),
                                    P, O, pre_my_moves);
                            } else {
                                total_q3 += eval_ds32_pure_q3_from_regs<true>(
                                    ds, st_id,
                                    vreinterpretq_u64_u16(v[0]), vreinterpretq_u64_u16(v[1]),
                                    vreinterpretq_u64_u16(v[4]), vreinterpretq_u64_u16(v[5]),
                                    pack_ds_meta(disc_p, pmask, pot_idx, stab_idx, 0u, 0u, true),
                                    P, O, pre_my_moves);
                            }
                        }
                    } else {
                        total_q3 += run_ds(weights_->ds_table32[0]);
                    }
                } else {
                    total_q3 += run_ds(weights_->ds_table[0]);
                }
            } else if (use_fm8) {
                total_q3 += eval_folded_fm_q3_from_regs(
                    weights_->fm_table[0], st_id, v, disc_p, pmask, pot_idx, stab_idx,
                    weights_->fm_v2_ptr8());
            } else if (use_fm16) {
                total_q3 += eval_folded_fm_q3_from_regs(
                    weights_->fm_table[0], st_id, v, disc_p, pmask, pot_idx, stab_idx,
                    weights_->fm_v2_ptr16());
            }
            return static_cast<int16_t>(std::clamp<int32_t>(asr32<3>(total_q3 + 4), -SCORE_MAX, SCORE_MAX));
        } else {
            (void)disc_o; (void)P; (void)O; (void)pmask; (void)pre_my_moves;
            const int16_t* wp = tab.w;
            const uint64x2_t q0 = vreinterpretq_u64_u16(v[0]);
            const uint64x2_t q1 = vreinterpretq_u64_u16(v[1]);
            const uint64x2_t q2 = vreinterpretq_u64_u16(v[2]);
            const uint64x2_t q3 = vreinterpretq_u64_u16(v[3]);
            const uint64x2_t q4 = vreinterpretq_u64_u16(v[4]);
            const uint64x2_t q5 = vreinterpretq_u64_u16(v[5]);
            const uint64x2_t q6 = vreinterpretq_u64_u16(v[6]);
            const uint64x2_t q7 = vreinterpretq_u64_u16(v[7]);

            const int32_t g0    = sum4_same_type(wp + kTypeOff[0],  vgetq_lane_u64(q0, 0)) + sum4_same_type(wp + kTypeOff[1],  vgetq_lane_u64(q0, 1));
            const int32_t g7_hi = sum4_same_type(wp + kTypeOff[15], vgetq_lane_u64(q7, 1));
            const int32_t g1    = sum4_same_type(wp + kTypeOff[2],  vgetq_lane_u64(q1, 0)) + sum4_same_type(wp + kTypeOff[3],  vgetq_lane_u64(q1, 1));
            const int32_t g2    = sum4_same_type(wp + kTypeOff[4],  vgetq_lane_u64(q2, 0)) + sum4_same_type(wp + kTypeOff[4],  vgetq_lane_u64(q2, 1));
            const int32_t g3    = sum4_same_type(wp + kTypeOff[5],  vgetq_lane_u64(q3, 0)) + sum4_same_type(wp + kTypeOff[6],  vgetq_lane_u64(q3, 1));
            const int32_t g4    = sum4_same_type(wp + kTypeOff[7],  vgetq_lane_u64(q4, 0)) + sum4_same_type(wp + kTypeOff[8],  vgetq_lane_u64(q4, 1));
            const int32_t g5    = sum4_same_type(wp + kTypeOff[9],  vgetq_lane_u64(q5, 0)) + sum4_split22(wp + kTypeOff[10], wp + kTypeOff[11], vgetq_lane_u64(q5, 1));
            const int32_t g6    = sum4_same_type(wp + kTypeOff[12], vgetq_lane_u64(q6, 0)) + sum4_same_type(wp + kTypeOff[13], vgetq_lane_u64(q6, 1));
            const int32_t g7_lo = sum4_same_type(wp + kTypeOff[14], vgetq_lane_u64(q7, 0));
            const int32_t g7    = g7_lo + g7_hi;

            int32_t total_q3 = tab.linear_bias + ((g0 + g1) + (g2 + g3)) + ((g4 + g5) + (g6 + g7));
            if constexpr (kHasSurplus) {
                total_q3 += static_cast<int32_t>(tab.surplus[disc_p]);
            } else {
                (void)disc_p;
            }
            if (use_nl_head_ && tab.nl_enabled) {
                const int32x4_t vg0 = {g0, g1, g2, g3};
                const int32x4_t vg1 = {g4, g5, g6, g7};
                total_q3 += eval_nl_head_neon(tab, vg0, vg1);
            }
            return static_cast<int16_t>(std::clamp<int32_t>(asr32<3>(total_q3 + 4), -SCORE_MAX, SCORE_MAX));
        }
    }

    inline int16_t eval_score_from_regs(int ply, const uint16x8_t v[kNumNeonRegs],
                                        uint8_t disc_p, uint8_t disc_o,
                                        uint64_t P, uint64_t O,
                                        uint8_t pmask,
                                        uint64_t pre_my_moves = ~0ULL) const noexcept {
        if constexpr (PatternVer == 3 && !CanonD4) {
            if (ds32_pure_ptr_ != nullptr) {
                const int st_id = stage_idx(ply);
                const auto& tab = active_stage(st_id);
                const StageMetaV3& meta = stage_meta_v3_[static_cast<size_t>(st_id)];
                int32_t total_q3 = v3_linear_q3_from_regs(tab, v, disc_p, &meta);
                uint8_t pot_idx = 32u, stab_idx = 16u;
                compute_pot_and_estab_idx_neon(P, O, pot_idx, stab_idx);
                total_q3 += static_cast<int32_t>(meta.parity_lut[pmask])
                          + static_cast<int32_t>(meta.potmob_diff[pot_idx])
                          + static_cast<int32_t>(meta.edge_stab_diff[stab_idx]);
                if (((ds32_stage_mask_ >> st_id) & 1ULL) != 0ULL) {
                    if (__builtin_expect(ds32_l2_ptr_ != nullptr, 0)) {
                        total_q3 += eval_ds32_l2_pure_q3_from_regs<true>(
                            *ds32_pure_ptr_, *ds32_l2_ptr_, st_id,
                            vreinterpretq_u64_u16(v[0]), vreinterpretq_u64_u16(v[1]),
                            vreinterpretq_u64_u16(v[4]), vreinterpretq_u64_u16(v[5]),
                            pack_ds_meta(disc_p, pmask, pot_idx, stab_idx, 0u, 0u, ds32_has_lin_mob_),
                            P, O, pre_my_moves);
                    } else {
                        total_q3 += eval_ds32_pure_q3_from_regs<true>(
                            *ds32_pure_ptr_, st_id,
                            vreinterpretq_u64_u16(v[0]), vreinterpretq_u64_u16(v[1]),
                            vreinterpretq_u64_u16(v[4]), vreinterpretq_u64_u16(v[5]),
                            pack_ds_meta(disc_p, pmask, pot_idx, stab_idx, 0u, 0u, ds32_has_lin_mob_),
                            P, O, pre_my_moves);
                    }
                }
                return static_cast<int16_t>(std::clamp<int32_t>(asr32<3>(total_q3 + 4), -SCORE_MAX, SCORE_MAX));
            }
        }
        return eval_score_from_regs_slow(ply, v, disc_p, disc_o, P, O, pmask, pre_my_moves);
    }

    __attribute__((noinline))
    int16_t eval_score_from_regs_lazy_slow(int ply, const uint16x8_t v[kNumNeonRegs],
                                           uint8_t disc_p, uint8_t disc_o,
                                           uint64_t P, uint64_t O,
                                           uint8_t pmask,
                                           int alpha, int beta, int fg_margin,
                                           bool& out_lazy_hit,
                                           uint64_t pre_my_moves) const noexcept {
        if constexpr (PatternVer >= 3) {
            const bool use_ds   = use_nl_head_ && weights_->has_dual_screlu();
            const bool use_fm8  = use_nl_head_ && !use_ds && weights_->has_folded_fm8();
            const bool use_fm16 = use_nl_head_ && !use_ds && !use_fm8 && weights_->has_folded_fm16();
            if (use_ds || use_fm8 || use_fm16) {
                const int st_id = stage_idx(ply);
                const auto& tab = active_stage(st_id);
                int32_t total_q3 = v3_linear_q3_from_regs(tab, v, disc_p);
                const int32_t safe_margin = std::max(0, fg_margin);
                const int32_t pat_sc = std::clamp<int32_t>(asr32<3>(total_q3 + 4), -SCORE_MAX, SCORE_MAX);
                const int32_t glob_pad = stage_max_glob_units_[static_cast<size_t>(st_id)];
                if (pat_sc >= beta + safe_margin + glob_pad || pat_sc <= alpha - safe_margin - glob_pad) {
                    out_lazy_hit = true;
                    return static_cast<int16_t>(pat_sc);
                }
                uint8_t pot_idx = 32u, stab_idx = 16u;
                compute_pot_and_estab_idx_neon(P, O, pot_idx, stab_idx);
                total_q3 += static_cast<int32_t>(tab.parity_lut[pmask])
                          + static_cast<int32_t>(tab.potmob_diff[pot_idx])
                          + static_cast<int32_t>(tab.edge_stab_diff[stab_idx]);
                const int32_t lin_sc = std::clamp<int32_t>(asr32<3>(total_q3 + 4), -SCORE_MAX, SCORE_MAX);
                if (lin_sc >= beta + safe_margin || lin_sc <= alpha - safe_margin) {
                    out_lazy_hit = true;
                    return static_cast<int16_t>(lin_sc);
                }
                out_lazy_hit = false;
                if (use_ds) {
                    auto run_ds = [&](const auto& ds) noexcept -> int32_t {
                        uint8_t my_mob = 0u, opp_mob = 0u;
                        if (ds.use_exact_mob != 0u) {
                            const uint64_t my_mv = (pre_my_moves != ~0ULL) ? pre_my_moves : bb::get_moves(P, O);
                            my_mob  = mob_idx(my_mv);
                            opp_mob = mob_idx(bb::get_moves(O, P));
                        }
                        return eval_dual_screlu_q3_from_regs(
                            ds, st_id, v, disc_p, pmask, pot_idx, stab_idx, my_mob, opp_mob,
                            weights_->ds_pat_ext_ptr(), weights_->ds_l2_ptr());
                    };
                    if (weights_->has_dual_screlu_p10()) {
                        const auto& ds = weights_->ds_p10_table[0];
                        if (ds.stage_enabled[st_id] != 0u) {
                            uint8_t my_mob = 0u, opp_mob = 0u;
                            if (ds.use_exact_mob != 0u) {
                                const uint64_t my_mv = (pre_my_moves != ~0ULL) ? pre_my_moves : bb::get_moves(P, O);
                                my_mob  = mob_idx(my_mv);
                                opp_mob = mob_idx(bb::get_moves(O, P));
                            }
                            if (rt_v3_ && rt_v3_->p10_luts) {
                                total_q3 += eval_ds32_p10_pure_q3_from_regs(
                                    ds, st_id, v[0], v[1], v[4], v[5], v[6], *rt_v3_->p10_luts,
                                    pack_ds_meta(disc_p, pmask, pot_idx, stab_idx, my_mob, opp_mob, true));
                            } else {
                                alignas(16) uint16_t eff_tmp[kNumPatterns];
                                for (int k = 0; k < kNumNeonRegs; ++k) vst1q_u16(eff_tmp + k * 8, v[k]);
                                total_q3 += eval_ds32_p10_q3_from_eff(
                                    ds, st_id, eff_tmp, disc_p, pmask, pot_idx, stab_idx, my_mob, opp_mob);
                            }
                        }
                    } else if (weights_->has_dual_screlu32()) {
                        if (rt_v3_ && !rt_v3_->ds32.empty()) {
                            const auto& ds = rt_v3_->ds32[0];
                            if (ds.stage_enabled[st_id] != 0u) {
                                const auto* l2p = weights_->ds_l2_ptr();
                                if (l2p != nullptr) {
                                    total_q3 += eval_ds32_l2_pure_q3_from_regs<true>(
                                        ds, *l2p, st_id,
                                        vreinterpretq_u64_u16(v[0]), vreinterpretq_u64_u16(v[1]),
                                        vreinterpretq_u64_u16(v[4]), vreinterpretq_u64_u16(v[5]),
                                        pack_ds_meta(disc_p, pmask, pot_idx, stab_idx, 0u, 0u, true),
                                        P, O, pre_my_moves);
                                } else {
                                    total_q3 += eval_ds32_pure_q3_from_regs<true>(
                                        ds, st_id,
                                        vreinterpretq_u64_u16(v[0]), vreinterpretq_u64_u16(v[1]),
                                        vreinterpretq_u64_u16(v[4]), vreinterpretq_u64_u16(v[5]),
                                        pack_ds_meta(disc_p, pmask, pot_idx, stab_idx, 0u, 0u, true),
                                        P, O, pre_my_moves);
                                }
                            }
                        } else {
                            total_q3 += run_ds(weights_->ds_table32[0]);
                        }
                    } else {
                        total_q3 += run_ds(weights_->ds_table[0]);
                    }
                } else if (use_fm8) {
                    total_q3 += eval_folded_fm_q3_from_regs(
                        weights_->fm_table[0], st_id, v, disc_p, pmask, pot_idx, stab_idx,
                        weights_->fm_v2_ptr8());
                } else {
                    total_q3 += eval_folded_fm_q3_from_regs(
                        weights_->fm_table[0], st_id, v, disc_p, pmask, pot_idx, stab_idx,
                        weights_->fm_v2_ptr16());
                }
                return static_cast<int16_t>(std::clamp<int32_t>(asr32<3>(total_q3 + 4), -SCORE_MAX, SCORE_MAX));
            }
        }
        (void)alpha; (void)beta; (void)fg_margin;
        out_lazy_hit = false;
        return eval_score_from_regs(ply, v, disc_p, disc_o, P, O, pmask, pre_my_moves);
    }
private:

    // Phase E34-A: Lazy-NL FastGate (NEON) — skips 531 KiB NL head on out-of-window NWS leaves
    inline int16_t eval_score_from_regs_lazy(int ply, const uint16x8_t v[kNumNeonRegs],
                                             uint8_t disc_p, uint8_t disc_o,
                                             uint64_t P, uint64_t O,
                                             uint8_t pmask,
                                             int alpha, int beta, int fg_margin,
                                             bool& out_lazy_hit,
                                             uint64_t pre_my_moves = ~0ULL) const noexcept {
        if constexpr (PatternVer == 3 && !CanonD4) {
            if (ds32_pure_ptr_ != nullptr) {
                const int st_id = stage_idx(ply);
                const auto& tab = active_stage(st_id);
                const StageMetaV3& meta = stage_meta_v3_[static_cast<size_t>(st_id)];
                int32_t total_q3 = v3_linear_q3_from_regs(tab, v, disc_p, &meta);
                const int32_t safe_margin = std::max(0, fg_margin);
                const int32_t pat_sc = std::clamp<int32_t>(asr32<3>(total_q3 + 4), -SCORE_MAX, SCORE_MAX);
                const int32_t glob_pad = meta.glob_pad;
                if (pat_sc >= beta + safe_margin + glob_pad || pat_sc <= alpha - safe_margin - glob_pad) {
                    out_lazy_hit = true;
                    return static_cast<int16_t>(pat_sc);
                }
                uint8_t pot_idx = 32u, stab_idx = 16u;
                compute_pot_and_estab_idx_neon(P, O, pot_idx, stab_idx);
                total_q3 += static_cast<int32_t>(meta.parity_lut[pmask])
                          + static_cast<int32_t>(meta.potmob_diff[pot_idx])
                          + static_cast<int32_t>(meta.edge_stab_diff[stab_idx]);
                const int32_t lin_sc = std::clamp<int32_t>(asr32<3>(total_q3 + 4), -SCORE_MAX, SCORE_MAX);
                if (lin_sc >= beta + safe_margin || lin_sc <= alpha - safe_margin) {
                    out_lazy_hit = true;
                    return static_cast<int16_t>(lin_sc);
                }
                out_lazy_hit = false;
                if (((ds32_stage_mask_ >> st_id) & 1ULL) != 0ULL) {
                    if (__builtin_expect(ds32_l2_ptr_ != nullptr, 0)) {
                        total_q3 += eval_ds32_l2_pure_q3_from_regs<true>(
                            *ds32_pure_ptr_, *ds32_l2_ptr_, st_id,
                            vreinterpretq_u64_u16(v[0]), vreinterpretq_u64_u16(v[1]),
                            vreinterpretq_u64_u16(v[4]), vreinterpretq_u64_u16(v[5]),
                            pack_ds_meta(disc_p, pmask, pot_idx, stab_idx, 0u, 0u, ds32_has_lin_mob_),
                            P, O, pre_my_moves);
                    } else {
                        total_q3 += eval_ds32_pure_q3_from_regs<true>(
                            *ds32_pure_ptr_, st_id,
                            vreinterpretq_u64_u16(v[0]), vreinterpretq_u64_u16(v[1]),
                            vreinterpretq_u64_u16(v[4]), vreinterpretq_u64_u16(v[5]),
                            pack_ds_meta(disc_p, pmask, pot_idx, stab_idx, 0u, 0u, ds32_has_lin_mob_),
                            P, O, pre_my_moves);
                    }
                }
                return static_cast<int16_t>(std::clamp<int32_t>(asr32<3>(total_q3 + 4), -SCORE_MAX, SCORE_MAX));
            }
        }
        return eval_score_from_regs_lazy_slow(ply, v, disc_p, disc_o, P, O, pmask, alpha, beta, fg_margin, out_lazy_hit, pre_my_moves);
    }
#endif
