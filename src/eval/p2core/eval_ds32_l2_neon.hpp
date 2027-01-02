// Responsibility: DS32-L2 (64->16->1) ARMv8.2 sdot head & zero-stack-arg leaf kernel.
// Included inside class P2CoreEvalBase; complete member functions only.

public:
#if defined(__ARM_NEON) || defined(__aarch64__)
    // ARMv8.2 sdot (or NEON fallback) 2nd hidden layer head: u[64] (Q7) -> 16 (SCReLU Q10) -> 1 (Q10=q3)
    __attribute__((always_inline))
    static inline int32_t eval_ds32_l2_head_neon(const DualScreluL2Stage& l2s,
                                                 int8x16_t u0, int8x16_t u1,
                                                 int8x16_t u2, int8x16_t u3) noexcept {
        auto eval4 = [&](int j0) noexcept -> int32x4_t {
            const int8_t* w0 = l2s.w1[j0 + 0];
            const int8_t* w1 = l2s.w1[j0 + 1];
            const int8_t* w2 = l2s.w1[j0 + 2];
            const int8_t* w3 = l2s.w1[j0 + 3];
#if defined(__ARM_FEATURE_DOTPROD)
            int32x4_t a0 = vdupq_n_s32(0), a1 = vdupq_n_s32(0), a2 = vdupq_n_s32(0), a3 = vdupq_n_s32(0);
            a0 = vdotq_s32(a0, vld1q_s8(w0 +  0), u0); a1 = vdotq_s32(a1, vld1q_s8(w1 +  0), u0);
            a2 = vdotq_s32(a2, vld1q_s8(w2 +  0), u0); a3 = vdotq_s32(a3, vld1q_s8(w3 +  0), u0);
            a0 = vdotq_s32(a0, vld1q_s8(w0 + 16), u1); a1 = vdotq_s32(a1, vld1q_s8(w1 + 16), u1);
            a2 = vdotq_s32(a2, vld1q_s8(w2 + 16), u1); a3 = vdotq_s32(a3, vld1q_s8(w3 + 16), u1);
            a0 = vdotq_s32(a0, vld1q_s8(w0 + 32), u2); a1 = vdotq_s32(a1, vld1q_s8(w1 + 32), u2);
            a2 = vdotq_s32(a2, vld1q_s8(w2 + 32), u2); a3 = vdotq_s32(a3, vld1q_s8(w3 + 32), u2);
            a0 = vdotq_s32(a0, vld1q_s8(w0 + 48), u3); a1 = vdotq_s32(a1, vld1q_s8(w1 + 48), u3);
            a2 = vdotq_s32(a2, vld1q_s8(w2 + 48), u3); a3 = vdotq_s32(a3, vld1q_s8(w3 + 48), u3);
            const int32x4_t z2_dot = vpaddq_s32(vpaddq_s32(a0, a1), vpaddq_s32(a2, a3));
#else
            auto dot64 = [&](const int8_t* w) noexcept -> int32_t {
                int16x8_t s0 = vmull_s8(vget_low_s8(vld1q_s8(w +  0)), vget_low_s8(u0));
                int16x8_t s1 = vmull_high_s8(vld1q_s8(w +  0), u0);
                s0 = vmlal_s8(s0, vget_low_s8(vld1q_s8(w + 16)), vget_low_s8(u1));
                s1 = vmlal_high_s8(s1, vld1q_s8(w + 16), u1);
                int32x4_t a = vpadalq_s16(vpaddlq_s16(s0), s1);
                int16x8_t s2 = vmull_s8(vget_low_s8(vld1q_s8(w + 32)), vget_low_s8(u2));
                int16x8_t s3 = vmull_high_s8(vld1q_s8(w + 32), u2);
                s2 = vmlal_s8(s2, vget_low_s8(vld1q_s8(w + 48)), vget_low_s8(u3));
                s3 = vmlal_high_s8(s3, vld1q_s8(w + 48), u3);
                a = vpadalq_s16(vpadalq_s16(a, s2), s3);
                return vaddvq_s32(a);
            };
            const int32_t tmp[4] = { dot64(w0), dot64(w1), dot64(w2), dot64(w3) };
            const int32x4_t z2_dot = vld1q_s32(tmp);
#endif
            const int32x4_t z2    = vaddq_s32(z2_dot, vld1q_s32(l2s.b1 + j0));
            const int32x4_t z2_cl = vmaxq_s32(vaddq_s32(z2, vdupq_n_s32(64)), vdupq_n_s32(0));
            const int32x4_t c2    = vminq_s32(vshrq_n_s32(z2_cl, 7), vdupq_n_s32(256));
            return vshrq_n_s32(vaddq_s32(vmulq_s32(c2, c2), vdupq_n_s32(2)), 2);
        };
        const int16x8_t a2_lo = vcombine_s16(vmovn_s32(eval4(0)), vmovn_s32(eval4(4)));
        const int16x8_t a2_hi = vcombine_s16(vmovn_s32(eval4(8)), vmovn_s32(eval4(12)));
        const int16x8_t w2_lo = vld1q_s16(l2s.w2 + 0);
        const int16x8_t w2_hi = vld1q_s16(l2s.w2 + 8);
        const int32x4_t p0 = vmull_s16(vget_low_s16(w2_lo), vget_low_s16(a2_lo));
        const int32x4_t p1 = vmull_high_s16(w2_lo, a2_lo);
        const int32x4_t p2 = vmull_s16(vget_low_s16(w2_hi), vget_low_s16(a2_hi));
        const int32x4_t p3 = vmull_high_s16(w2_hi, a2_hi);
        int64x2_t sum64 = vpadalq_s32(vpaddlq_s32(p0), p1);
        sum64 = vpadalq_s32(vpadalq_s32(sum64, p2), p3);
        return asr64_10(vaddvq_s64(sum64) + 512);
    }

    // Isolated zero-stack-arg leaf kernel for DS32-L2 (7 GPR + 4 SIMD args, bl == 0, sdot 2nd layer)
    template <bool CenterFirst = true>
    __attribute__((noinline))
    static int32_t eval_ds32_l2_pure_q3_from_regs(const DualScreluTable32& ds,
                                                  const DualScreluL2Table& l2,
                                                  int st,
                                                  uint64x2_t q0,
                                                  uint64x2_t q1,
                                                  uint64x2_t q4,
                                                  uint64x2_t q5,
                                                  uint64_t packed_meta,
                                                  uint64_t cP = 0ULL,
                                                  uint64_t cO = 0ULL,
                                                  uint64_t pre_my_moves = ~0ULL) noexcept {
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

        const int16x8_t vmin   = vdupq_n_s16(-1024);
        const int16x8_t vmax   = vdupq_n_s16(1024);
        const int16x8_t vzero  = vdupq_n_s16(0);
        const int8x16_t vzero8 = vdupq_n_s8(0);
        int8x16_t u0, u1, u2, u3;

        auto half_dot_l2 = [&](int16x8_t a_lo, int16x8_t b_lo,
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
            const int8x16_t mag = vcombine_s8(vqrshrn_n_s16(sq_lo, 8), vqrshrn_n_s16(sq_hi, 8));
            const uint8x16_t ge_b = vcombine_u8(vmovn_u16(ge_lo), vmovn_u16(ge_hi));
            out_pos = vbslq_s8(ge_b, mag, vzero8);
            out_neg = vbslq_s8(ge_b, vzero8, mag);
            const int16x8_t w_lo_e = vbslq_s16(ge_lo, vld1q_s16(sd.w_pos + off),     vld1q_s16(sd.w_neg + off));
            const int16x8_t w_hi_e = vbslq_s16(ge_hi, vld1q_s16(sd.w_pos + off + 8), vld1q_s16(sd.w_neg + off + 8));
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
        const int32x4_t acc0 = half_dot_l2(a0_lo, b0_lo, a0_hi, b0_hi, 0,  u0, u2);
        const int32x4_t acc1 = half_dot_l2(a1_lo, b1_lo, a1_hi, b1_hi, 16, u1, u3);
        const int64x2_t sum64 = vpadalq_s32(vpaddlq_s32(acc0), acc1);
        const int64_t dot = vaddvq_s64(sum64);
        int32_t out = asr64_8(dot + 128) + eval_ds32_l2_head_neon(l2.stages[st], u0, u1, u2, u3);
        if (has_lin_mob && ds.use_exact_mob != 0u) {
            const int mdiff_i = static_cast<int>(my_mob) - static_cast<int>(opp_mob) + 32;
            out += static_cast<int32_t>(sd.lin_mymob[my_mob])
                 + static_cast<int32_t>(sd.lin_oppmob[opp_mob])
                 + static_cast<int32_t>(sd.lin_mob_diff[mdiff_i]);
        }
        return out;
    }
#endif
