// Responsibility: Phase E55-A 1-Bank D4-canonical 10-pattern DS32-P10 scalar & ARM64 NEON kernels.
// Included inside class P2CoreEvalBase; complete #if/#endif-balanced member functions only.

public:
    __attribute__((always_inline)) static inline uint32_t fast_mod_2187(uint16_t x) noexcept {
        // Exact for all x in [0, 19682]: floor(x / 2187) == (x * 61371) >> 27
        const uint32_t ux = static_cast<uint32_t>(x);
        const uint32_t q  = (ux * 61371u) >> 27;
        return ux - q * 2187u;
    }

    static inline int32_t eval_ds32_p10_q3_from_eff(const DualScreluP10Table& ds,
                                                    int st,
                                                    const uint16_t eff[kNumPatterns],
                                                    uint8_t disc_p,
                                                    uint8_t pmask,
                                                    uint8_t pot_idx,
                                                    uint8_t stab_idx,
                                                    uint8_t my_mob = 0u,
                                                    uint8_t opp_mob = 0u) noexcept {
        if constexpr (PatternVer != 3) {
            (void)ds; (void)st; (void)eff; (void)disc_p; (void)pmask;
            (void)pot_idx; (void)stab_idx; (void)my_mob; (void)opp_mob;
            return 0;
        } else {
            if (ds.stage_enabled[st] == 0u) return 0;
            const auto& luts = p10_canon_luts();
            const auto& sd   = ds.stages[st];
            int32_t s_acc[32];
            for (int f = 0; f < 32; ++f) s_acc[f] = static_cast<int32_t>(sd.bias[f]);

            auto add_row = [&](const int8_t* p) noexcept {
                for (int f = 0; f < 32; ++f) s_acc[f] += static_cast<int32_t>(p[f]);
            };
            // T0 (0..3), T2 (8..11), T3 (12..15), T7 (32..35), T8 (36..39),
            // T9 (40..43), T10 (44..45), T11 (46..47), T12 (48..51), T13 (52..55)
            for (int p = 0;  p < 4;  ++p) add_row(ds.v_pat[kP10TypeOff[0] + luts.lr[fast_mod_6561(eff[p])]]);
            for (int p = 8;  p < 12; ++p) add_row(ds.v_pat[kP10TypeOff[1] + luts.t2[fast_mod_6561(eff[p])]]);
            for (int p = 12; p < 16; ++p) add_row(ds.v_pat[kP10TypeOff[2] + luts.t3[fast_mod_6561(eff[p])]]);
            for (int p = 32; p < 36; ++p) add_row(ds.v_pat[kP10TypeOff[3] + luts.lr[fast_mod_6561(eff[p])]]);
            for (int p = 36; p < 40; ++p) add_row(ds.v_pat[kP10TypeOff[4] + luts.lr[fast_mod_6561(eff[p])]]);
            for (int p = 40; p < 44; ++p) add_row(ds.v_pat[kP10TypeOff[5] + luts.lr[fast_mod_6561(eff[p])]]);
            for (int p = 44; p < 46; ++p) add_row(ds.v_pat[kP10TypeOff[6] + luts.lr[fast_mod_6561(eff[p])]]);
            for (int p = 46; p < 48; ++p) add_row(ds.v_pat[kP10TypeOff[7] + luts.t11[eff[p]]]);
            for (int p = 48; p < 52; ++p) add_row(ds.v_pat[kP10TypeOff[8] + luts.t12[fast_mod_2187(eff[p])]]);
            for (int p = 52; p < 56; ++p) add_row(ds.v_pat[kP10TypeOff[9] + luts.t13[eff[p]]]);

            add_row(ds.v_surplus[disc_p]);
            add_row(ds.v_parity[pmask]);
            add_row(ds.v_potmob[pot_idx]);
            add_row(ds.v_estab[stab_idx]);
            if (ds.use_exact_mob != 0u) {
                add_row(ds.v_mymob[my_mob]);
                add_row(ds.v_oppmob[opp_mob]);
            }

            int64_t dot = 0;
            int32_t sc_arr[32];
            for (int f = 0; f < 32; ++f) {
                const int32_t sc = std::clamp<int32_t>(s_acc[f], -1024, 1024);
                sc_arr[f] = sc;
                const int32_t sq = std::min<int32_t>((sc * sc + 16) >> 5, 32767);
                const int32_t w  = (sc >= 0) ? static_cast<int32_t>(sd.w_pos[f])
                                             : static_cast<int32_t>(sd.w_neg[f]);
                dot += static_cast<int64_t>(w) * static_cast<int64_t>(sq);
            }
            if (ds.use_pairwise != 0u) {
                for (int off = 0; off < 32; off += 16) {
                    for (int k = 0; k < 8; ++k) {
                        const int32_t prod = sc_arr[off + k] * sc_arr[off + 8 + k];
                        const int32_t pq   = std::clamp<int32_t>(asr32<5>(prod + 16), -32768, 32767);
                        dot += static_cast<int64_t>(sd.w_pair[(off >> 1) + k]) * static_cast<int64_t>(pq);
                    }
                }
            }
            int32_t out = asr64_8(dot + 128);
            if (ds.use_exact_mob != 0u) {
                const int mdiff = 32 + static_cast<int>(my_mob) - static_cast<int>(opp_mob);
                out += static_cast<int32_t>(sd.lin_mymob[my_mob])
                     + static_cast<int32_t>(sd.lin_oppmob[opp_mob])
                     + static_cast<int32_t>(sd.lin_mob_diff[mdiff]);
            }
            return out;
        }
    }

    static constexpr uint64_t pack_p10_meta(uint8_t disc_p, uint8_t pmask,
                                            uint8_t pot_idx, uint8_t stab_idx,
                                            uint8_t my_mob, uint8_t opp_mob,
                                            bool has_lin_mob) noexcept {
        return static_cast<uint64_t>(disc_p)
             | (static_cast<uint64_t>(pmask) << 8)
             | (static_cast<uint64_t>(pot_idx) << 16)
             | (static_cast<uint64_t>(stab_idx) << 24)
             | (static_cast<uint64_t>(my_mob) << 32)
             | (static_cast<uint64_t>(opp_mob) << 40)
             | (static_cast<uint64_t>(has_lin_mob ? 1u : 0u) << 48);
    }

#if defined(__ARM_NEON) || defined(__aarch64__)
    __attribute__((noinline))
    static int32_t eval_ds32_p10_pure_q3_from_regs(const DualScreluP10Table& ds,
                                                   int st,
                                                   uint16x8_t v0,
                                                   uint16x8_t v1,
                                                   uint16x8_t v4,
                                                   uint16x8_t v5,
                                                   uint16x8_t v6,
                                                   const P10CanonLuts& luts,
                                                   uint64_t packed_meta) noexcept {
        if constexpr (PatternVer != 3) {
            (void)ds; (void)st; (void)v0; (void)v1; (void)v4; (void)v5; (void)v6;
            (void)luts; (void)packed_meta;
            return 0;
        } else {
            const uint8_t disc_p   = static_cast<uint8_t>(packed_meta & 0xFFu);
            const uint8_t pmask    = static_cast<uint8_t>((packed_meta >> 8) & 0xFFu);
            const uint8_t pot_idx  = static_cast<uint8_t>((packed_meta >> 16) & 0xFFu);
            const uint8_t stab_idx = static_cast<uint8_t>((packed_meta >> 24) & 0xFFu);
            const uint8_t my_mob   = static_cast<uint8_t>((packed_meta >> 32) & 0xFFu);
            const uint8_t opp_mob  = static_cast<uint8_t>((packed_meta >> 40) & 0xFFu);
            const bool has_lin_mob = ((packed_meta >> 48) & 1ULL) != 0ULL;
            const auto& sd = ds.stages[st];
            const uint16x4_t c58255  = vdup_n_u16(58255u);
            const uint16x8_t c58255q = vdupq_n_u16(58255u);
            auto div9_lo64 = [&](uint16x8_t v) noexcept -> uint64_t {
                const uint16x4_t q = vmovn_u32(vshrq_n_u32(vmull_u16(vget_low_u16(v), c58255), 19));
                return vget_lane_u64(vreinterpret_u64_u16(q), 0);
            };
            auto div9_hi64 = [&](uint16x8_t v) noexcept -> uint64_t {
                const uint16x4_t q = vmovn_u32(vshrq_n_u32(vmull_high_u16(v, c58255q), 19));
                return vget_lane_u64(vreinterpret_u64_u16(q), 0);
            };

            // All 8 oversized types (T0,T2,T3,T7,T8,T9,T10,T12) use unified CenterFirst /9!
            // T11 (v5 hi[2..3]) and T13 (v6 hi[0..3]) need ZERO division.
            const uint64_t d_t0  = div9_lo64(v0);
            const uint64_t d_t2  = div9_lo64(v1);
            const uint64_t d_t3  = div9_hi64(v1);
            const uint64_t d_t7  = div9_lo64(v4);
            const uint64_t d_t8  = div9_hi64(v4);
            const uint64_t d_t9  = div9_lo64(v5);
            const uint64_t d_t10 = div9_hi64(v5);
            const uint64_t r_t11 = vgetq_lane_u64(vreinterpretq_u64_u16(v5), 1);
            const uint64_t d_t12 = div9_lo64(v6);
            const uint64_t r_t13 = vgetq_lane_u64(vreinterpretq_u64_u16(v6), 1);

            const int8_t (*const vp_t0)[32]  = ds.v_pat + kP10TypeOff[0];
            const int8_t (*const vp_t2)[32]  = ds.v_pat + kP10TypeOff[1];
            const int8_t (*const vp_t3)[32]  = ds.v_pat + kP10TypeOff[2];
            const int8_t (*const vp_t7)[32]  = ds.v_pat + kP10TypeOff[3];
            const int8_t (*const vp_t8)[32]  = ds.v_pat + kP10TypeOff[4];
            const int8_t (*const vp_t9)[32]  = ds.v_pat + kP10TypeOff[5];
            const int8_t (*const vp_t10)[32] = ds.v_pat + kP10TypeOff[6];
            const int8_t (*const vp_t11)[32] = ds.v_pat + kP10TypeOff[7];
            const int8_t (*const vp_t12)[32] = ds.v_pat + kP10TypeOff[8];
            const int8_t (*const vp_t13)[32] = ds.v_pat + kP10TypeOff[9];

            const uint16_t* const lut_lr  = luts.lr.data();
            const uint16_t* const lut_t2  = luts.t2.data();
            const uint16_t* const lut_t3  = luts.t3.data();
            const uint16_t* const lut_t11 = luts.t11.data();
            const uint16_t* const lut_t12 = luts.t12.data();
            const uint16_t* const lut_t13 = luts.t13.data();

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

            // 18 pattern pairs (36 instances) interleaved across independent a/b accumulators
            add_pair32(vp_t0[lut_lr[static_cast<uint16_t>(d_t0)]],
                       vp_t0[lut_lr[static_cast<uint16_t>(d_t0 >> 16)]], a0_lo, a0_hi, a1_lo, a1_hi);
            add_pair32(vp_t0[lut_lr[static_cast<uint16_t>(d_t0 >> 32)]],
                       vp_t0[lut_lr[static_cast<uint16_t>(d_t0 >> 48)]], b0_lo, b0_hi, b1_lo, b1_hi);

            add_pair32(vp_t2[lut_t2[static_cast<uint16_t>(d_t2)]],
                       vp_t2[lut_t2[static_cast<uint16_t>(d_t2 >> 16)]], a0_lo, a0_hi, a1_lo, a1_hi);
            add_pair32(vp_t2[lut_t2[static_cast<uint16_t>(d_t2 >> 32)]],
                       vp_t2[lut_t2[static_cast<uint16_t>(d_t2 >> 48)]], b0_lo, b0_hi, b1_lo, b1_hi);

            add_pair32(vp_t3[lut_t3[static_cast<uint16_t>(d_t3)]],
                       vp_t3[lut_t3[static_cast<uint16_t>(d_t3 >> 16)]], a0_lo, a0_hi, a1_lo, a1_hi);
            add_pair32(vp_t3[lut_t3[static_cast<uint16_t>(d_t3 >> 32)]],
                       vp_t3[lut_t3[static_cast<uint16_t>(d_t3 >> 48)]], b0_lo, b0_hi, b1_lo, b1_hi);

            add_pair32(vp_t7[lut_lr[static_cast<uint16_t>(d_t7)]],
                       vp_t7[lut_lr[static_cast<uint16_t>(d_t7 >> 16)]], a0_lo, a0_hi, a1_lo, a1_hi);
            add_pair32(vp_t7[lut_lr[static_cast<uint16_t>(d_t7 >> 32)]],
                       vp_t7[lut_lr[static_cast<uint16_t>(d_t7 >> 48)]], b0_lo, b0_hi, b1_lo, b1_hi);

            add_pair32(vp_t8[lut_lr[static_cast<uint16_t>(d_t8)]],
                       vp_t8[lut_lr[static_cast<uint16_t>(d_t8 >> 16)]], a0_lo, a0_hi, a1_lo, a1_hi);
            add_pair32(vp_t8[lut_lr[static_cast<uint16_t>(d_t8 >> 32)]],
                       vp_t8[lut_lr[static_cast<uint16_t>(d_t8 >> 48)]], b0_lo, b0_hi, b1_lo, b1_hi);

            add_pair32(vp_t9[lut_lr[static_cast<uint16_t>(d_t9)]],
                       vp_t9[lut_lr[static_cast<uint16_t>(d_t9 >> 16)]], a0_lo, a0_hi, a1_lo, a1_hi);
            add_pair32(vp_t9[lut_lr[static_cast<uint16_t>(d_t9 >> 32)]],
                       vp_t9[lut_lr[static_cast<uint16_t>(d_t9 >> 48)]], b0_lo, b0_hi, b1_lo, b1_hi);

            add_pair32(vp_t10[lut_lr[static_cast<uint16_t>(d_t10)]],
                       vp_t10[lut_lr[static_cast<uint16_t>(d_t10 >> 16)]], a0_lo, a0_hi, a1_lo, a1_hi);
            add_pair32(vp_t11[lut_t11[static_cast<uint16_t>(r_t11 >> 32)]],
                       vp_t11[lut_t11[static_cast<uint16_t>(r_t11 >> 48)]], b0_lo, b0_hi, b1_lo, b1_hi);

            add_pair32(vp_t12[lut_t12[static_cast<uint16_t>(d_t12)]],
                       vp_t12[lut_t12[static_cast<uint16_t>(d_t12 >> 16)]], a0_lo, a0_hi, a1_lo, a1_hi);
            add_pair32(vp_t12[lut_t12[static_cast<uint16_t>(d_t12 >> 32)]],
                       vp_t12[lut_t12[static_cast<uint16_t>(d_t12 >> 48)]], b0_lo, b0_hi, b1_lo, b1_hi);

            add_pair32(vp_t13[lut_t13[static_cast<uint16_t>(r_t13)]],
                       vp_t13[lut_t13[static_cast<uint16_t>(r_t13 >> 16)]], a0_lo, a0_hi, a1_lo, a1_hi);
            add_pair32(vp_t13[lut_t13[static_cast<uint16_t>(r_t13 >> 32)]],
                       vp_t13[lut_t13[static_cast<uint16_t>(r_t13 >> 48)]], b0_lo, b0_hi, b1_lo, b1_hi);

            // 4 global + 2 exact mobility embeddings
            add_pair32(ds.v_surplus[disc_p], ds.v_parity[pmask],   a0_lo, a0_hi, a1_lo, a1_hi);
            add_pair32(ds.v_potmob[pot_idx], ds.v_estab[stab_idx], b0_lo, b0_hi, b1_lo, b1_hi);
            if (ds.use_exact_mob != 0u) {
                add_pair32(ds.v_mymob[my_mob], ds.v_oppmob[opp_mob], a0_lo, a0_hi, a1_lo, a1_hi);
            }

            const int16x8_t vmin  = vdupq_n_s16(-1024);
            const int16x8_t vmax  = vdupq_n_s16(1024);
            const int16x8_t vzero = vdupq_n_s16(0);
            const bool do_pw = (ds.use_pairwise != 0u);
            auto half_dot = [&](int16x8_t a_lo, int16x8_t b_lo,
                                int16x8_t a_hi, int16x8_t b_hi,
                                int off) noexcept -> int32x4_t {
                int16x8_t s_lo = vaddq_s16(vaddq_s16(a_lo, b_lo), vld1q_s16(sd.bias + off));
                int16x8_t s_hi = vaddq_s16(vaddq_s16(a_hi, b_hi), vld1q_s16(sd.bias + off + 8));
                s_lo = vminq_s16(vmaxq_s16(s_lo, vmin), vmax);
                s_hi = vminq_s16(vmaxq_s16(s_hi, vmin), vmax);

                const int16x8_t w_lo = vbslq_s16(vcgeq_s16(s_lo, vzero),
                                                 vld1q_s16(sd.w_pos + off), vld1q_s16(sd.w_neg + off));
                const int16x8_t w_hi = vbslq_s16(vcgeq_s16(s_hi, vzero),
                                                 vld1q_s16(sd.w_pos + off + 8), vld1q_s16(sd.w_neg + off + 8));

                const int16x8_t sq_lo = vqrshrn_high_n_s32(
                    vqrshrn_n_s32(vmull_s16(vget_low_s16(s_lo), vget_low_s16(s_lo)), 5),
                    vmull_high_s16(s_lo, s_lo), 5);
                const int16x8_t sq_hi = vqrshrn_high_n_s32(
                    vqrshrn_n_s32(vmull_s16(vget_low_s16(s_hi), vget_low_s16(s_hi)), 5),
                    vmull_high_s16(s_hi, s_hi), 5);

                int32x4_t acc = vmlal_s16(vmull_s16(vget_low_s16(w_lo), vget_low_s16(sq_lo)),
                                          vget_low_s16(w_hi), vget_low_s16(sq_hi));
                acc = vmlal_high_s16(acc, w_lo, sq_lo);
                acc = vmlal_high_s16(acc, w_hi, sq_hi);
                if (__builtin_expect(do_pw, 0)) {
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
            const int64_t dot = vaddvq_s64(vpadalq_s32(vpaddlq_s32(acc0), acc1));
            int32_t out = asr64_8(dot + 128);
            if (__builtin_expect(has_lin_mob && ds.use_exact_mob != 0u, 0)) {
                const int mdiff = 32 + static_cast<int>(my_mob) - static_cast<int>(opp_mob);
                out += static_cast<int32_t>(sd.lin_mymob[my_mob])
                     + static_cast<int32_t>(sd.lin_oppmob[opp_mob])
                     + static_cast<int32_t>(sd.lin_mob_diff[mdiff]);
            }
            return out;
        }
    }
#endif
private:
