// Responsibility: Phase E53-A P2Core-V5 (HybridV5Table) SDOT spatial-linear + Pairwise-SCReLU kernels.
// Included inside class P2CoreEvalBase; complete #if/#endif-balanced member functions only.

public:

    static inline void pack_v5_xsp_from_tlin_q3(const StageTableV3& tab,
                                                const int32_t t_lin_q3[kNumTypes],
                                                uint8_t disc_p,
                                                uint8_t pmask,
                                                uint8_t pot_idx,
                                                uint8_t stab_idx,
                                                uint8_t my_mob,
                                                uint8_t opp_mob,
                                                bool use_exact_mob,
                                                int8_t out_x[kV5SpPadDim]) noexcept {
        for (int tid = 0; tid < kNumTypes; ++tid) {
            out_x[tid] = static_cast<int8_t>(std::clamp<int32_t>(asr32<6>(t_lin_q3[tid] + 32), -127, 127));
        }
        out_x[16] = static_cast<int8_t>(std::clamp<int32_t>(asr32<6>(static_cast<int32_t>(tab.surplus[disc_p]) + 32), -127, 127));
        out_x[17] = static_cast<int8_t>(std::clamp<int32_t>(asr32<6>(static_cast<int32_t>(tab.parity_lut[pmask]) + 32), -127, 127));
        out_x[18] = static_cast<int8_t>(std::clamp<int32_t>(asr32<6>(static_cast<int32_t>(tab.potmob_diff[pot_idx]) + 32), -127, 127));
        out_x[19] = static_cast<int8_t>(std::clamp<int32_t>(asr32<6>(static_cast<int32_t>(tab.edge_stab_diff[stab_idx]) + 32), -127, 127));
        if (use_exact_mob) {
            out_x[20] = static_cast<int8_t>(std::clamp<int>(static_cast<int>(my_mob) * 2 - 24, -127, 127));
            out_x[21] = static_cast<int8_t>(std::clamp<int>(static_cast<int>(opp_mob) * 2 - 24, -127, 127));
        } else {
            out_x[20] = 0;
            out_x[21] = 0;
        }
        out_x[22] = 0;
        out_x[23] = 0;
    }

    static inline void compute_v3_tlin_q3_from_eff(const StageTableV3& tab,
                                                   const uint16_t eff[kNumPatterns],
                                                   int32_t out_tlin_q3[kNumTypes]) noexcept {
        if constexpr (PatternVer == 3 && !CanonD4) {
            const int8_t*  w8  = tab.w_i8;
            const int16_t* w16 = tab.w_i16;
            const int32_t t0  = w8[kV3I8Off[0] + eff[0]] + w8[kV3I8Off[0] + eff[1]] + w8[kV3I8Off[0] + eff[2]] + w8[kV3I8Off[0] + eff[3]];
            const int32_t t1  = w8[kV3I8Off[1] + eff[4]] + w8[kV3I8Off[1] + eff[5]] + w8[kV3I8Off[1] + eff[6]] + w8[kV3I8Off[1] + eff[7]];
            const int32_t t2  = w8[kV3I8Off[2] + eff[8]] + w8[kV3I8Off[2] + eff[9]] + w8[kV3I8Off[2] + eff[10]] + w8[kV3I8Off[2] + eff[11]];
            const int32_t t3  = w8[kV3I8Off[3] + eff[12]] + w8[kV3I8Off[3] + eff[13]] + w8[kV3I8Off[3] + eff[14]] + w8[kV3I8Off[3] + eff[15]];
            int32_t t4 = 0;
            for (int p = 16; p < 24; ++p) t4 += w8[kV3I8Off[4] + eff[p]];
            const int32_t t5  = w8[kV3I8Off[5] + eff[24]] + w8[kV3I8Off[5] + eff[25]] + w8[kV3I8Off[5] + eff[26]] + w8[kV3I8Off[5] + eff[27]];
            const int32_t t6  = w8[kV3I8Off[6] + eff[28]] + w8[kV3I8Off[6] + eff[29]] + w8[kV3I8Off[6] + eff[30]] + w8[kV3I8Off[6] + eff[31]];
            const int32_t t7  = w8[kV3I8Off[7] + eff[32]] + w8[kV3I8Off[7] + eff[33]] + w8[kV3I8Off[7] + eff[34]] + w8[kV3I8Off[7] + eff[35]];
            const int32_t t8  = w8[kV3I8Off[8] + eff[36]] + w8[kV3I8Off[8] + eff[37]] + w8[kV3I8Off[8] + eff[38]] + w8[kV3I8Off[8] + eff[39]];
            const int32_t t9  = w8[kV3I8Off[9] + eff[40]] + w8[kV3I8Off[9] + eff[41]] + w8[kV3I8Off[9] + eff[42]] + w8[kV3I8Off[9] + eff[43]];
            const int32_t t10 = w8[kV3I8Off[10] + eff[44]] + w8[kV3I8Off[10] + eff[45]];
            const int32_t t11 = static_cast<int32_t>(w16[kV3I16Off[11] + eff[46]]) + static_cast<int32_t>(w16[kV3I16Off[11] + eff[47]]);
            const int32_t t12 = static_cast<int32_t>(w16[kV3I16Off[12] + eff[48]]) + static_cast<int32_t>(w16[kV3I16Off[12] + eff[49]])
                              + static_cast<int32_t>(w16[kV3I16Off[12] + eff[50]]) + static_cast<int32_t>(w16[kV3I16Off[12] + eff[51]]);
            const int32_t t13 = static_cast<int32_t>(w16[kV3I16Off[13] + eff[52]]) + static_cast<int32_t>(w16[kV3I16Off[13] + eff[53]])
                              + static_cast<int32_t>(w16[kV3I16Off[13] + eff[54]]) + static_cast<int32_t>(w16[kV3I16Off[13] + eff[55]]);
            const int32_t t14 = w8[kV3I8Off[14] + eff[56]] + w8[kV3I8Off[14] + eff[57]] + w8[kV3I8Off[14] + eff[58]] + w8[kV3I8Off[14] + eff[59]];
            const int32_t t15 = w8[kV3I8Off[15] + eff[60]] + w8[kV3I8Off[15] + eff[61]] + w8[kV3I8Off[15] + eff[62]] + w8[kV3I8Off[15] + eff[63]];

            const uint8_t sa = tab.stage_shift_a;
            const uint8_t sb = tab.stage_shift_b;
            const uint8_t sc = tab.stage_shift_c;
            out_tlin_q3[0]  = static_cast<int32_t>(static_cast<uint32_t>(t0)  << sa);
            out_tlin_q3[1]  = static_cast<int32_t>(static_cast<uint32_t>(t1)  << sa);
            out_tlin_q3[2]  = static_cast<int32_t>(static_cast<uint32_t>(t2)  << sb);
            out_tlin_q3[3]  = static_cast<int32_t>(static_cast<uint32_t>(t3)  << sa);
            out_tlin_q3[4]  = static_cast<int32_t>(static_cast<uint32_t>(t4)  << sa);
            out_tlin_q3[5]  = static_cast<int32_t>(static_cast<uint32_t>(t5)  << sb);
            out_tlin_q3[6]  = static_cast<int32_t>(static_cast<uint32_t>(t6)  << sc);
            out_tlin_q3[7]  = static_cast<int32_t>(static_cast<uint32_t>(t7)  << sc);
            out_tlin_q3[8]  = static_cast<int32_t>(static_cast<uint32_t>(t8)  << sc);
            out_tlin_q3[9]  = static_cast<int32_t>(static_cast<uint32_t>(t9)  << sc);
            out_tlin_q3[10] = static_cast<int32_t>(static_cast<uint32_t>(t10) << sc);
            out_tlin_q3[11] = t11;
            out_tlin_q3[12] = t12;
            out_tlin_q3[13] = t13;
            out_tlin_q3[14] = static_cast<int32_t>(static_cast<uint32_t>(t14) << sa);
            out_tlin_q3[15] = static_cast<int32_t>(static_cast<uint32_t>(t15) << sc);
        } else {
            (void)tab; (void)eff;
            for (int i = 0; i < kNumTypes; ++i) out_tlin_q3[i] = 0;
        }
    }

    static inline int32_t eval_v5_hybrid_q3_from_eff_tlin(const HybridV5Table& v5,
                                                          const StageTableV3& tab,
                                                          int st,
                                                          const uint16_t eff[kNumPatterns],
                                                          const int32_t t_lin_q3[kNumTypes],
                                                          uint8_t disc_p,
                                                          uint8_t pmask,
                                                          uint8_t pot_idx,
                                                          uint8_t stab_idx,
                                                          uint8_t my_mob,
                                                          uint8_t opp_mob,
                                                          const V5CanonLuts& luts) noexcept {
        if constexpr (PatternVer == 3 && !CanonD4) {
            if (v5.stage_enabled[st] == 0u) return 0;
            const bool use_mob = (v5.use_exact_mob != 0u);
            const BankV5&  bk  = v5.banks[v5_bank_for_stage(st)];
            const StageV5& sv  = v5.stages[st];

            alignas(16) int8_t x_sp[kV5SpPadDim];
            pack_v5_xsp_from_tlin_q3(tab, t_lin_q3, disc_p, pmask, pot_idx, stab_idx, my_mob, opp_mob, use_mob, x_sp);

            int16_t S[kV5Rank];
            for (int f = 0; f < kV5Rank; ++f) {
                const int og = f >> 2;
                const int o  = f & 3;
                int32_t acc = 0;
                for (int ig = 0; ig < kV5SpGroups; ++ig) {
                    const int8_t* wptr = &sv.w_sp_packed[og][ig][o * 4];
                    acc += static_cast<int32_t>(wptr[0]) * static_cast<int32_t>(x_sp[ig * 4 + 0])
                         + static_cast<int32_t>(wptr[1]) * static_cast<int32_t>(x_sp[ig * 4 + 1])
                         + static_cast<int32_t>(wptr[2]) * static_cast<int32_t>(x_sp[ig * 4 + 2])
                         + static_cast<int32_t>(wptr[3]) * static_cast<int32_t>(x_sp[ig * 4 + 3]);
                }
                S[f] = static_cast<int16_t>(sv.bias[f] + asr32<4>(acc + 8));
            }

            auto add_vec = [&](const int8_t* ptr) noexcept {
                for (int f = 0; f < kV5Rank; ++f) S[f] = static_cast<int16_t>(S[f] + ptr[f]);
            };
            for (int p = 0;  p < 4;  ++p) add_vec(bk.v_pat[kV5BankTypeOff[0] + luts.lr[fast_mod_6561(eff[p])]]);
            for (int p = 12; p < 16; ++p) add_vec(bk.v_pat[kV5BankTypeOff[1] + luts.t3[fast_mod_6561(eff[p])]]);
            for (int p = 32; p < 36; ++p) add_vec(bk.v_pat[kV5BankTypeOff[2] + luts.lr[fast_mod_6561(eff[p])]]);
            for (int p = 44; p < 46; ++p) add_vec(bk.v_pat[kV5BankTypeOff[3] + luts.lr[fast_mod_6561(eff[p])]]);
            for (int p = 46; p < 48; ++p) add_vec(bk.v_pat[kV5BankTypeOff[4] + luts.t11[eff[p]]]);

            add_vec(bk.v_surplus[disc_p]);
            add_vec(bk.v_parity[pmask]);
            add_vec(bk.v_potmob[pot_idx]);
            add_vec(bk.v_estab[stab_idx]);
            if (use_mob) {
                add_vec(bk.v_mymob[my_mob]);
                add_vec(bk.v_oppmob[opp_mob]);
            }

            int64_t dot = 0;
            int32_t sc_c[kV5Rank];
            for (int f = 0; f < kV5Rank; ++f) {
                const int32_t sc   = std::clamp<int32_t>(S[f], -1024, 1024);
                sc_c[f] = sc;
                const int16_t sq_q = static_cast<int16_t>(std::min<int32_t>((sc * sc + 16) >> 5, 32767));
                const int32_t w_ef = (sc >= 0) ? static_cast<int32_t>(sv.w_pos[f]) : static_cast<int32_t>(sv.w_neg[f]);
                dot += static_cast<int64_t>(w_ef) * static_cast<int64_t>(sq_q);
            }
            for (int p = 0; p < kV5PairDim; ++p) {
                const int32_t a = (sc_c[p] > 0) ? sc_c[p] : 0;
                const int32_t b = (sc_c[p + kV5PairDim] > 0) ? sc_c[p + kV5PairDim] : 0;
                const int16_t pq = static_cast<int16_t>(std::min<int32_t>((a * b + 16) >> 5, 32767));
                dot += static_cast<int64_t>(sv.w_pair[p]) * static_cast<int64_t>(pq);
            }
            int32_t out = asr64_8(dot + 128);
            if (use_mob) {
                const int mdiff = 32 + static_cast<int>(my_mob) - static_cast<int>(opp_mob);
                out += static_cast<int32_t>(sv.lin_mymob[my_mob])
                     + static_cast<int32_t>(sv.lin_oppmob[opp_mob])
                     + static_cast<int32_t>(sv.lin_mob_diff[mdiff]);
            }
            return out;
        } else {
            (void)v5; (void)tab; (void)st; (void)eff; (void)t_lin_q3;
            (void)disc_p; (void)pmask; (void)pot_idx; (void)stab_idx;
            (void)my_mob; (void)opp_mob; (void)luts;
            return 0;
        }
    }

    static inline int32_t eval_v5_hybrid_q3_from_eff(const HybridV5Table& v5,
                                                     const StageTableV3& tab,
                                                     int st,
                                                     const uint16_t eff[kNumPatterns],
                                                     uint8_t disc_p,
                                                     uint8_t pmask,
                                                     uint8_t pot_idx,
                                                     uint8_t stab_idx,
                                                     uint8_t my_mob = 0u,
                                                     uint8_t opp_mob = 0u,
                                                     const V5CanonLuts* luts = nullptr) noexcept {
        if constexpr (PatternVer == 3 && !CanonD4) {
            int32_t t_lin_q3[kNumTypes];
            compute_v3_tlin_q3_from_eff(tab, eff, t_lin_q3);
            const V5CanonLuts& use_luts = luts ? *luts : v5_orig_canon_luts();
            return eval_v5_hybrid_q3_from_eff_tlin(
                v5, tab, st, eff, t_lin_q3, disc_p, pmask, pot_idx, stab_idx, my_mob, opp_mob, use_luts);
        } else {
            (void)v5; (void)tab; (void)st; (void)eff;
            (void)disc_p; (void)pmask; (void)pot_idx; (void)stab_idx;
            (void)my_mob; (void)opp_mob; (void)luts;
            return 0;
        }
    }

    // Pure-scalar V5 forward + exact t_lin_q3 input gradient helper (used by trainer/QAT)
    static inline int32_t eval_v5_q3_and_tlin_grad(const HybridV5Table& v5,
                                                   const StageTableV3& tab,
                                                   int st,
                                                   const uint16_t eff[kNumPatterns],
                                                   const int32_t t_lin_q3[kNumTypes],
                                                   uint8_t disc_p,
                                                   uint8_t pmask,
                                                   uint8_t pot_idx,
                                                   uint8_t stab_idx,
                                                   uint8_t my_mob,
                                                   uint8_t opp_mob,
                                                   float out_dtlin_q3[kNumTypes]) noexcept {
        if constexpr (PatternVer == 3 && !CanonD4) {
            for (int i = 0; i < kNumTypes; ++i) out_dtlin_q3[i] = 0.0f;
            if (v5.stage_enabled[st] == 0u) return 0;
            const bool use_mob = (v5.use_exact_mob != 0u);
            const BankV5&  bk  = v5.banks[v5_bank_for_stage(st)];
            const StageV5& sv  = v5.stages[st];
            const V5CanonLuts& luts = v5_orig_canon_luts();

            alignas(16) int8_t x_sp[kV5SpPadDim];
            pack_v5_xsp_from_tlin_q3(tab, t_lin_q3, disc_p, pmask, pot_idx, stab_idx, my_mob, opp_mob, use_mob, x_sp);

            int16_t S[kV5Rank];
            for (int f = 0; f < kV5Rank; ++f) {
                const int og = f >> 2;
                const int o  = f & 3;
                int32_t acc = 0;
                for (int ig = 0; ig < kV5SpGroups; ++ig) {
                    const int8_t* wptr = &sv.w_sp_packed[og][ig][o * 4];
                    acc += static_cast<int32_t>(wptr[0]) * static_cast<int32_t>(x_sp[ig * 4 + 0])
                         + static_cast<int32_t>(wptr[1]) * static_cast<int32_t>(x_sp[ig * 4 + 1])
                         + static_cast<int32_t>(wptr[2]) * static_cast<int32_t>(x_sp[ig * 4 + 2])
                         + static_cast<int32_t>(wptr[3]) * static_cast<int32_t>(x_sp[ig * 4 + 3]);
                }
                S[f] = static_cast<int16_t>(sv.bias[f] + asr32<4>(acc + 8));
            }
            auto add_vec = [&](const int8_t* ptr) noexcept {
                for (int f = 0; f < kV5Rank; ++f) S[f] = static_cast<int16_t>(S[f] + ptr[f]);
            };
            for (int p = 0;  p < 4;  ++p) add_vec(bk.v_pat[kV5BankTypeOff[0] + luts.lr[fast_mod_6561(eff[p])]]);
            for (int p = 12; p < 16; ++p) add_vec(bk.v_pat[kV5BankTypeOff[1] + luts.t3[fast_mod_6561(eff[p])]]);
            for (int p = 32; p < 36; ++p) add_vec(bk.v_pat[kV5BankTypeOff[2] + luts.lr[fast_mod_6561(eff[p])]]);
            for (int p = 44; p < 46; ++p) add_vec(bk.v_pat[kV5BankTypeOff[3] + luts.lr[fast_mod_6561(eff[p])]]);
            for (int p = 46; p < 48; ++p) add_vec(bk.v_pat[kV5BankTypeOff[4] + luts.t11[eff[p]]]);
            add_vec(bk.v_surplus[disc_p]);
            add_vec(bk.v_parity[pmask]);
            add_vec(bk.v_potmob[pot_idx]);
            add_vec(bk.v_estab[stab_idx]);
            if (use_mob) {
                add_vec(bk.v_mymob[my_mob]);
                add_vec(bk.v_oppmob[opp_mob]);
            }

            int64_t dot = 0;
            int32_t sc_c[kV5Rank];
            float dS[kV5Rank]{};
            constexpr float kInvS = 1.0f / static_cast<float>(kFmScaleV);       // 1/64
            constexpr float kInvA = 1.0f / static_cast<float>(kFmScaleAlpha);   // 1/1024
            for (int f = 0; f < kV5Rank; ++f) {
                const int32_t sc   = std::clamp<int32_t>(S[f], -1024, 1024);
                sc_c[f] = sc;
                const int16_t sq_q = static_cast<int16_t>(std::min<int32_t>((sc * sc + 16) >> 5, 32767));
                const int32_t w_ef = (sc >= 0) ? static_cast<int32_t>(sv.w_pos[f]) : static_cast<int32_t>(sv.w_neg[f]);
                dot += static_cast<int64_t>(w_ef) * static_cast<int64_t>(sq_q);
                if (S[f] > -1024 && S[f] < 1024) {
                    const float z = static_cast<float>(sc) * kInvS;
                    const float w = static_cast<float>(w_ef) * kInvA;
                    dS[f] += 2.0f * w * z * kInvS; // d(disc)/d(S_q6)
                }
            }
            for (int p = 0; p < kV5PairDim; ++p) {
                const int32_t a = (sc_c[p] > 0) ? sc_c[p] : 0;
                const int32_t b = (sc_c[p + kV5PairDim] > 0) ? sc_c[p + kV5PairDim] : 0;
                const int16_t pq = static_cast<int16_t>(std::min<int32_t>((a * b + 16) >> 5, 32767));
                dot += static_cast<int64_t>(sv.w_pair[p]) * static_cast<int64_t>(pq);
                const float wp = static_cast<float>(sv.w_pair[p]) * kInvA;
                if (S[p] > 0 && S[p] < 1024 && b > 0) {
                    dS[p] += wp * (static_cast<float>(b) * kInvS) * kInvS;
                }
                if (S[p + kV5PairDim] > 0 && S[p + kV5PairDim] < 1024 && a > 0) {
                    dS[p + kV5PairDim] += wp * (static_cast<float>(a) * kInvS) * kInvS;
                }
            }
            // Chain rule back to t_lin_q3[0..15]:
            //   x_sp = t_lin_q3 / 64, d(S_q6)/d(x_sp) = w_sp / 16
            //   -> d(disc)/d(t_lin_q3) = sum_f dS[f] * (w_sp[f][i] / (16 * 64))
            //   (d(disc)/d(t_lin_disc) = 1024 * d(disc)/d(t_lin_q3) = sum_f dS[f] * w_sp[f][i])
            constexpr float kScaleToQ3 = 1.0f / (16.0f * 64.0f);
            for (int tid = 0; tid < kNumTypes; ++tid) {
                const int ig = tid >> 2;
                const int il = tid & 3;
                float g = 0.0f;
                for (int f = 0; f < kV5Rank; ++f) {
                    const int og = f >> 2;
                    const int o  = f & 3;
                    g += dS[f] * static_cast<float>(sv.w_sp_packed[og][ig][o * 4 + il]);
                }
                out_dtlin_q3[tid] = g * kScaleToQ3;
            }
            int32_t out = asr64_8(dot + 128);
            if (use_mob) {
                const int mdiff = 32 + static_cast<int>(my_mob) - static_cast<int>(opp_mob);
                out += static_cast<int32_t>(sv.lin_mymob[my_mob])
                     + static_cast<int32_t>(sv.lin_oppmob[opp_mob])
                     + static_cast<int32_t>(sv.lin_mob_diff[mdiff]);
            }
            return out;
        } else {
            (void)v5; (void)tab; (void)st; (void)eff; (void)t_lin_q3;
            (void)disc_p; (void)pmask; (void)pot_idx; (void)stab_idx;
            (void)my_mob; (void)opp_mob; (void)out_dtlin_q3;
            return 0;
        }
    }

#if defined(__ARM_NEON) || defined(__aarch64__)
    // Standalone noinline V5 kernel (NEON + ARM64 SDOT) — keeps 64 KiB L1I hot loop compact.
    // Bit-exact with eval_v5_hybrid_q3_from_eff_tlin on all inputs.
    template <bool CenterFirst = false>
    __attribute__((noinline))
    static int32_t eval_v5_hybrid_q3_from_regs(const HybridV5Table& v5,
                                               const StageTableV3& tab,
                                               int st,
                                               const uint16x8_t v[kNumNeonRegs],
                                               const V5CanonLuts& luts,
                                               uint8_t disc_p,
                                               uint8_t pmask,
                                               uint8_t pot_idx,
                                               uint8_t stab_idx,
                                               uint8_t my_mob,
                                               uint8_t opp_mob) noexcept {
        if constexpr (PatternVer == 3 && !CanonD4) {
            const bool use_mob = (v5.use_exact_mob != 0u);
            const BankV5&  bk  = v5.banks[v5_bank_for_stage(st)];
            const StageV5& sv  = v5.stages[st];

            // 1. Compute exact per-type t_lin_q3[0..15] from register indices
            const int8_t*  w8  = tab.w_i8;
            const int16_t* w16 = tab.w_i16;
            const uint64x2_t q0 = vreinterpretq_u64_u16(v[0]);
            const uint64x2_t q1 = vreinterpretq_u64_u16(v[1]);
            const uint64x2_t q2 = vreinterpretq_u64_u16(v[2]);
            const uint64x2_t q3 = vreinterpretq_u64_u16(v[3]);
            const uint64x2_t q4 = vreinterpretq_u64_u16(v[4]);
            const uint64x2_t q5 = vreinterpretq_u64_u16(v[5]);
            const uint64x2_t q6 = vreinterpretq_u64_u16(v[6]);
            const uint64x2_t q7 = vreinterpretq_u64_u16(v[7]);
            const uint64_t q5_hi = vgetq_lane_u64(q5, 1);

            const uint8_t sa = tab.stage_shift_a;
            const uint8_t sb = tab.stage_shift_b;
            const uint8_t sc = tab.stage_shift_c;
            int32_t t_lin_q3[kNumTypes];
            t_lin_q3[0]  = static_cast<int32_t>(static_cast<uint32_t>(sum4_same_type_i8(w8 + kV3I8Off[0],  vgetq_lane_u64(q0, 0))) << sa);
            t_lin_q3[1]  = static_cast<int32_t>(static_cast<uint32_t>(sum4_same_type_i8(w8 + kV3I8Off[1],  vgetq_lane_u64(q0, 1))) << sa);
            t_lin_q3[2]  = static_cast<int32_t>(static_cast<uint32_t>(sum4_same_type_i8(w8 + kV3I8Off[2],  vgetq_lane_u64(q1, 0))) << sb);
            t_lin_q3[3]  = static_cast<int32_t>(static_cast<uint32_t>(sum4_same_type_i8(w8 + kV3I8Off[3],  vgetq_lane_u64(q1, 1))) << sa);
            t_lin_q3[4]  = static_cast<int32_t>(static_cast<uint32_t>(sum4_same_type_i8(w8 + kV3I8Off[4],  vgetq_lane_u64(q2, 0))
                                                                    + sum4_same_type_i8(w8 + kV3I8Off[4],  vgetq_lane_u64(q2, 1))) << sa);
            t_lin_q3[5]  = static_cast<int32_t>(static_cast<uint32_t>(sum4_same_type_i8(w8 + kV3I8Off[5],  vgetq_lane_u64(q3, 0))) << sb);
            t_lin_q3[6]  = static_cast<int32_t>(static_cast<uint32_t>(sum4_same_type_i8(w8 + kV3I8Off[6],  vgetq_lane_u64(q3, 1))) << sc);
            t_lin_q3[7]  = static_cast<int32_t>(static_cast<uint32_t>(sum4_same_type_i8(w8 + kV3I8Off[7],  vgetq_lane_u64(q4, 0))) << sc);
            t_lin_q3[8]  = static_cast<int32_t>(static_cast<uint32_t>(sum4_same_type_i8(w8 + kV3I8Off[8],  vgetq_lane_u64(q4, 1))) << sc);
            t_lin_q3[9]  = static_cast<int32_t>(static_cast<uint32_t>(sum4_same_type_i8(w8 + kV3I8Off[9],  vgetq_lane_u64(q5, 0))) << sc);
            t_lin_q3[10] = static_cast<int32_t>(static_cast<uint32_t>(static_cast<int32_t>(w8[kV3I8Off[10] + static_cast<uint16_t>(q5_hi)])
                                                                    + static_cast<int32_t>(w8[kV3I8Off[10] + static_cast<uint16_t>(q5_hi >> 16)])) << sc);
            t_lin_q3[11] = static_cast<int32_t>(w16[kV3I16Off[11] + static_cast<uint16_t>(q5_hi >> 32)])
                         + static_cast<int32_t>(w16[kV3I16Off[11] + static_cast<uint16_t>(q5_hi >> 48)]);
            t_lin_q3[12] = sum4_same_type(w16 + kV3I16Off[12], vgetq_lane_u64(q6, 0));
            t_lin_q3[13] = sum4_same_type(w16 + kV3I16Off[13], vgetq_lane_u64(q6, 1));
            t_lin_q3[14] = static_cast<int32_t>(static_cast<uint32_t>(sum4_same_type_i8(w8 + kV3I8Off[14], vgetq_lane_u64(q7, 0))) << sa);
            t_lin_q3[15] = static_cast<int32_t>(static_cast<uint32_t>(sum4_same_type_i8(w8 + kV3I8Off[15], vgetq_lane_u64(q7, 1))) << sc);

            // 2. Pack x_sp[0..23] (int8_t, scale 16/disc)
            alignas(16) int8_t x_sp[kV5SpPadDim];
            pack_v5_xsp_from_tlin_q3(tab, t_lin_q3, disc_p, pmask, pot_idx, stab_idx, my_mob, opp_mob, use_mob, x_sp);

            // 3. Spatial-linear projection via ARM64 SDOT (or widening mul fallback)
            alignas(16) int16_t sp_q6[kV5Rank];
#if defined(__ARM_FEATURE_DOTPROD)
            const int8x16_t vx0 = vld1q_s8(x_sp);
            const int8x16_t vx1 = vcombine_s8(vld1_s8(x_sp + 16), vdup_n_s8(0));
            for (int og = 0; og < kV5OutGroups; ++og) {
                int32x4_t acc = vdupq_n_s32(0);
                acc = vdotq_laneq_s32(acc, vld1q_s8(sv.w_sp_packed[og][0]), vx0, 0);
                acc = vdotq_laneq_s32(acc, vld1q_s8(sv.w_sp_packed[og][1]), vx0, 1);
                acc = vdotq_laneq_s32(acc, vld1q_s8(sv.w_sp_packed[og][2]), vx0, 2);
                acc = vdotq_laneq_s32(acc, vld1q_s8(sv.w_sp_packed[og][3]), vx0, 3);
                acc = vdotq_laneq_s32(acc, vld1q_s8(sv.w_sp_packed[og][4]), vx1, 0);
                acc = vdotq_laneq_s32(acc, vld1q_s8(sv.w_sp_packed[og][5]), vx1, 1);
                const int16x4_t q6 = vmovn_s32(vrshrq_n_s32(acc, 4));
                vst1_s16(sp_q6 + og * 4, q6);
            }
#else
            for (int f = 0; f < kV5Rank; ++f) {
                const int og = f >> 2;
                const int o  = f & 3;
                int32_t acc = 0;
                for (int ig = 0; ig < kV5SpGroups; ++ig) {
                    const int8_t* wptr = &sv.w_sp_packed[og][ig][o * 4];
                    acc += static_cast<int32_t>(wptr[0]) * static_cast<int32_t>(x_sp[ig * 4 + 0])
                         + static_cast<int32_t>(wptr[1]) * static_cast<int32_t>(x_sp[ig * 4 + 1])
                         + static_cast<int32_t>(wptr[2]) * static_cast<int32_t>(x_sp[ig * 4 + 2])
                         + static_cast<int32_t>(wptr[3]) * static_cast<int32_t>(x_sp[ig * 4 + 3]);
                }
                sp_q6[f] = static_cast<int16_t>(asr32<4>(acc + 8));
            }
#endif

            // 4. 8-cell indices for T0, T3, T7, T10, T11
            const uint16x8_t x0 = vcombine_u16(vget_low_u16(v[0]), vget_high_u16(v[1]));
            const uint16x8_t x1 = vcombine_u16(vget_low_u16(v[4]), vget_high_u16(v[5]));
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
            init_pair32(bk.v_pat[kV5BankTypeOff[0] + luts.lr[static_cast<uint16_t>(i0)]],
                        bk.v_pat[kV5BankTypeOff[0] + luts.lr[static_cast<uint16_t>(i0 >> 16)]], a0_lo, a0_hi, a1_lo, a1_hi);
            init_pair32(bk.v_pat[kV5BankTypeOff[0] + luts.lr[static_cast<uint16_t>(i0 >> 32)]],
                        bk.v_pat[kV5BankTypeOff[0] + luts.lr[static_cast<uint16_t>(i0 >> 48)]], b0_lo, b0_hi, b1_lo, b1_hi);
            init_pair32(bk.v_pat[kV5BankTypeOff[1] + luts.t3[static_cast<uint16_t>(i1)]],
                        bk.v_pat[kV5BankTypeOff[1] + luts.t3[static_cast<uint16_t>(i1 >> 16)]], c0_lo, c0_hi, c1_lo, c1_hi);
            init_pair32(bk.v_pat[kV5BankTypeOff[1] + luts.t3[static_cast<uint16_t>(i1 >> 32)]],
                        bk.v_pat[kV5BankTypeOff[1] + luts.t3[static_cast<uint16_t>(i1 >> 48)]], d0_lo, d0_hi, d1_lo, d1_hi);

            add_pair32(bk.v_pat[kV5BankTypeOff[2] + luts.lr[static_cast<uint16_t>(i2)]],
                       bk.v_pat[kV5BankTypeOff[2] + luts.lr[static_cast<uint16_t>(i2 >> 16)]], a0_lo, a0_hi, a1_lo, a1_hi);
            add_pair32(bk.v_pat[kV5BankTypeOff[2] + luts.lr[static_cast<uint16_t>(i2 >> 32)]],
                       bk.v_pat[kV5BankTypeOff[2] + luts.lr[static_cast<uint16_t>(i2 >> 48)]], b0_lo, b0_hi, b1_lo, b1_hi);
            add_pair32(bk.v_pat[kV5BankTypeOff[3] + luts.lr[static_cast<uint16_t>(i3)]],
                       bk.v_pat[kV5BankTypeOff[3] + luts.lr[static_cast<uint16_t>(i3 >> 16)]], c0_lo, c0_hi, c1_lo, c1_hi);
            add_pair32(bk.v_pat[kV5BankTypeOff[4] + luts.t11[static_cast<uint16_t>(i3 >> 32)]],
                       bk.v_pat[kV5BankTypeOff[4] + luts.t11[static_cast<uint16_t>(i3 >> 48)]], d0_lo, d0_hi, d1_lo, d1_hi);

            add_pair32(bk.v_surplus[disc_p], bk.v_parity[pmask],   a0_lo, a0_hi, a1_lo, a1_hi);
            add_pair32(bk.v_potmob[pot_idx], bk.v_estab[stab_idx], b0_lo, b0_hi, b1_lo, b1_hi);
            if (use_mob) {
                add_pair32(bk.v_mymob[my_mob], bk.v_oppmob[opp_mob], c0_lo, c0_hi, c1_lo, c1_hi);
            }

            const int16x8_t s0_lo = vaddq_s16(vaddq_s16(vaddq_s16(a0_lo, b0_lo), vaddq_s16(c0_lo, d0_lo)),
                                              vaddq_s16(vld1q_s16(sv.bias +  0), vld1q_s16(sp_q6 +  0)));
            const int16x8_t s0_hi = vaddq_s16(vaddq_s16(vaddq_s16(a0_hi, b0_hi), vaddq_s16(c0_hi, d0_hi)),
                                              vaddq_s16(vld1q_s16(sv.bias +  8), vld1q_s16(sp_q6 +  8)));
            const int16x8_t s1_lo = vaddq_s16(vaddq_s16(vaddq_s16(a1_lo, b1_lo), vaddq_s16(c1_lo, d1_lo)),
                                              vaddq_s16(vld1q_s16(sv.bias + 16), vld1q_s16(sp_q6 + 16)));
            const int16x8_t s1_hi = vaddq_s16(vaddq_s16(vaddq_s16(a1_hi, b1_hi), vaddq_s16(c1_hi, d1_hi)),
                                              vaddq_s16(vld1q_s16(sv.bias + 24), vld1q_s16(sp_q6 + 24)));

            const int16x8_t vmin = vdupq_n_s16(-1024);
            const int16x8_t vmax = vdupq_n_s16(1024);
            const int16x8_t z0_lo = vminq_s16(vmaxq_s16(s0_lo, vmin), vmax);
            const int16x8_t z0_hi = vminq_s16(vmaxq_s16(s0_hi, vmin), vmax);
            const int16x8_t z1_lo = vminq_s16(vmaxq_s16(s1_lo, vmin), vmax);
            const int16x8_t z1_hi = vminq_s16(vmaxq_s16(s1_hi, vmin), vmax);

            const int16x8_t vzero = vdupq_n_s16(0);
            auto eval_screlu_half = [&](int16x8_t z, const int16_t* wp, const int16_t* wn) noexcept -> int32x4_t {
                const int16x8_t sq = vcombine_s16(
                    vqrshrn_n_s32(vmull_s16(vget_low_s16(z), vget_low_s16(z)), 5),
                    vqrshrn_n_s32(vmull_high_s16(z, z), 5));
                const int16x8_t w = vbslq_s16(vcgeq_s16(z, vzero), vld1q_s16(wp), vld1q_s16(wn));
                return vmlal_high_s16(vmull_s16(vget_low_s16(w), vget_low_s16(sq)), w, sq);
            };
            auto eval_pair_half = [&](int16x8_t za, int16x8_t zb, const int16_t* wp) noexcept -> int32x4_t {
                const int16x8_t a = vmaxq_s16(za, vzero);
                const int16x8_t b = vmaxq_s16(zb, vzero);
                const int16x8_t pq = vcombine_s16(
                    vqrshrn_n_s32(vmull_s16(vget_low_s16(a), vget_low_s16(b)), 5),
                    vqrshrn_n_s32(vmull_high_s16(a, b), 5));
                const int16x8_t w = vld1q_s16(wp);
                return vmlal_high_s16(vmull_s16(vget_low_s16(w), vget_low_s16(pq)), w, pq);
            };

            const int32x4_t ds_a = eval_screlu_half(z0_lo, sv.w_pos +  0, sv.w_neg +  0);
            const int32x4_t ds_b = eval_screlu_half(z0_hi, sv.w_pos +  8, sv.w_neg +  8);
            const int32x4_t ds_c = eval_screlu_half(z1_lo, sv.w_pos + 16, sv.w_neg + 16);
            const int32x4_t ds_d = eval_screlu_half(z1_hi, sv.w_pos + 24, sv.w_neg + 24);
            const int32x4_t pr_a = eval_pair_half(z0_lo, z1_lo, sv.w_pair + 0);
            const int32x4_t pr_b = eval_pair_half(z0_hi, z1_hi, sv.w_pair + 8);

            const int64_t dot = vaddvq_s64(vaddq_s64(vaddq_s64(vpaddlq_s32(ds_a), vpaddlq_s32(ds_b)),
                                                     vaddq_s64(vpaddlq_s32(ds_c), vpaddlq_s32(ds_d))))
                              + vaddvq_s64(vaddq_s64(vpaddlq_s32(pr_a), vpaddlq_s32(pr_b)));
            int32_t out = asr64_8(dot + 128);
            if (use_mob) {
                const int mdiff = 32 + static_cast<int>(my_mob) - static_cast<int>(opp_mob);
                out += static_cast<int32_t>(sv.lin_mymob[my_mob])
                     + static_cast<int32_t>(sv.lin_oppmob[opp_mob])
                     + static_cast<int32_t>(sv.lin_mob_diff[mdiff]);
            }
            return out;
        } else {
            (void)v5; (void)tab; (void)st; (void)v; (void)luts;
            (void)disc_p; (void)pmask; (void)pot_idx; (void)stab_idx;
            (void)my_mob; (void)opp_mob;
            return 0;
        }
    }
#endif

private:
