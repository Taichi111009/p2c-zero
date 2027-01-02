// Responsibility: StageMetaV3, stack incremental state, eval_d1_nws_batch_v3_pure, evaluate_d1_child.
// Included inside class P2CoreEvalBase; complete member functions only.

    static constexpr uint64_t pack_ds_meta(uint8_t disc_p, uint8_t pmask,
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

    struct alignas(64) StageMetaV3 {
        int32_t linear_bias = 0;                   //  4 B
        int32_t glob_pad = 0;                      //  4 B
        uint8_t stage_shift_a = 7u;                //  1 B
        uint8_t stage_shift_b = 6u;                //  1 B
        uint8_t stage_shift_c = 6u;                //  1 B
        uint8_t pad0 = 0u;                         //  1 B
        int16_t parity_lut[kParityStates]{};       // 32 B
        int16_t edge_stab_diff[kEdgeStabStates]{}; // 66 B
        int16_t potmob_diff[kPotMobStates]{};      //130 B
        int16_t surplus[kSurplusStates]{};         //130 B
        uint8_t pad1[14]{};                        // -> exact 384 B (6 cache lines)
    };
    static_assert(sizeof(StageMetaV3) == 384, "StageMetaV3 must be 384 bytes");

    explicit P2CoreEvalBase(std::shared_ptr<const Weights> weights = nullptr,
                        bool use_nl_head = true,
                        bool use_sigma   = true)
        : weights_(weights ? std::move(weights) : []() {
              auto w = std::make_shared<Weights>();
              if constexpr (CanonD4) (void)w->build_canon_v3();
              return w;
          }()),
          num_stages_(static_cast<int>(weights_->stages.size())),
          use_nl_head_(use_nl_head),
          use_sigma_(CanonD4 ? false : use_sigma) {
        if constexpr (CanonD4) {
            (void)weights_->has_canon_v3();
        }
        if constexpr (PatternVer >= 3) {
            const int ns = std::min(num_stages_, kMaxStages);
            for (int st = 0; st < ns; ++st) {
                const auto& tab = weights_->stages[static_cast<size_t>(st)];
                int32_t max_par = 0, max_pot = 0, max_est = 0;
                for (int i = 0; i < kParityStates; ++i)
                    max_par = std::max<int32_t>(max_par, std::abs(static_cast<int32_t>(tab.parity_lut[i])));
                for (int i = 0; i < kPotMobStates; ++i)
                    max_pot = std::max<int32_t>(max_pot, std::abs(static_cast<int32_t>(tab.potmob_diff[i])));
                for (int i = 0; i < kEdgeStabStates; ++i)
                    max_est = std::max<int32_t>(max_est, std::abs(static_cast<int32_t>(tab.edge_stab_diff[i])));
                const int32_t gp = (max_par + max_pot + max_est + 7) >> 3;
                stage_max_glob_units_[static_cast<size_t>(st)] = gp;
                if constexpr (PatternVer == 3 && !CanonD4) {
                    StageMetaV3& meta = stage_meta_v3_[static_cast<size_t>(st)];
                    meta.linear_bias   = tab.linear_bias;
                    meta.glob_pad      = gp;
                    meta.stage_shift_a = tab.stage_shift_a;
                    meta.stage_shift_b = tab.stage_shift_b;
                    meta.stage_shift_c = tab.stage_shift_c;
                    for (int i = 0; i < kParityStates; ++i)    meta.parity_lut[i]     = tab.parity_lut[i];
                    for (int i = 0; i < kEdgeStabStates; ++i)  meta.edge_stab_diff[i] = tab.edge_stab_diff[i];
                    for (int i = 0; i < kPotMobStates; ++i)    meta.potmob_diff[i]    = tab.potmob_diff[i];
                    for (int i = 0; i < kSurplusStates; ++i)   meta.surplus[i]        = tab.surplus[i];
                }
            }
        }
        refresh_ds_cache();
        reset(0ULL, 0ULL);
    }

    __attribute__((always_inline)) inline const PatternTables& active_tables() const noexcept {
        if constexpr (PatternVer == 3 && !CanonD4) {
            return *active_tbl_ptr_;
        } else {
            return kTables;
        }
    }

    __attribute__((always_inline)) inline const auto& active_stage(int st_id) const noexcept {
        if constexpr (PatternVer == 3 && !CanonD4) {
            return active_stages_ptr_[static_cast<size_t>(st_id)];
        } else if constexpr (CanonD4) {
            return weights_->canon_stages[static_cast<size_t>(st_id)];
        } else {
            return weights_->stages[static_cast<size_t>(st_id)];
        }
    }

    __attribute__((always_inline)) inline const uint8_t* active_var_ptr(int st_id) const noexcept {
        if constexpr (PatternVer == 3 && !CanonD4) {
            return active_var_stages_ptr_[static_cast<size_t>(st_id)].var;
        } else {
            return weights_->var_ptr(st_id);
        }
    }

    void refresh_ds_cache() noexcept {
        ds32_pure_ptr_ = nullptr;
        ds32_l2_ptr_ = nullptr;
        ds32_p10_ptr_ = nullptr;
        p10_luts_ptr_ = nullptr;
        ds32_stage_mask_ = 0ULL;
        ds32_has_lin_mob_ = false;
        if constexpr (PatternVer == 3 && !CanonD4) {
            active_tbl_ptr_        = &kTables;
            active_stages_ptr_     = weights_ ? weights_->stages.data() : nullptr;
            active_var_stages_ptr_ = weights_ ? weights_->var_stages.data() : nullptr;
            if (weights_ && weights_->has_dual_screlu_p10()) {
                rt_v3_ = weights_->ensure_runtime_v3();
                if (rt_v3_) {
                    active_tbl_ptr_        = &rt_v3_->tbl;
                    active_stages_ptr_     = rt_v3_->stages.data();
                    active_var_stages_ptr_ = rt_v3_->var_stages.data();
                }
                if (use_nl_head_) {
#if defined(__ARM_NEON) || defined(__aarch64__)
                    if (rt_v3_ && rt_v3_->p10_luts) {
                        ds32_p10_ptr_ = &weights_->ds_p10_table[0];
                        p10_luts_ptr_ = rt_v3_->p10_luts.get();
                    }
#else
                    ds32_p10_ptr_ = &weights_->ds_p10_table[0];
                    p10_luts_ptr_ = &p10_canon_luts();
#endif
                    if (ds32_p10_ptr_ != nullptr) {
                        for (int st = 0; st < kMaxStages; ++st) {
                            if (ds32_p10_ptr_->stage_enabled[st] != 0u) {
                                ds32_stage_mask_ |= (1ULL << st);
                                if (ds32_p10_ptr_->use_exact_mob != 0u && !ds32_has_lin_mob_) {
                                    const auto& sd = ds32_p10_ptr_->stages[st];
                                    bool nz = false;
                                    for (int m = 0; m < kMobStates && !nz; ++m) {
                                        if (sd.lin_mymob[m] != 0 || sd.lin_oppmob[m] != 0) nz = true;
                                    }
                                    for (int d = 0; d < kMobDiffStates && !nz; ++d) {
                                        if (sd.lin_mob_diff[d] != 0) nz = true;
                                    }
                                    if (nz) ds32_has_lin_mob_ = true;
                                }
                            }
                        }
                    }
                }
            } else if (weights_ && weights_->has_dual_screlu32() &&
                !weights_->ds_pat_ext_ptr()) {
                rt_v3_ = weights_->ensure_runtime_v3();
                if (rt_v3_) {
                    active_tbl_ptr_        = &rt_v3_->tbl;
                    active_stages_ptr_     = rt_v3_->stages.data();
                    active_var_stages_ptr_ = rt_v3_->var_stages.data();
                }
                if (use_nl_head_) {
#if defined(__ARM_NEON) || defined(__aarch64__)
                    if (rt_v3_ && !rt_v3_->ds32.empty()) {
                        ds32_pure_ptr_ = &rt_v3_->ds32[0];
                    }
#else
                    ds32_pure_ptr_ = &weights_->ds_table32[0];
#endif
                    if (ds32_pure_ptr_ != nullptr) {
                        ds32_l2_ptr_ = weights_->ds_l2_ptr();
                        for (int st = 0; st < kMaxStages; ++st) {
                            if (ds32_pure_ptr_->stage_enabled[st] != 0u) {
                                ds32_stage_mask_ |= (1ULL << st);
                                if (ds32_pure_ptr_->use_exact_mob != 0u && !ds32_has_lin_mob_) {
                                    const auto& sd = ds32_pure_ptr_->stages[st];
                                    bool nz = false;
                                    for (int m = 0; m < kMobStates && !nz; ++m) {
                                        if (sd.lin_mymob[m] != 0 || sd.lin_oppmob[m] != 0) nz = true;
                                    }
                                    for (int d = 0; d < kMobDiffStates && !nz; ++d) {
                                        if (sd.lin_mob_diff[d] != 0) nz = true;
                                    }
                                    if (nz) ds32_has_lin_mob_ = true;
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    int32_t stage_max_glob_units(int ply) const noexcept {
        return stage_max_glob_units_[static_cast<size_t>(stage_idx(ply))];
    }

    void set_use_nl_head(bool v) noexcept { use_nl_head_ = v; refresh_ds_cache(); }
    void set_use_sigma(bool v) noexcept   { use_sigma_   = CanonD4 ? false : v; }
    bool use_nl_head() const noexcept     { return use_nl_head_; }
    bool use_sigma() const noexcept       { return use_sigma_; }
    const std::shared_ptr<const Weights>& weights() const noexcept { return weights_; }

    // -------------------------------------------------------------------------
    // Phase E20 / E22-B Global Features (strictly D4-invariant, O(1) GPR / NEON)
    // -------------------------------------------------------------------------
    // Dedicated clockwise quadrant bit table (TL=1, TR=2, BR=4, BL=8).
    // NEVER confuse with endgame.hpp's raster-order QUADRANT_BIT!
    static constexpr std::array<uint8_t, 64> make_eval_clock_quad_bit() noexcept {
        std::array<uint8_t, 64> a{};
        for (int sq = 0; sq < 64; ++sq) {
            const int r = sq >> 3, c = sq & 7;
            a[static_cast<size_t>(sq)] = (r < 4) ? ((c < 4) ? 1u : 2u) : ((c >= 4) ? 4u : 8u);
        }
        return a;
    }
    static inline constexpr std::array<uint8_t, 64> kEvalClockQuadBit = make_eval_clock_quad_bit();

    // A/B switch on ARM64: false = Variant II (1 KiB corner-pre-subtracted L1D LUT),
    // true = Variant IV (zero-LUT NEON 8-edge Kogge-Stone prefix/suffix).
    static inline constexpr bool kZeroLutEdgeStab = false;

    // 0-popcount 9-instruction pure-GPR clockwise 4-quadrant parity mask
    __attribute__((always_inline)) static inline uint8_t quad_parity_mask(uint64_t P, uint64_t O) noexcept {
        uint64_t x = ~(P | O);
        x ^= (x >> 16);
        x ^= (x >> 8);
        x ^= (x >> 2);
        x ^= (x >> 1);
        return static_cast<uint8_t>((x & 1ULL) | ((x >> 3) & 2ULL) | ((x >> 34) & 4ULL) | ((x >> 29) & 8ULL));
    }

    // 1 KiB L1D-resident pre-composed & corner-pre-subtracted edge stability LUTs (Variant II)
    struct alignas(64) EdgeStabDiffLuts {
        int16_t stab_full[256]{};    // low byte = stab_pop8, high signed byte = 2*pop8 - 8
        int16_t stab_full_nc[256]{}; // low byte = stab_pop8_nc, high signed byte = 2*pop8_nc - 6
    };

    static inline const EdgeStabDiffLuts& edge_stab_diff_luts() noexcept {
        static const EdgeStabDiffLuts luts = []() {
            EdgeStabDiffLuts t{};
            for (int m = 0; m < 256; ++m) {
                uint8_t pre = 0u;
                for (int i = 0; i < 8 && ((m >> i) & 1); ++i) pre |= static_cast<uint8_t>(1u << i);
                uint8_t suf = 0u;
                for (int i = 7; i >= 0 && ((m >> i) & 1); --i) suf |= static_cast<uint8_t>(1u << i);
                const int p8        = __builtin_popcount(static_cast<unsigned>(m));
                const int sp        = __builtin_popcount(static_cast<unsigned>(pre | suf));
                const int cbits     = (m & 1) + (m >> 7);
                const int f_full    = (p8 << 1) - 8;
                const int f_full_nc = ((p8 - cbits) << 1) - 6;
                const uint16_t u_full = static_cast<uint16_t>(
                    (static_cast<uint32_t>(static_cast<uint8_t>(f_full)) << 8) | static_cast<uint32_t>(sp));
                const uint16_t u_nc = static_cast<uint16_t>(
                    (static_cast<uint32_t>(static_cast<uint8_t>(f_full_nc)) << 8) | static_cast<uint32_t>(sp - cbits));
                t.stab_full[m]    = static_cast<int16_t>(u_full);
                t.stab_full_nc[m] = static_cast<int16_t>(u_nc);
            }
            return t;
        }();
        return luts;
    }

#if defined(__ARM_NEON) || defined(__aarch64__)
    __attribute__((always_inline)) static inline void compute_pot_and_estab_idx_neon(
        uint64_t P, uint64_t O, uint8_t& out_pot_idx, uint8_t& out_stab_idx) noexcept {
        const uint64x2_t vPO  = vcombine_u64(vcreate_u64(P), vcreate_u64(O));
        const uint64x2_t vOP  = vextq_u64(vPO, vPO, 1);
        const uint64x2_t vEmp = vreinterpretq_u64_u8(vmvnq_u8(vreinterpretq_u8_u64(vorrq_u64(vPO, vOP))));

        // Separable 2-stage dilation for {pot_P, pot_O} simultaneously
        const uint64x2_t kNoH = vdupq_n_u64(0x7F7F7F7F7F7F7F7FULL);
        const uint64x2_t kNoA = vdupq_n_u64(0xFEFEFEFEFEFEFEFEULL);
        const uint64x2_t vh   = vorrq_u64(vOP, vorrq_u64(vshlq_n_u64(vandq_u64(vOP, kNoH), 1),
                                                         vshrq_n_u64(vandq_u64(vOP, kNoA), 1)));
        const uint64x2_t vPot = vandq_u64(vorrq_u64(vh, vorrq_u64(vshlq_n_u64(vh, 8), vshrq_n_u64(vh, 8))), vEmp);
        const uint8x16_t pcnt = vcntq_u8(vreinterpretq_u8_u64(vPot));
        const int8x8_t   pdiff = vsub_s8(vreinterpret_s8_u8(vget_low_u8(pcnt)),
                                         vreinterpret_s8_u8(vget_high_u8(pcnt)));
        const int d_pot = static_cast<int>(vaddv_s8(pdiff));
        out_pot_idx = static_cast<uint8_t>(std::clamp(d_pot + 32, 0, 64));

        // Zero-multiply 3-shift column pack for col0 (byte 0 / 8) and col7 (byte 7 / 15)
        if constexpr (kZeroLutEdgeStab) {
            uint64x2_t vc0 = vandq_u64(vPO, vdupq_n_u64(0x0101010101010101ULL));
            vc0 = vorrq_u64(vc0, vshrq_n_u64(vc0, 7));
            vc0 = vorrq_u64(vc0, vshrq_n_u64(vc0, 14));
            vc0 = vorrq_u64(vc0, vshrq_n_u64(vc0, 28));

            uint64x2_t vc7 = vandq_u64(vPO, vdupq_n_u64(0x8080808080808080ULL));
            vc7 = vorrq_u64(vc7, vshlq_n_u64(vc7, 7));
            vc7 = vorrq_u64(vc7, vshlq_n_u64(vc7, 14));
            vc7 = vorrq_u64(vc7, vshlq_n_u64(vc7, 28));

            static constexpr uint8_t kSelC0Arr[16] = {
                0xFFu, 0u, 0u, 0u, 0u, 0u, 0u, 0u,
                0xFFu, 0u, 0u, 0u, 0u, 0u, 0u, 0u
            };
            static constexpr uint8_t kIdxArr[8] = {0u, 7u, 16u, 23u, 8u, 15u, 24u, 31u};
            const uint8x16_t vCols = vbslq_u8(vld1q_u8(kSelC0Arr),
                                              vreinterpretq_u8_u64(vc0),
                                              vreinterpretq_u8_u64(vc7));
            const uint8x16x2_t tbl2 = {{vreinterpretq_u8_u64(vPO), vCols}};
            const uint8x8_t e8 = vqtbl2_u8(tbl2, vld1_u8(kIdxArr));

            // Variant IV: Zero-LUT 8-edge simultaneous Kogge-Stone prefix/suffix
            const uint8x8_t p1  = vand_u8(e8, vorr_u8(vshl_n_u8(e8, 1), vdup_n_u8(0x01u)));
            const uint8x8_t p2  = vand_u8(p1, vorr_u8(vshl_n_u8(p1, 2), vdup_n_u8(0x03u)));
            const uint8x8_t pre = vand_u8(p2, vorr_u8(vshl_n_u8(p2, 4), vdup_n_u8(0x0Fu)));

            const uint8x8_t s1  = vand_u8(e8, vorr_u8(vshr_n_u8(e8, 1), vdup_n_u8(0x80u)));
            const uint8x8_t s2  = vand_u8(s1, vorr_u8(vshr_n_u8(s1, 2), vdup_n_u8(0xC0u)));
            const uint8x8_t suf = vand_u8(s2, vorr_u8(vshr_n_u8(s2, 4), vdup_n_u8(0xF0u)));

            const uint8x8_t e8_swap = vext_u8(e8, e8, 4);
            const uint8x8_t full    = vceq_u8(vorr_u8(e8, e8_swap), vdup_n_u8(0xFFu));
            static constexpr uint8_t kNoCornerMask[8] = {
                0x7Eu, 0x7Eu, 0xFFu, 0xFFu, 0x7Eu, 0x7Eu, 0xFFu, 0xFFu
            };
            const uint8x8_t stab = vand_u8(vbsl_u8(full, e8, vorr_u8(pre, suf)), vld1_u8(kNoCornerMask));
            const uint8x8_t scnt = vcnt_u8(stab);
            const int8x8_t  diff = vsub_s8(vreinterpret_s8_u8(scnt),
                                           vreinterpret_s8_u8(vext_u8(scnt, scnt, 4)));
            const int8x8_t  sum2 = vpadd_s8(diff, diff);
            const int8x8_t  sum4 = vpadd_s8(sum2, sum2);
            const int d_stab = static_cast<int>(vget_lane_s8(sum4, 0));
            out_stab_idx = static_cast<uint8_t>(std::clamp(d_stab + 16, 0, 32));
        } else {
            // Variant II-GPR: 1 KiB corner-pre-subtracted L1D LUT with pure-GPR col0/col7 pack (zero NEON->GPR umov)
            const auto& luts = edge_stab_diff_luts();
            constexpr uint64_t kCol0Mask = 0x0101010101010101ULL;
            constexpr uint64_t kColMul   = 0x0102040810204080ULL;
            const uint8_t p_top = static_cast<uint8_t>(P);
            const uint8_t p_bot = static_cast<uint8_t>(P >> 56);
            const uint8_t o_top = static_cast<uint8_t>(O);
            const uint8_t o_bot = static_cast<uint8_t>(O >> 56);
            const uint8_t p_lft = static_cast<uint8_t>(((P & kCol0Mask) * kColMul) >> 56);
            const uint8_t o_lft = static_cast<uint8_t>(((O & kCol0Mask) * kColMul) >> 56);
            const uint8_t p_rgt = static_cast<uint8_t>((((P >> 7) & kCol0Mask) * kColMul) >> 56);
            const uint8_t o_rgt = static_cast<uint8_t>((((O >> 7) & kCol0Mask) * kColMul) >> 56);

            auto edge_nc = [&](uint8_t pm, uint8_t om) noexcept -> int {
                const int32_t vp = static_cast<int32_t>(luts.stab_full_nc[pm]);
                const int32_t vo = static_cast<int32_t>(luts.stab_full_nc[om]);
                const int32_t f_d = asr32<8>(vp);
                const int32_t o_d = (vp & 0xFF) - (vo & 0xFF);
                const int32_t mask = -static_cast<int32_t>(static_cast<uint8_t>(pm | om) == 0xFFu);
                return o_d ^ ((o_d ^ f_d) & mask);
            };
            auto edge_c = [&](uint8_t pm, uint8_t om) noexcept -> int {
                const int32_t vp = static_cast<int32_t>(luts.stab_full[pm]);
                const int32_t vo = static_cast<int32_t>(luts.stab_full[om]);
                const int32_t f_d = asr32<8>(vp);
                const int32_t o_d = (vp & 0xFF) - (vo & 0xFF);
                const int32_t mask = -static_cast<int32_t>(static_cast<uint8_t>(pm | om) == 0xFFu);
                return o_d ^ ((o_d ^ f_d) & mask);
            };
            const int d = edge_nc(p_top, o_top)
                        + edge_nc(p_bot, o_bot)
                        + edge_c(p_lft, o_lft)
                        + edge_c(p_rgt, o_rgt);
            out_stab_idx = static_cast<uint8_t>(std::clamp(d + 16, 0, 32));
        }
    }
#endif

    __attribute__((always_inline)) static inline void compute_pot_and_estab_idx_scalar(
        uint64_t P, uint64_t O, uint8_t& out_pot_idx, uint8_t& out_stab_idx) noexcept {
        constexpr uint64_t kNoH = 0x7F7F7F7F7F7F7F7FULL;
        constexpr uint64_t kNoA = 0xFEFEFEFEFEFEFEFEULL;
        const uint64_t emp = ~(P | O);

        // Separable 2-stage dilation for {pot_P, pot_O}
        const uint64_t vh_o  = O | ((O & kNoH) << 1) | ((O & kNoA) >> 1);
        const uint64_t pot_P = (vh_o | (vh_o << 8) | (vh_o >> 8)) & emp;
        const uint64_t vh_p  = P | ((P & kNoH) << 1) | ((P & kNoA) >> 1);
        const uint64_t pot_O = (vh_p | (vh_p << 8) | (vh_p >> 8)) & emp;
        const int d_pot = bb::popcount(pot_P) - bb::popcount(pot_O);
        out_pot_idx = static_cast<uint8_t>(std::clamp(d_pot + 32, 0, 64));

        // Zero-multiply 3-shift column pack + 1 KiB corner-pre-subtracted LUT (Variant II)
        auto pack_c0 = [](uint64_t x) noexcept -> uint8_t {
            uint64_t c = x & 0x0101010101010101ULL;
            c |= (c >> 7);
            c |= (c >> 14);
            c |= (c >> 28);
            return static_cast<uint8_t>(c);
        };
        auto pack_c7 = [](uint64_t x) noexcept -> uint8_t {
            uint64_t c = x & 0x8080808080808080ULL;
            c |= (c << 7);
            c |= (c << 14);
            c |= (c << 28);
            return static_cast<uint8_t>(c >> 56);
        };
        const auto& luts = edge_stab_diff_luts();
        const uint8_t p_top = static_cast<uint8_t>(P);
        const uint8_t o_top = static_cast<uint8_t>(O);
        const uint8_t p_bot = static_cast<uint8_t>(P >> 56);
        const uint8_t o_bot = static_cast<uint8_t>(O >> 56);
        const uint8_t p_lft = pack_c0(P);
        const uint8_t o_lft = pack_c0(O);
        const uint8_t p_rgt = pack_c7(P);
        const uint8_t o_rgt = pack_c7(O);

        auto edge_nc = [&](uint8_t pm, uint8_t om) noexcept -> int {
            const int32_t vp = static_cast<int32_t>(luts.stab_full_nc[pm]);
            const int32_t vo = static_cast<int32_t>(luts.stab_full_nc[om]);
            const int32_t f_d = asr32<8>(vp);
            const int32_t o_d = (vp & 0xFF) - (vo & 0xFF);
            const int32_t mask = -static_cast<int32_t>(static_cast<uint8_t>(pm | om) == 0xFFu);
            return o_d ^ ((o_d ^ f_d) & mask);
        };
        auto edge_c = [&](uint8_t pm, uint8_t om) noexcept -> int {
            const int32_t vp = static_cast<int32_t>(luts.stab_full[pm]);
            const int32_t vo = static_cast<int32_t>(luts.stab_full[om]);
            const int32_t f_d = asr32<8>(vp);
            const int32_t o_d = (vp & 0xFF) - (vo & 0xFF);
            const int32_t mask = -static_cast<int32_t>(static_cast<uint8_t>(pm | om) == 0xFFu);
            return o_d ^ ((o_d ^ f_d) & mask);
        };
        const int d = edge_nc(p_top, o_top)
                    + edge_nc(p_bot, o_bot)
                    + edge_c(p_lft, o_lft)
                    + edge_c(p_rgt, o_rgt);
        out_stab_idx = static_cast<uint8_t>(std::clamp(d + 16, 0, 32));
    }

    static inline uint8_t potmob_diff_idx(uint64_t P, uint64_t O) noexcept {
        uint8_t pot_idx = 32u, stab_idx = 16u;
#if defined(__ARM_NEON) || defined(__aarch64__)
        compute_pot_and_estab_idx_neon(P, O, pot_idx, stab_idx);
#else
        compute_pot_and_estab_idx_scalar(P, O, pot_idx, stab_idx);
#endif
        (void)stab_idx;
        return pot_idx;
    }

    static inline uint8_t edge_stab_diff_idx(uint64_t P, uint64_t O) noexcept {
        uint8_t pot_idx = 32u, stab_idx = 16u;
#if defined(__ARM_NEON) || defined(__aarch64__)
        compute_pot_and_estab_idx_neon(P, O, pot_idx, stab_idx);
#else
        compute_pot_and_estab_idx_scalar(P, O, pot_idx, stab_idx);
#endif
        (void)pot_idx;
        return stab_idx;
    }

    // D4-equivariant 4-quadrant bilinear feature vector f[0..7] (computed in exact dyadic double
    // so sums over q=0..3 are 100% associative and bit-exact across all 8 D4 symmetries).
    static inline void compute_quad_bilinear_features(const StageTableV3& tab,
                                                      const uint16_t eff[kNumPatterns],
                                                      uint8_t pmask,
                                                      uint8_t disc_p,
                                                      uint8_t disc_o,
                                                      double out_f[kQuadBilinearDim]) noexcept {
        const int8_t*  w8  = tab.w_i8;
        const int16_t* w16 = tab.w_i16;
        const double sA = static_cast<double>(1u << tab.stage_shift_a) / 1024.0;
        const double sB = static_cast<double>(1u << tab.stage_shift_b) / 1024.0;
        const double sC = static_cast<double>(1u << tab.stage_shift_c) / 1024.0;

        double e_side[4];
        for (int s = 0; s < 4; ++s) {
            const int32_t sum8 =
                static_cast<int32_t>(w8[kV3I8Off[0]  + eff[0  + s]]) +
                static_cast<int32_t>(w8[kV3I8Off[1]  + eff[4  + s]]) +
                static_cast<int32_t>(w8[kV3I8Off[14] + eff[56 + s]]);
            e_side[s] = static_cast<double>(sum8) * sA;
        }

        double vc[4], ve[4], vi[4], vp[4];
        const double d7_main = static_cast<double>(
            static_cast<int32_t>(w16[kV3I16Off[12] + eff[48]]) +
            static_cast<int32_t>(w16[kV3I16Off[12] + eff[50]])) * (0.5 / 1024.0);
        const double d7_anti = static_cast<double>(
            static_cast<int32_t>(w16[kV3I16Off[12] + eff[49]]) +
            static_cast<int32_t>(w16[kV3I16Off[12] + eff[51]])) * (0.5 / 1024.0);

        for (int q = 0; q < 4; ++q) {
            const int q_prev = (q + 3) & 3;
            const int32_t c8 =
                static_cast<int32_t>(w8[kV3I8Off[3] + eff[12 + q]]) +
                static_cast<int32_t>(w8[kV3I8Off[4] + eff[16 + q]]) +
                static_cast<int32_t>(w8[kV3I8Off[4] + eff[20 + q_prev]]);
            const int32_t c16 =
                static_cast<int32_t>(w8[kV3I8Off[2] + eff[8  + q]]) +
                static_cast<int32_t>(w8[kV3I8Off[5] + eff[24 + q]]);
            vc[q] = std::clamp(static_cast<double>(c8) * sA + static_cast<double>(c16) * sB, -16.0, 16.0);
            ve[q] = std::clamp(0.5 * (e_side[q] + e_side[q_prev]), -16.0, 16.0);
            const double in_val = static_cast<double>(w8[kV3I8Off[6] + eff[28 + q]]) * sC
                                + ((q & 1) ? d7_anti : d7_main);
            vi[q] = std::clamp(in_val, -16.0, 16.0);
            vp[q] = ((pmask >> q) & 1u) ? 1.0 : -1.0;
        }

        const double m_ctx = static_cast<double>(static_cast<int>(disc_p) - static_cast<int>(disc_o)) * 0.0625;
        out_f[0] = 0.25 * (vc[0] * ve[0] + vc[1] * ve[1] + vc[2] * ve[2] + vc[3] * ve[3]);
        out_f[1] = 0.25 * (vc[0] * vi[0] + vc[1] * vi[1] + vc[2] * vi[2] + vc[3] * vi[3]);
        out_f[2] = 0.25 * (ve[0] * vi[0] + ve[1] * vi[1] + ve[2] * vi[2] + ve[3] * vi[3]);
        out_f[3] = 0.25 * (vc[0] * vp[0] + vc[1] * vp[1] + vc[2] * vp[2] + vc[3] * vp[3]);
        out_f[4] = 0.25 * (ve[0] * vp[0] + ve[1] * vp[1] + ve[2] * vp[2] + ve[3] * vp[3]);
        out_f[5] = 0.25 * (vc[0] * vc[1] + vc[1] * vc[2] + vc[2] * vc[3] + vc[3] * vc[0]);
        out_f[6] = 0.50 * (vc[0] * vc[2] + vc[1] * vc[3]);
        out_f[7] = 0.25 * (vc[0] + vc[1] + vc[2] + vc[3]) * m_ctx;
    }

    static inline int32_t eval_quad_bilinear_q3(const StageTableV3& tab,
                                                const uint16_t eff[kNumPatterns],
                                                uint8_t pmask,
                                                uint8_t disc_p,
                                                uint8_t disc_o) noexcept {
        double f[kQuadBilinearDim];
        compute_quad_bilinear_features(tab, eff, pmask, disc_p, disc_o, f);
        double res = 0.0;
        for (int i = 0; i < kQuadBilinearDim; ++i) {
            res += static_cast<double>(tab.qb_w[i]) * f[i];
        }
        res = std::clamp(res, -12.0, 12.0);
        return static_cast<int32_t>(std::lround(res * 1024.0));
    }

    template <typename FmTable, typename V2Head = void>
    static inline int32_t eval_folded_fm_q3_from_eff(const FmTable& fm,
                                                      int st,
                                                      const uint16_t eff[kNumPatterns],
                                                      uint8_t disc_p,
                                                      uint8_t pmask,
                                                      uint8_t pot_idx,
                                                      uint8_t stab_idx,
                                                      const V2Head* v2 = nullptr) noexcept {
        constexpr int Rank = static_cast<int>(sizeof(fm.fm_bias[0]) / sizeof(fm.fm_bias[0][0]));
        if (fm.stage_enabled[st] == 0u) return 0;
        int16_t S[Rank];
        for (int f = 0; f < Rank; ++f) S[f] = fm.fm_bias[st][f];

        auto add_vec = [&](const int8_t* ptr) noexcept {
            for (int f = 0; f < Rank; ++f) S[f] = static_cast<int16_t>(S[f] + ptr[f]);
        };
        if constexpr (PatternVer == 4) {
            for (int p = 0;  p < 4;  ++p) add_vec(fm.v_pat[0][fast_mod_6561(eff[p])]);
            for (int p = 4;  p < 8;  ++p) add_vec(fm.v_pat[1][fast_mod_6561(eff[p])]);
            for (int p = 20; p < 24; ++p) add_vec(fm.v_pat[2][fast_mod_6561(eff[p])]);
            for (int p = 32; p < 34; ++p) add_vec(fm.v_pat[3][eff[p]]);
            for (int p = 34; p < 36; ++p) add_vec(fm.v_pat[4][eff[p]]);
        } else {
            for (int p = 0;  p < 4;  ++p) add_vec(fm.v_pat[0][fm_idx_lr5(eff[p])]);
            for (int p = 12; p < 16; ++p) add_vec(fm.v_pat[1][fm_idx_t3(eff[p])]);
            for (int p = 32; p < 36; ++p) add_vec(fm.v_pat[2][fm_idx_lr5(eff[p])]);
            for (int p = 44; p < 46; ++p) add_vec(fm.v_pat[3][fm_idx_lr5(eff[p])]);
            for (int p = 46; p < 48; ++p) add_vec(fm.v_pat[4][eff[p]]);
        }
        add_vec(fm.v_surplus[disc_p]);
        add_vec(fm.v_parity[pmask]);
        add_vec(fm.v_potmob[pot_idx]);
        add_vec(fm.v_estab[stab_idx]);

        int32_t dot = 0;
        for (int f = 0; f < Rank; ++f) {
            const int32_t sc   = std::clamp<int32_t>(S[f], -1024, 1024);
            const int16_t sq_q = static_cast<int16_t>(std::min<int32_t>((sc * sc + 16) >> 5, 32767));
            dot += static_cast<int32_t>(fm.alpha[st][f]) * static_cast<int32_t>(sq_q);
        }
        int32_t q3 = asr32<8>(dot + 128);
        if constexpr (false) { (void)v2; }
        return q3;
    }

    static inline int32_t asr64_8(int64_t x) noexcept {
        if (x >= 0) return static_cast<int32_t>(static_cast<uint64_t>(x) >> 8);
        const uint64_t neg = 0ULL - static_cast<uint64_t>(x);
        const uint64_t q   = (neg + 255ULL) >> 8;
        return -static_cast<int32_t>(q);
    }

    static inline int32_t asr64_10(int64_t x) noexcept {
        if (x >= 0) return static_cast<int32_t>(static_cast<uint64_t>(x) >> 10);
        const uint64_t neg = 0ULL - static_cast<uint64_t>(x);
        const uint64_t q   = (neg + 1023ULL) >> 10;
        return -static_cast<int32_t>(q);
    }

    template <typename DsTable, typename PatExtT = void, typename L2HeadT = void>
    static inline int32_t eval_dual_screlu_q3_from_eff(const DsTable& ds,
                                                       int st,
                                                       const uint16_t eff[kNumPatterns],
                                                       uint8_t disc_p,
                                                       uint8_t pmask,
                                                       uint8_t pot_idx,
                                                       uint8_t stab_idx,
                                                       uint8_t my_mob = 0u,
                                                       uint8_t opp_mob = 0u,
                                                       const PatExtT* pat_ext = nullptr,
                                                       const L2HeadT* l2_head = nullptr) noexcept {
        if (ds.stage_enabled[st] == 0u) return 0;
        static constexpr int kRank = DsTable::kRank;
        const auto& sd = ds.stages[st];
        int16_t S[kRank];
        for (int f = 0; f < kRank; ++f) S[f] = sd.bias[f];

        auto add_vec = [&](const int8_t* ptr) noexcept {
            for (int f = 0; f < kRank; ++f) S[f] = static_cast<int16_t>(S[f] + ptr[f]);
        };
        if constexpr (PatternVer == 4) {
            for (int p = 0;  p < 4;  ++p) add_vec(ds.v_pat[0][fast_mod_6561(eff[p])]);
            for (int p = 4;  p < 8;  ++p) add_vec(ds.v_pat[1][fast_mod_6561(eff[p])]);
            for (int p = 20; p < 24; ++p) add_vec(ds.v_pat[2][fast_mod_6561(eff[p])]);
            for (int p = 32; p < 34; ++p) add_vec(ds.v_pat[3][eff[p]]);
            for (int p = 34; p < 36; ++p) add_vec(ds.v_pat[4][eff[p]]);
        } else {
            for (int p = 0;  p < 4;  ++p) add_vec(ds.v_pat[0][fm_idx_lr5(eff[p])]);
            for (int p = 12; p < 16; ++p) add_vec(ds.v_pat[1][fm_idx_t3(eff[p])]);
            for (int p = 32; p < 36; ++p) add_vec(ds.v_pat[2][fm_idx_lr5(eff[p])]);
            for (int p = 44; p < 46; ++p) add_vec(ds.v_pat[3][fm_idx_lr5(eff[p])]);
            for (int p = 46; p < 48; ++p) add_vec(ds.v_pat[4][eff[p]]);
            if constexpr (PatternVer == 3 && kRank == 32) {
                if constexpr (false) { (void)pat_ext; }
            }
        }
        if constexpr (!(PatternVer == 3 && kRank == 32)) {
            (void)pat_ext;
        }
        add_vec(ds.v_surplus[disc_p]);
        add_vec(ds.v_parity[pmask]);
        add_vec(ds.v_potmob[pot_idx]);
        add_vec(ds.v_estab[stab_idx]);
        if (ds.use_exact_mob != 0u) {
            add_vec(ds.v_mymob[my_mob]);
            add_vec(ds.v_oppmob[opp_mob]);
        }

        int32_t sc_arr[kRank];
        int8_t  u_l2[64]{};
        const bool use_l2 = (PatternVer == 3 && kRank == 32 &&
                             std::is_same_v<L2HeadT, DualScreluL2Table> &&
                             l2_head != nullptr);
        int64_t dot = 0;
        for (int f = 0; f < kRank; ++f) {
            const int32_t sc   = std::clamp<int32_t>(S[f], -1024, 1024);
            sc_arr[f] = sc;
            const int16_t sq_q = static_cast<int16_t>(std::min<int32_t>((sc * sc + 16) >> 5, 32767));
            const int32_t w_ef = (sc >= 0) ? static_cast<int32_t>(sd.w_pos[f]) : static_cast<int32_t>(sd.w_neg[f]);
            dot += static_cast<int64_t>(w_ef) * static_cast<int64_t>(sq_q);
            if constexpr (PatternVer == 3 && kRank == 32 && std::is_same_v<L2HeadT, DualScreluL2Table>) {
                if (use_l2) {
                    const int8_t mag = static_cast<int8_t>(std::min<int32_t>((static_cast<int32_t>(sq_q) + 128) >> 8, 127));
                    if (sc >= 0) {
                        u_l2[f]      = mag;
                        u_l2[32 + f] = 0;
                    } else {
                        u_l2[f]      = 0;
                        u_l2[32 + f] = mag;
                    }
                }
            }
        }
        if (ds.use_pairwise != 0u) {
            for (int off = 0; off < kRank; off += 16) {
                for (int k = 0; k < 8; ++k) {
                    const int32_t prod = sc_arr[off + k] * sc_arr[off + 8 + k];
                    const int32_t p16  = prod + 16;
                    const int32_t q    = (p16 >= 0) ? (p16 >> 5) : -(((-p16) + 31) >> 5);
                    const int16_t pq   = static_cast<int16_t>(std::clamp<int32_t>(q, -32768, 32767));
                    dot += static_cast<int64_t>(sd.w_pair[(off >> 1) + k]) * static_cast<int64_t>(pq);
                }
            }
        }
        int32_t out = asr64_8(dot + 128);
        if constexpr (PatternVer == 3 && kRank == 32 && std::is_same_v<L2HeadT, DualScreluL2Table>) {
            if (l2_head != nullptr && l2_head->enabled != 0u) {
                const auto& l2s = l2_head->stages[st];
                int64_t dot2 = 0;
                for (int j = 0; j < kDsL2Dim; ++j) {
                    int32_t z2 = l2s.b1[j];
                    for (int i = 0; i < 64; ++i) {
                        z2 += static_cast<int32_t>(l2s.w1[j][i]) * static_cast<int32_t>(u_l2[i]);
                    }
                    const int32_t c2 = std::clamp<int32_t>(asr32<7>(z2 + 64), 0, 256);
                    const int16_t a2 = static_cast<int16_t>((c2 * c2 + 2) >> 2);
                    dot2 += static_cast<int64_t>(l2s.w2[j]) * static_cast<int64_t>(a2);
                }
                out += asr64_10(dot2 + 512);
            }
        } else {
            (void)l2_head; (void)u_l2; (void)use_l2;
        }
        if (ds.use_exact_mob != 0u) {
            const int mdiff = 32 + static_cast<int>(my_mob) - static_cast<int>(opp_mob);
            out += static_cast<int32_t>(sd.lin_mymob[my_mob])
                 + static_cast<int32_t>(sd.lin_oppmob[opp_mob])
                 + static_cast<int32_t>(sd.lin_mob_diff[mdiff]);
        }
        return out;
    }

    void reset(uint64_t P, uint64_t O) noexcept {
        sp_ = 0;
        overflow_depth_ = 0;
        EvalFrame& cur = stack_[0];
        cur.stm = 0u;
        if constexpr (kHasSurplus) {
            cur.p_cnt = static_cast<uint8_t>(bb::popcount(P));
            cur.o_cnt = static_cast<uint8_t>(bb::popcount(O));
        } else {
            cur.p_cnt = 0u;
            cur.o_cnt = 0u;
        }
        if constexpr (kHasGlobalFeats) {
            cur.cur_P  = P;
            cur.cur_O  = O;
            cur.parity = quad_parity_mask(P, O);
        }
        const auto& tbl = active_tables();
        for (int p = 0; p < kNumPatterns; ++p) {
            cur.idx[p] = static_cast<uint16_t>(tbl.pats[static_cast<size_t>(p)].empty_idx);
        }
        uint64_t m = P;
        while (m) {
            const int sq = __builtin_ctzll(m);
            m &= (m - 1ULL);
            const uint8_t cnt = tbl.sq_count[static_cast<size_t>(sq)];
            const auto& lst   = tbl.sq_updates[static_cast<size_t>(sq)];
            for (uint8_t i = 0; i < cnt; ++i) {
                cur.idx[lst[i].pat] = static_cast<uint16_t>(cur.idx[lst[i].pat] - lst[i].pow3);
            }
        }
        m = O;
        while (m) {
            const int sq = __builtin_ctzll(m);
            m &= (m - 1ULL);
            const uint8_t cnt = tbl.sq_count[static_cast<size_t>(sq)];
            const auto& lst   = tbl.sq_updates[static_cast<size_t>(sq)];
            for (uint8_t i = 0; i < cnt; ++i) {
                cur.idx[lst[i].pat] = static_cast<uint16_t>(cur.idx[lst[i].pat] + lst[i].pow3);
            }
        }
    }

    void make_move(uint64_t /*P*/, uint64_t /*O*/, int sq, uint64_t flipped) noexcept {
        assert(sp_ + 1 < kMaxStackDepth);
        if (__builtin_expect(sp_ + 1 >= kMaxStackDepth, 0)) {
            ++overflow_depth_;
            return;
        }
        const EvalFrame& src = stack_[sp_];
        EvalFrame& dst = stack_[sp_ + 1];
        uint8_t nf = 0u;
        apply_move_delta_copy(src.idx, dst.idx, sq, flipped, src.stm != 0u, nf, active_tables());
        dst.stm = src.stm ^ 1u;
        if constexpr (kHasSurplus) {
            dst.p_cnt = static_cast<uint8_t>(src.o_cnt - nf);
            dst.o_cnt = static_cast<uint8_t>(src.p_cnt + 1u + nf);
        }
        if constexpr (kHasGlobalFeats) {
            dst.cur_P  = src.cur_O ^ flipped;
            dst.cur_O  = src.cur_P | (1ULL << sq) | flipped;
            dst.parity = static_cast<uint8_t>(src.parity ^ kEvalClockQuadBit[static_cast<size_t>(sq)]);
        }
        ++sp_;
    }

    void unmake_move(uint64_t /*P*/, uint64_t /*O*/, int /*sq*/, uint64_t /*flipped*/) noexcept {
        if (__builtin_expect(overflow_depth_ > 0, 0)) {
            --overflow_depth_;
            return;
        }
        if (sp_ > 0) --sp_;
    }

    void make_pass() noexcept {
        assert(sp_ + 1 < kMaxStackDepth);
        if (__builtin_expect(sp_ + 1 >= kMaxStackDepth, 0)) {
            ++overflow_depth_;
            return;
        }
        const EvalFrame& src = stack_[sp_];
        EvalFrame& dst = stack_[sp_ + 1];
#if defined(__ARM_NEON) || defined(__aarch64__)
        for (int k = 0; k < kNumNeonRegs; ++k) {
            vst1q_u16(dst.idx + k * 8, vld1q_u16(src.idx + k * 8));
        }
#else
        std::memcpy(dst.idx, src.idx, sizeof(src.idx));
#endif
        dst.stm = src.stm ^ 1u;
        if constexpr (kHasSurplus) {
            dst.p_cnt = src.o_cnt;
            dst.o_cnt = src.p_cnt;
        }
        if constexpr (kHasGlobalFeats) {
            dst.cur_P  = src.cur_O;
            dst.cur_O  = src.cur_P;
            dst.parity = src.parity;
        }
        ++sp_;
    }

    void unmake_pass() noexcept {
        if (__builtin_expect(overflow_depth_ > 0, 0)) {
            --overflow_depth_;
            return;
        }
        if (sp_ > 0) --sp_;
    }

    void prepare_d1_state(PreInvertedState& st) const noexcept {
        const EvalFrame& cur = stack_[sp_];
#if defined(__ARM_NEON) || defined(__aarch64__)
        if (cur.stm == 0u) {
            const uint16_t* mp = tables().max_idx_arr.data();
            for (int k = 0; k < kNumNeonRegs; ++k) {
                const int off = k * 8;
                vst1q_u16(st.base + off, vsubq_u16(vld1q_u16(mp + off), vld1q_u16(cur.idx + off)));
            }
        } else {
            for (int k = 0; k < kNumNeonRegs; ++k) {
                const int off = k * 8;
                vst1q_u16(st.base + off, vld1q_u16(cur.idx + off));
            }
        }
#else
        if (cur.stm == 0u) {
            const auto& mp = tables().max_idx_arr;
            for (int p = 0; p < kNumPatterns; ++p) {
                st.base[p] = static_cast<uint16_t>(mp[p] - cur.idx[p]);
            }
        } else {
            std::memcpy(st.base, cur.idx, sizeof(cur.idx));
        }
#endif
        if constexpr (kHasSurplus) {
            st.my_discs  = cur.p_cnt;
            st.opp_discs = cur.o_cnt;
        }
        if constexpr (kHasGlobalFeats) {
            st.P      = cur.cur_P;
            st.O      = cur.cur_O;
            st.parity = cur.parity;
        }
    }

    // Capture current side-to-move effective indices E2 for zero-make d=2 -> d=1 chaining.
    void prepare_d2_state(PreInvertedState& e2) const noexcept {
        const EvalFrame& cur = stack_[sp_];
        compute_current_eff(e2.base);
        if constexpr (kHasSurplus) {
            e2.my_discs  = cur.p_cnt;
            e2.opp_discs = cur.o_cnt;
        }
        if constexpr (kHasGlobalFeats) {
            e2.P      = cur.cur_P;
            e2.O      = cur.cur_O;
            e2.parity = cur.parity;
        }
    }

    // Compute d=1 pre-inverted state directly from d=2 state:
    //   d1_out.base = E2 - delta_pow3[sq] - sum_{f in flipped} delta_pow3_x2[f]
    // Bit-exact match with make_move(P, O, sq, flipped) + prepare_d1_state(d1_out).
    void compute_d2_to_d1_state(const PreInvertedState& e2, int sq, uint64_t flipped,
                                PreInvertedState& d1_out) const noexcept {
        uint8_t nf = 0u;
#if defined(__ARM_NEON) || defined(__aarch64__)
        uint16x8_t v[kNumNeonRegs];
        compute_d2_to_d1_regs(e2, sq, flipped, v, nf);
        for (int k = 0; k < kNumNeonRegs; ++k) {
            vst1q_u16(d1_out.base + k * 8, v[k]);
        }
#else
        const auto& tbl = active_tables();
        const uint16_t* dp_sq = tbl.delta_pow3[static_cast<size_t>(sq)].data();
        for (int p = 0; p < kNumPatterns; ++p) {
            d1_out.base[p] = static_cast<uint16_t>(e2.base[p] - dp_sq[p]);
        }
        uint64_t f = flipped;
        while (f) {
            const int fsq = __builtin_ctzll(f);
            f &= (f - 1ULL);
            ++nf;
            const uint16_t* dp2 = tbl.delta_pow3_x2[static_cast<size_t>(fsq)].data();
            for (int p = 0; p < kNumPatterns; ++p) {
                d1_out.base[p] = static_cast<uint16_t>(d1_out.base[p] - dp2[p]);
            }
        }
#endif
        if constexpr (kHasSurplus) {
            d1_out.my_discs  = static_cast<uint8_t>(e2.opp_discs - nf);
            d1_out.opp_discs = static_cast<uint8_t>(e2.my_discs + 1u + nf);
        }
        if constexpr (kHasGlobalFeats) {
            d1_out.P      = e2.O ^ flipped;
            d1_out.O      = e2.P | (1ULL << sq) | flipped;
            d1_out.parity = static_cast<uint8_t>(e2.parity ^ kEvalClockQuadBit[static_cast<size_t>(sq)]);
        }
    }

    bool has_v3_pure_ds32() const noexcept {
        if constexpr (PatternVer == 3 && !CanonD4) {
            return ds32_pure_ptr_ != nullptr || ds32_p10_ptr_ != nullptr;
        } else {
            return false;
        }
    }

    bool has_v3_pure_p10() const noexcept {
        if constexpr (PatternVer == 3 && !CanonD4) {
            return ds32_p10_ptr_ != nullptr;
        } else {
            return false;
        }
    }

    bool has_v3_pure_l2() const noexcept {
        if constexpr (PatternVer == 3 && !CanonD4) {
            return ds32_pure_ptr_ != nullptr && ds32_l2_ptr_ != nullptr;
        } else {
            return false;
        }
    }

    // Ultra-fast d=1 NWS leaf evaluator:
    //   - Zero make/unmake mutation
    //   - Touches ONLY hot w[] (724 KiB) + L1 NL head (180 B)
    //   - NEVER reads cold var[] (returns sigma = 0)
    //   - Bit-exact match with evaluate() score (PV/NWS 100% consistent)
#if defined(__ARM_NEON) || defined(__aarch64__)
    static constexpr uint64_t pack_d1_child_args(int sq, int child_ply,
                                                 int alpha, int beta,
                                                 int fg_margin) noexcept {
        const uint16_t ua = static_cast<uint16_t>(static_cast<int16_t>(std::clamp(alpha, -32000, 32000)));
        const uint16_t ub = static_cast<uint16_t>(static_cast<int16_t>(std::clamp(beta, -32000, 32000)));
        const uint16_t um = static_cast<uint16_t>(std::clamp(fg_margin, 0, 32767));
        return static_cast<uint64_t>(static_cast<uint8_t>(sq))
             | (static_cast<uint64_t>(static_cast<uint8_t>(child_ply)) << 8)
             | (static_cast<uint64_t>(ua) << 16)
             | (static_cast<uint64_t>(ub) << 32)
             | (static_cast<uint64_t>(um) << 48);
    }

    template <bool UseFg, bool UseL2 = false>
    __attribute__((noinline, aligned(64)))
    int16_t eval_d1_child_v3_pure(const PreInvertedState& st, uint64_t flipped,
                                  uint64_t cP, uint64_t cO,
                                  uint64_t packed_args,
                                  uint64_t pre_my_moves = ~0ULL) const noexcept {
        const int sq        = static_cast<int>(packed_args & 0xFFu);
        const int child_ply = static_cast<int>((packed_args >> 8) & 0xFFu);
        const int32_t alpha     = static_cast<int32_t>(static_cast<int16_t>(static_cast<uint16_t>((packed_args >> 16) & 0xFFFFu)));
        const int32_t beta      = static_cast<int32_t>(static_cast<int16_t>(static_cast<uint16_t>((packed_args >> 32) & 0xFFFFu)));
        const int32_t fg_margin = static_cast<int32_t>(static_cast<uint16_t>((packed_args >> 48) & 0xFFFFu));
        uint8_t nf = 0u;
        uint16x8_t v0, v1, v2, v3, v4, v5, v6, v7;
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
        v0 = vaddq_u16(vaddq_u16(vld1q_u16(st.base +  0), vld1q_u16(dp_sq +  0)), vaddq_u16(vld1q_u16(dp2_0 +  0), vld1q_u16(dp2_1 +  0)));
        v1 = vaddq_u16(vaddq_u16(vld1q_u16(st.base +  8), vld1q_u16(dp_sq +  8)), vaddq_u16(vld1q_u16(dp2_0 +  8), vld1q_u16(dp2_1 +  8)));
        v2 = vaddq_u16(vaddq_u16(vld1q_u16(st.base + 16), vld1q_u16(dp_sq + 16)), vaddq_u16(vld1q_u16(dp2_0 + 16), vld1q_u16(dp2_1 + 16)));
        v3 = vaddq_u16(vaddq_u16(vld1q_u16(st.base + 24), vld1q_u16(dp_sq + 24)), vaddq_u16(vld1q_u16(dp2_0 + 24), vld1q_u16(dp2_1 + 24)));
        v4 = vaddq_u16(vaddq_u16(vld1q_u16(st.base + 32), vld1q_u16(dp_sq + 32)), vaddq_u16(vld1q_u16(dp2_0 + 32), vld1q_u16(dp2_1 + 32)));
        v5 = vaddq_u16(vaddq_u16(vld1q_u16(st.base + 40), vld1q_u16(dp_sq + 40)), vaddq_u16(vld1q_u16(dp2_0 + 40), vld1q_u16(dp2_1 + 40)));
        v6 = vaddq_u16(vaddq_u16(vld1q_u16(st.base + 48), vld1q_u16(dp_sq + 48)), vaddq_u16(vld1q_u16(dp2_0 + 48), vld1q_u16(dp2_1 + 48)));
        v7 = vaddq_u16(vaddq_u16(vld1q_u16(st.base + 56), vld1q_u16(dp_sq + 56)), vaddq_u16(vld1q_u16(dp2_0 + 56), vld1q_u16(dp2_1 + 56)));
        nf = static_cast<uint8_t>((flipped != 0ULL) + (f1_mask != 0ULL));
        if (__builtin_expect(f2_mask != 0ULL, 0)) {
            nf = static_cast<uint8_t>(2 + __builtin_popcountll(f2_mask));
            do {
                const int fsq = __builtin_ctzll(f2_mask);
                f2_mask &= (f2_mask - 1ULL);
                const uint16_t* dp2 = reinterpret_cast<const uint16_t*>(tbl_x2_base + static_cast<uintptr_t>(fsq) * kRowBytes);
                v0 = vaddq_u16(v0, vld1q_u16(dp2 +  0));
                v1 = vaddq_u16(v1, vld1q_u16(dp2 +  8));
                v2 = vaddq_u16(v2, vld1q_u16(dp2 + 16));
                v3 = vaddq_u16(v3, vld1q_u16(dp2 + 24));
                v4 = vaddq_u16(v4, vld1q_u16(dp2 + 32));
                v5 = vaddq_u16(v5, vld1q_u16(dp2 + 40));
                v6 = vaddq_u16(v6, vld1q_u16(dp2 + 48));
                v7 = vaddq_u16(v7, vld1q_u16(dp2 + 56));
            } while (f2_mask);
        }
        const uint8_t child_disc_p = static_cast<uint8_t>(st.opp_discs - nf);
        const int st_id = stage_idx(child_ply);
        const auto& tab = active_stage(st_id);
        const StageMetaV3& meta = stage_meta_v3_[static_cast<size_t>(st_id)];
        int32_t total_q3 = v3_linear_q3_from_regs_8(tab, v0, v1, v2, v3, v4, v5, v6, v7, child_disc_p, &meta);
        if constexpr (UseFg) {
            const int32_t pat_sc = std::clamp<int32_t>(asr32<3>(total_q3 + 4), -SCORE_MAX, SCORE_MAX);
            const int32_t glob_pad = meta.glob_pad;
            const int32_t lo1 = alpha - fg_margin - glob_pad;
            const int32_t hi1 = beta  + fg_margin + glob_pad;
            if (__builtin_expect(pat_sc <= lo1 || pat_sc >= hi1, 1)) {
                return static_cast<int16_t>(pat_sc);
            }
            const uint8_t child_pmask = static_cast<uint8_t>(st.parity ^ kEvalClockQuadBit[static_cast<size_t>(sq)]);
            uint8_t pot_idx = 32u, stab_idx = 16u;
            compute_pot_and_estab_idx_neon(cP, cO, pot_idx, stab_idx);
            total_q3 += static_cast<int32_t>(meta.parity_lut[child_pmask])
                      + static_cast<int32_t>(meta.potmob_diff[pot_idx])
                      + static_cast<int32_t>(meta.edge_stab_diff[stab_idx]);
            const int32_t lin_sc = std::clamp<int32_t>(asr32<3>(total_q3 + 4), -SCORE_MAX, SCORE_MAX);
            const int32_t lo2 = alpha - fg_margin;
            const int32_t hi2 = beta  + fg_margin;
            if (lin_sc <= lo2 || lin_sc >= hi2) {
                return static_cast<int16_t>(lin_sc);
            }
            if (((ds32_stage_mask_ >> st_id) & 1ULL) != 0ULL) {
                if constexpr (UseL2) {
                    total_q3 += eval_ds32_l2_pure_q3_from_regs<true>(
                        *ds32_pure_ptr_, *ds32_l2_ptr_, st_id,
                        vreinterpretq_u64_u16(v0), vreinterpretq_u64_u16(v1),
                        vreinterpretq_u64_u16(v4), vreinterpretq_u64_u16(v5),
                        pack_ds_meta(child_disc_p, child_pmask, pot_idx, stab_idx, 0u, 0u, ds32_has_lin_mob_),
                        cP, cO, pre_my_moves);
                } else {
                    total_q3 += eval_ds32_pure_q3_from_regs<true>(
                        *ds32_pure_ptr_, st_id,
                        vreinterpretq_u64_u16(v0), vreinterpretq_u64_u16(v1),
                        vreinterpretq_u64_u16(v4), vreinterpretq_u64_u16(v5),
                        pack_ds_meta(child_disc_p, child_pmask, pot_idx, stab_idx, 0u, 0u, ds32_has_lin_mob_),
                        cP, cO, pre_my_moves);
                }
            }
            return static_cast<int16_t>(std::clamp<int32_t>(asr32<3>(total_q3 + 4), -SCORE_MAX, SCORE_MAX));
        } else {
            (void)alpha; (void)beta; (void)fg_margin;
            const uint8_t child_pmask = static_cast<uint8_t>(st.parity ^ kEvalClockQuadBit[static_cast<size_t>(sq)]);
            uint8_t pot_idx = 32u, stab_idx = 16u;
            compute_pot_and_estab_idx_neon(cP, cO, pot_idx, stab_idx);
            total_q3 += static_cast<int32_t>(meta.parity_lut[child_pmask])
                      + static_cast<int32_t>(meta.potmob_diff[pot_idx])
                      + static_cast<int32_t>(meta.edge_stab_diff[stab_idx]);
            if (((ds32_stage_mask_ >> st_id) & 1ULL) != 0ULL) {
                if constexpr (UseL2) {
                    total_q3 += eval_ds32_l2_pure_q3_from_regs<true>(
                        *ds32_pure_ptr_, *ds32_l2_ptr_, st_id,
                        vreinterpretq_u64_u16(v0), vreinterpretq_u64_u16(v1),
                        vreinterpretq_u64_u16(v4), vreinterpretq_u64_u16(v5),
                        pack_ds_meta(child_disc_p, child_pmask, pot_idx, stab_idx, 0u, 0u, ds32_has_lin_mob_),
                        cP, cO, pre_my_moves);
                } else {
                    total_q3 += eval_ds32_pure_q3_from_regs<true>(
                        *ds32_pure_ptr_, st_id,
                        vreinterpretq_u64_u16(v0), vreinterpretq_u64_u16(v1),
                        vreinterpretq_u64_u16(v4), vreinterpretq_u64_u16(v5),
                        pack_ds_meta(child_disc_p, child_pmask, pot_idx, stab_idx, 0u, 0u, ds32_has_lin_mob_),
                        cP, cO, pre_my_moves);
                }
            }
            return static_cast<int16_t>(std::clamp<int32_t>(asr32<3>(total_q3 + 4), -SCORE_MAX, SCORE_MAX));
        }
    }

    struct D1BatchOut {
        uint64_t* nodes;
        int*      best;
        uint8_t*  best_sq;
    };

    static constexpr uint64_t pack_d1_batch_args(int child_ply, int parent_alpha,
                                                 int fg_margin, int n_tiers) noexcept {
        const uint16_t ua = static_cast<uint16_t>(static_cast<int16_t>(std::clamp(parent_alpha, -32000, 32000)));
        const uint16_t um = static_cast<uint16_t>(std::clamp(fg_margin, 0, 32767));
        return static_cast<uint64_t>(static_cast<uint8_t>(child_ply))
             | (static_cast<uint64_t>(ua) << 8)
             | (static_cast<uint64_t>(um) << 24)
             | (static_cast<uint64_t>(static_cast<uint8_t>(n_tiers)) << 40);
    }

    // Fused parent-level d=1 NWS batch evaluator (isolated DS32[0] vs P10[1] vs DS32_L2[2]; 7 GPR args = 0 stack args).
    // Returns: 0 = fail-low, 1 = beta cutoff (update killer/countermove), 2 = wipeout cP==0 (no node inc, no killer update).
    template <bool UseFg, int DsMode = 0>
    __attribute__((noinline, aligned(64)))
    int eval_d1_nws_batch_v3_pure(uint64_t P, uint64_t O, const PreInvertedState& st,
                                  uint64_t packed_args, const uint64_t* tiers,
                                  D1BatchOut* out) const noexcept {
        if constexpr (PatternVer == 3 && !CanonD4) {
        const int child_ply       = static_cast<int>(packed_args & 0xFFu);
        const int32_t parent_alpha = static_cast<int32_t>(static_cast<int16_t>(static_cast<uint16_t>((packed_args >> 8) & 0xFFFFu)));
        const int32_t safe_margin  = static_cast<int32_t>(static_cast<uint16_t>((packed_args >> 24) & 0xFFFFu));
        const int n_tiers          = static_cast<int>((packed_args >> 40) & 0xFFu);
        uint64_t& nodes   = *out->nodes;
        int& best         = *out->best;
        uint8_t& best_sq  = *out->best_sq;
        const auto& tbl = active_tables();
        const uintptr_t tbl_base = reinterpret_cast<uintptr_t>(tbl.delta_pow3.data());
        const uintptr_t tbl_x2_base = reinterpret_cast<uintptr_t>(tbl.delta_pow3_x2.data());
        constexpr uintptr_t kRowBytes = sizeof(tbl.delta_pow3[0]);
        const int st_id = stage_idx(child_ply);
        const auto& tab = active_stage(st_id);
        const StageMetaV3& meta = stage_meta_v3_[static_cast<size_t>(st_id)];
        const bool ds_on = (((ds32_stage_mask_ >> st_id) & 1ULL) != 0ULL);
        const bool ds_lin_mob = ds32_has_lin_mob_;
        const uint8_t st_opp_discs = st.opp_discs;
        const uint8_t st_parity = st.parity;

        const int32_t child_alpha = -parent_alpha - 1;
        const int32_t child_beta  = -parent_alpha;
        const int32_t lo1 = child_alpha - safe_margin - meta.glob_pad;
        const int32_t hi1 = child_beta  + safe_margin + meta.glob_pad;
        const int32_t lo2 = child_alpha - safe_margin;
        const int32_t hi2 = child_beta  + safe_margin;

        const bb::FlipContextHybrid fctx(P, O);
        for (int ti = 0; ti < n_tiers; ++ti) {
            uint64_t cur_m = tiers[ti];
            while (cur_m != 0ULL) {
                const int sq = bb::ctz(cur_m);
                cur_m &= (cur_m - 1ULL);
                const uint64_t flipped = fctx.calc_flip_unchecked(sq);
                const uint64_t cP = O ^ flipped;
                if (__builtin_expect(cP == 0ULL, 0)) {
                    best = SCORE_MAX;
                    best_sq = static_cast<uint8_t>(sq);
                    return 2;
                }
                const uint64_t cO = P ^ flipped ^ (1ULL << sq);
                ++nodes;

                const uint16_t* dp_sq = reinterpret_cast<const uint16_t*>(tbl_base + static_cast<uintptr_t>(sq) * kRowBytes);
                const uint64_t f0 = ctz_or_64(flipped);
                const uint64_t f1_mask = flipped & (flipped - 1ULL);
                const uint64_t f1 = ctz_or_64(f1_mask);
                uint64_t f2_mask = f1_mask & (f1_mask - 1ULL);
                const uint16_t* dp2_0 = reinterpret_cast<const uint16_t*>(tbl_x2_base + static_cast<uintptr_t>(f0) * kRowBytes);
                const uint16_t* dp2_1 = reinterpret_cast<const uint16_t*>(tbl_x2_base + static_cast<uintptr_t>(f1) * kRowBytes);
                uint16x8_t v0 = vaddq_u16(vaddq_u16(vld1q_u16(st.base +  0), vld1q_u16(dp_sq +  0)), vaddq_u16(vld1q_u16(dp2_0 +  0), vld1q_u16(dp2_1 +  0)));
                uint16x8_t v1 = vaddq_u16(vaddq_u16(vld1q_u16(st.base +  8), vld1q_u16(dp_sq +  8)), vaddq_u16(vld1q_u16(dp2_0 +  8), vld1q_u16(dp2_1 +  8)));
                uint16x8_t v2 = vaddq_u16(vaddq_u16(vld1q_u16(st.base + 16), vld1q_u16(dp_sq + 16)), vaddq_u16(vld1q_u16(dp2_0 + 16), vld1q_u16(dp2_1 + 16)));
                uint16x8_t v3 = vaddq_u16(vaddq_u16(vld1q_u16(st.base + 24), vld1q_u16(dp_sq + 24)), vaddq_u16(vld1q_u16(dp2_0 + 24), vld1q_u16(dp2_1 + 24)));
                uint16x8_t v4 = vaddq_u16(vaddq_u16(vld1q_u16(st.base + 32), vld1q_u16(dp_sq + 32)), vaddq_u16(vld1q_u16(dp2_0 + 32), vld1q_u16(dp2_1 + 32)));
                uint16x8_t v5 = vaddq_u16(vaddq_u16(vld1q_u16(st.base + 40), vld1q_u16(dp_sq + 40)), vaddq_u16(vld1q_u16(dp2_0 + 40), vld1q_u16(dp2_1 + 40)));
                uint16x8_t v6 = vaddq_u16(vaddq_u16(vld1q_u16(st.base + 48), vld1q_u16(dp_sq + 48)), vaddq_u16(vld1q_u16(dp2_0 + 48), vld1q_u16(dp2_1 + 48)));
                uint16x8_t v7 = vaddq_u16(vaddq_u16(vld1q_u16(st.base + 56), vld1q_u16(dp_sq + 56)), vaddq_u16(vld1q_u16(dp2_0 + 56), vld1q_u16(dp2_1 + 56)));
                uint8_t nf = static_cast<uint8_t>((flipped != 0ULL) + (f1_mask != 0ULL));
                if (__builtin_expect(f2_mask != 0ULL, 0)) {
                    nf = static_cast<uint8_t>(2 + __builtin_popcountll(f2_mask));
                    do {
                        const int fsq = __builtin_ctzll(f2_mask);
                        f2_mask &= (f2_mask - 1ULL);
                        const uint16_t* dp2 = reinterpret_cast<const uint16_t*>(tbl_x2_base + static_cast<uintptr_t>(fsq) * kRowBytes);
                        v0 = vaddq_u16(v0, vld1q_u16(dp2 +  0));
                        v1 = vaddq_u16(v1, vld1q_u16(dp2 +  8));
                        v2 = vaddq_u16(v2, vld1q_u16(dp2 + 16));
                        v3 = vaddq_u16(v3, vld1q_u16(dp2 + 24));
                        v4 = vaddq_u16(v4, vld1q_u16(dp2 + 32));
                        v5 = vaddq_u16(v5, vld1q_u16(dp2 + 40));
                        v6 = vaddq_u16(v6, vld1q_u16(dp2 + 48));
                        v7 = vaddq_u16(v7, vld1q_u16(dp2 + 56));
                    } while (f2_mask);
                }
                const uint8_t child_disc_p = static_cast<uint8_t>(st_opp_discs - nf);
                int32_t total_q3 = v3_linear_q3_from_regs_8(tab, v0, v1, v2, v3, v4, v5, v6, v7, child_disc_p, &meta);
                int32_t child_sc;
                if constexpr (UseFg) {
                    const int32_t pat_sc = std::clamp<int32_t>(asr32<3>(total_q3 + 4), -SCORE_MAX, SCORE_MAX);
                    if (__builtin_expect(pat_sc <= lo1 || pat_sc >= hi1, 1)) {
                        child_sc = pat_sc;
                    } else {
                        const uint8_t child_pmask = static_cast<uint8_t>(st_parity ^ kEvalClockQuadBit[static_cast<size_t>(sq)]);
                        uint8_t pot_idx = 32u, stab_idx = 16u;
                        compute_pot_and_estab_idx_neon(cP, cO, pot_idx, stab_idx);
                        total_q3 += static_cast<int32_t>(meta.parity_lut[child_pmask])
                                  + static_cast<int32_t>(meta.potmob_diff[pot_idx])
                                  + static_cast<int32_t>(meta.edge_stab_diff[stab_idx]);
                        const int32_t lin_sc = std::clamp<int32_t>(asr32<3>(total_q3 + 4), -SCORE_MAX, SCORE_MAX);
                        if (lin_sc <= lo2 || lin_sc >= hi2) {
                            child_sc = lin_sc;
                        } else {
                            if (ds_on) {
                                if constexpr (DsMode == 1) {
                                    uint8_t my_mob = 0u, opp_mob = 0u;
                                    if (ds32_p10_ptr_->use_exact_mob != 0u) {
                                        my_mob  = mob_idx(bb::get_moves(cP, cO));
                                        opp_mob = mob_idx(bb::get_moves(cO, cP));
                                    }
                                    total_q3 += eval_ds32_p10_pure_q3_from_regs(
                                        *ds32_p10_ptr_, st_id, v0, v1, v4, v5, v6, *p10_luts_ptr_,
                                        pack_ds_meta(child_disc_p, child_pmask, pot_idx, stab_idx, my_mob, opp_mob, ds_lin_mob));
                                } else if constexpr (DsMode == 2) {
                                    total_q3 += eval_ds32_l2_pure_q3_from_regs<true>(
                                        *ds32_pure_ptr_, *ds32_l2_ptr_, st_id,
                                        vreinterpretq_u64_u16(v0), vreinterpretq_u64_u16(v1),
                                        vreinterpretq_u64_u16(v4), vreinterpretq_u64_u16(v5),
                                        pack_ds_meta(child_disc_p, child_pmask, pot_idx, stab_idx, 0u, 0u, ds_lin_mob),
                                        cP, cO);
                                } else {
                                    total_q3 += eval_ds32_pure_q3_from_regs<true>(
                                        *ds32_pure_ptr_, st_id,
                                        vreinterpretq_u64_u16(v0), vreinterpretq_u64_u16(v1),
                                        vreinterpretq_u64_u16(v4), vreinterpretq_u64_u16(v5),
                                        pack_ds_meta(child_disc_p, child_pmask, pot_idx, stab_idx, 0u, 0u, ds_lin_mob),
                                        cP, cO);
                                }
                            }
                            child_sc = std::clamp<int32_t>(asr32<3>(total_q3 + 4), -SCORE_MAX, SCORE_MAX);
                        }
                    }
                } else {
                    const uint8_t child_pmask = static_cast<uint8_t>(st_parity ^ kEvalClockQuadBit[static_cast<size_t>(sq)]);
                    uint8_t pot_idx = 32u, stab_idx = 16u;
                    compute_pot_and_estab_idx_neon(cP, cO, pot_idx, stab_idx);
                    total_q3 += static_cast<int32_t>(meta.parity_lut[child_pmask])
                              + static_cast<int32_t>(meta.potmob_diff[pot_idx])
                              + static_cast<int32_t>(meta.edge_stab_diff[stab_idx]);
                    if (ds_on) {
                        if constexpr (DsMode == 1) {
                            uint8_t my_mob = 0u, opp_mob = 0u;
                            if (ds32_p10_ptr_->use_exact_mob != 0u) {
                                my_mob  = mob_idx(bb::get_moves(cP, cO));
                                opp_mob = mob_idx(bb::get_moves(cO, cP));
                            }
                            total_q3 += eval_ds32_p10_pure_q3_from_regs(
                                *ds32_p10_ptr_, st_id, v0, v1, v4, v5, v6, *p10_luts_ptr_,
                                pack_ds_meta(child_disc_p, child_pmask, pot_idx, stab_idx, my_mob, opp_mob, ds_lin_mob));
                        } else if constexpr (DsMode == 2) {
                            total_q3 += eval_ds32_l2_pure_q3_from_regs<true>(
                                *ds32_pure_ptr_, *ds32_l2_ptr_, st_id,
                                vreinterpretq_u64_u16(v0), vreinterpretq_u64_u16(v1),
                                vreinterpretq_u64_u16(v4), vreinterpretq_u64_u16(v5),
                                pack_ds_meta(child_disc_p, child_pmask, pot_idx, stab_idx, 0u, 0u, ds_lin_mob),
                                cP, cO);
                        } else {
                            total_q3 += eval_ds32_pure_q3_from_regs<true>(
                                *ds32_pure_ptr_, st_id,
                                vreinterpretq_u64_u16(v0), vreinterpretq_u64_u16(v1),
                                vreinterpretq_u64_u16(v4), vreinterpretq_u64_u16(v5),
                                pack_ds_meta(child_disc_p, child_pmask, pot_idx, stab_idx, 0u, 0u, ds_lin_mob),
                                cP, cO);
                        }
                    }
                    child_sc = std::clamp<int32_t>(asr32<3>(total_q3 + 4), -SCORE_MAX, SCORE_MAX);
                }
                const int sc = -child_sc;
                if (sc > best) {
                    best = sc;
                    best_sq = static_cast<uint8_t>(sq);
                    if (best > parent_alpha) {
                        return 1;
                    }
                }
            }
        }
        return 0;
        } else {
            (void)P; (void)O; (void)st; (void)packed_args; (void)tiers; (void)out;
            return 0;
        }
    }
#endif

    EvalOutput evaluate_d1_child(const PreInvertedState& st, int sq, uint64_t flipped,
                                 uint64_t cP, uint64_t cO, int child_ply,
                                 int alpha, int beta, int fg_margin,
                                 bool use_fg, uint64_t c_moves = ~0ULL) const noexcept {
#if defined(__ARM_NEON) || defined(__aarch64__)
        if constexpr (PatternVer == 3 && !CanonD4) {
            if (ds32_pure_ptr_ != nullptr) {
                const uint64_t packed = pack_d1_child_args(sq, child_ply, alpha, beta, fg_margin);
                const int16_t sc = (ds32_l2_ptr_ != nullptr)
                    ? (use_fg
                        ? eval_d1_child_v3_pure<true, true>(st, flipped, cP, cO, packed, c_moves)
                        : eval_d1_child_v3_pure<false, true>(st, flipped, cP, cO, packed, c_moves))
                    : (use_fg
                        ? eval_d1_child_v3_pure<true, false>(st, flipped, cP, cO, packed, c_moves)
                        : eval_d1_child_v3_pure<false, false>(st, flipped, cP, cO, packed, c_moves));
                return EvalOutput{sc, 0u};
            }
        }
        uint8_t nf = 0u;
        uint16x8_t v[kNumNeonRegs];
        compute_d1_regs(st, sq, flipped, v, nf);
        const uint8_t child_disc_p = kHasSurplus
            ? static_cast<uint8_t>(st.opp_discs - nf)
            : 0u;
        const uint8_t child_disc_o = kHasGlobalFeats
            ? static_cast<uint8_t>(st.my_discs + 1u + nf)
            : 0u;
        const uint8_t child_pmask = kHasGlobalFeats
            ? static_cast<uint8_t>(st.parity ^ kEvalClockQuadBit[static_cast<size_t>(sq)])
            : 0u;
        int16_t sc;
        if constexpr (PatternVer >= 3) {
            if (use_fg) {
                bool lazy_hit = false;
                sc = eval_score_from_regs_lazy(child_ply, v, child_disc_p, child_disc_o, cP, cO, child_pmask,
                                               alpha, beta, fg_margin, lazy_hit, c_moves);
            } else {
                sc = eval_score_from_regs(child_ply, v, child_disc_p, child_disc_o, cP, cO, child_pmask, c_moves);
            }
        } else {
            (void)alpha; (void)beta; (void)fg_margin; (void)use_fg;
            sc = eval_score_from_regs(child_ply, v, child_disc_p, child_disc_o, cP, cO, child_pmask, c_moves);
        }
        return EvalOutput{sc, 0u};
#else
        uint8_t nf = 0u;
        alignas(16) uint16_t eff[kNumPatterns];
        compute_d1_eff(st, sq, flipped, eff, nf);
        const uint8_t child_disc_p = kHasSurplus
            ? static_cast<uint8_t>(st.opp_discs - nf)
            : 0u;
        const uint8_t child_disc_o = kHasGlobalFeats
            ? static_cast<uint8_t>(st.my_discs + 1u + nf)
            : 0u;
        const uint8_t child_pmask = kHasGlobalFeats
            ? static_cast<uint8_t>(st.parity ^ kEvalClockQuadBit[static_cast<size_t>(sq)])
            : 0u;
        int16_t sc;
        if constexpr (PatternVer >= 3) {
            if (use_fg) {
                bool lazy_hit = false;
                sc = eval_score_from_eff_lazy(child_ply, eff, child_disc_p, child_disc_o, cP, cO, child_pmask,
                                              alpha, beta, fg_margin, lazy_hit, c_moves);
            } else {
                sc = eval_score_from_eff(child_ply, eff, child_disc_p, child_disc_o, cP, cO, child_pmask, c_moves);
            }
        } else {
            (void)alpha; (void)beta; (void)fg_margin; (void)use_fg;
            sc = eval_score_from_eff(child_ply, eff, child_disc_p, child_disc_o, cP, cO, child_pmask, c_moves);
        }
        return EvalOutput{sc, 0u};
#endif
    }

    // Fast 1-ply move ordering delta score (linear 64-pattern + surplus sum only, zero NL/QB, zero var)
    int16_t eval_mo_delta_neon(const PreInvertedState& st, int sq, uint64_t flipped,
                               int child_ply) const noexcept {
        uint8_t nf = 0u;
#if defined(__ARM_NEON) || defined(__aarch64__)
        uint16x8_t v[kNumNeonRegs];
        compute_d1_regs(st, sq, flipped, v, nf);
        const uint8_t child_disc_p = kHasSurplus
            ? static_cast<uint8_t>(st.opp_discs - nf)
            : 0u;
        return eval_linear_from_regs(child_ply, v, child_disc_p);
#else
        alignas(16) uint16_t eff[kNumPatterns];
        compute_d1_eff(st, sq, flipped, eff, nf);
        const uint8_t child_disc_p = kHasSurplus
            ? static_cast<uint8_t>(st.opp_discs - nf)
            : 0u;
        return eval_linear_from_eff(child_ply, eff, child_disc_p);
#endif
    }

