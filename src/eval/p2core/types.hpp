// Responsibility: P2CoreV3 constants, StageTableV3, VarStageTable, FM16/DS16/DS32 types, PreInvertedState, PatternTables.
// Included inside class P2CoreEvalBase; complete types and constexpr helpers only.

public:
    static_assert(PatternVer >= 1 && PatternVer <= 4,
                  "P2CoreEvalBase supports PatternVer 1, 2, 3, or 4");
    static_assert(!CanonD4 || PatternVer == 3,
                  "CanonD4 is supported only for PatternVer == 3");
    static constexpr int  kPatternVer         = PatternVer;
    static constexpr bool kCanonD4            = CanonD4;
    static constexpr bool kHasSurplus         = (PatternVer >= 2);
    static constexpr bool kHasGlobalFeats     = (PatternVer >= 3);
    static constexpr bool kHasQuadBilinear    = (PatternVer == 3 && !CanonD4);
    static constexpr int  kSurplusStates      = 65;
    static constexpr int  kParityStates       = 16;
    static constexpr int  kPotMobStates       = 65;
    static constexpr int  kEdgeStabStates     = 33;
    static constexpr int  kQuadBilinearDim    = 8;

    static constexpr bool kIncremental        = true;
    static constexpr bool kHasSigma           = true;
    static constexpr bool kHasFastGate        = (PatternVer >= 3);
    static constexpr bool kHasRegDiff         = true;
    static constexpr bool kHasCascadeFastGate = false;
    static constexpr bool kHasMoDelta         = true;
    static constexpr bool kNeedsLeafMoves     = false;
    static constexpr bool kHasD2ToD1          = true;

    static constexpr int kPrefetchDist        = 0;
    static constexpr int kPrefetchLoc         = 3;

    static constexpr int kNumPlies       = 60;
    static constexpr int kDefaultStages  = 22;
    static constexpr int kMaxStages      = 60;
    static constexpr int kNumStages      = kDefaultStages;
    static constexpr int kNumTypes       = (PatternVer == 4) ? 10 : 16;
    static constexpr int kNumGroups      = (PatternVer == 4) ? 5 : 8;
    static constexpr int kGroupSize      = 8;
    static constexpr int kNumPatterns    = kNumGroups * kGroupSize; // v1..v3: 64, v4: 40
    static constexpr int kNumNeonRegs    = (PatternVer == 4) ? 5 : 8; // 40/8=5 or 64/8=8 Q-regs
    static constexpr int kMaxSqPats      = (PatternVer == 4) ? 16 : ((PatternVer == 1) ? 24 : 32);

    // Total state counts:
    //   v1: 370,656 | v2: 468,990 | v3: 800,442 | v4: 341,172 (5x59049 + 4x6561 + 19683)
    static constexpr int kTotalStates    = (PatternVer == 1) ? 370656
                                         : ((PatternVer == 2) ? 468990
                                         : ((PatternVer == 3) ? 800442 : 341172));
    static constexpr auto make_type_off() noexcept {
        if constexpr (PatternVer == 1) {
            return std::array<uint32_t, kNumTypes>{
                0u, 59049u, 118098u, 137781u, 196830u, 255879u, 314928u, 334611u,
                341172u, 347733u, 354294u, 360855u, 367416u, 369603u, 370332u, 370575u};
        } else if constexpr (PatternVer == 2) {
            return std::array<uint32_t, kNumTypes>{
                0u, 59049u, 118098u, 177147u, 236196u, 295245u, 354294u, 373977u,
                380538u, 387099u, 393660u, 400221u, 406782u, 408969u, 409698u, 409941u};
        } else if constexpr (PatternVer == 3) {
            return std::array<uint32_t, kNumTypes>{
                0u, 59049u, 118098u, 177147u, 236196u, 295245u, 354294u, 413343u,
                472392u, 531441u, 590490u, 649539u, 656100u, 675783u, 682344u, 741393u};
        } else {
            return std::array<uint32_t, kNumTypes>{
                0u, 59049u, 118098u, 177147u, 236196u, 295245u, 301806u, 308367u, 314928u, 321489u};
        }
    }
    static constexpr std::array<uint32_t, kNumTypes> kTypeOff = make_type_off();

    // v3/v4 mixed int8 / int16 table layout:
    //   v3: 13 x 10-cell int8 = 767,637 B; 3 x int16 = 32,805 entries
    //   v4:  5 x 10-cell int8 = 295,245 B; 5 x int16 = 45,927 entries
    static constexpr int kV3NumI8States  = (PatternVer == 4) ? (5 * 59049) : (13 * 59049);
    static constexpr int kV3NumI16States = (PatternVer == 4) ? (4 * 6561 + 19683) : (6561 + 19683 + 6561);
    static constexpr auto make_v3_i8_off() noexcept {
        if constexpr (PatternVer == 4) {
            return std::array<uint32_t, kNumTypes>{
                0u, 59049u, 118098u, 177147u, 236196u, 0u, 0u, 0u, 0u, 0u};
        } else {
            return std::array<uint32_t, kNumTypes>{
                0u, 59049u, 118098u, 177147u, 236196u, 295245u, 354294u, 413343u,
                472392u, 531441u, 590490u, 0u, 0u, 0u, 649539u, 708588u};
        }
    }
    static constexpr auto make_v3_i16_off() noexcept {
        if constexpr (PatternVer == 4) {
            return std::array<uint32_t, kNumTypes>{
                0u, 0u, 0u, 0u, 0u, 0u, 6561u, 13122u, 19683u, 26244u};
        } else {
            return std::array<uint32_t, kNumTypes>{
                0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u,
                0u, 0u, 0u, 0u, 6561u, 26244u, 0u, 0u};
        }
    }
    static constexpr std::array<uint32_t, kNumTypes> kV3I8Off  = make_v3_i8_off();
    static constexpr std::array<uint32_t, kNumTypes> kV3I16Off = make_v3_i16_off();
    static constexpr uint8_t kV3FlagStageShifts = 1u; // P2CoreHeader::reserved[0] bit 0
    static constexpr uint8_t kV3FlagFoldedFm    = 2u; // P2CoreHeader::reserved[0] bit 1 (k=16)
    static constexpr uint8_t kV3FlagFoldedFm8   = 4u; // P2CoreHeader::reserved[0] bit 2 (k=8)
    static constexpr uint8_t kV3FlagFoldedFmV2  = 8u; // P2CoreHeader::reserved[0] bit 3 (Stage-modulated Pairwise+Linear head)
    static constexpr uint8_t kV3FlagDualScrelu   = 16u;     // P2CoreHeader::reserved[0] bit 4 (H=16 Dual-SCReLU + optional Exact Mobility)
    static constexpr uint8_t kV3FlagDualScrelu32 = 32u;     // P2CoreHeader::reserved[0] bit 5 (H=32 Dual-SCReLU)
    static constexpr uint8_t kV3FlagDualScreluL2   = 64u;   // P2CoreHeader::reserved[0] bit 6 (requires DS32: L1(64)->L2(16)->1 + Skip)
    static constexpr uint8_t kV3FlagDualScreluPat8 = 128u;  // P2CoreHeader::reserved[0] bit 7 (requires DS32 & V3: +T8,T9,T13)
    static constexpr uint8_t kV3Flag1DualScreluP10 = 1u;    // P2CoreHeader::reserved[1] bit 0 (H=32 10-type D4-canon Dual-SCReLU)
    static constexpr int     kP10NumTypes          = 10;    // V3: T0,T2,T3,T7,T8,T9,T10,T11,T12,T13
    static constexpr int     kP10NumInsts          = 36;    // 4+4+4+4+4+4+2+2+4+4
    static constexpr int     kP10TotalPatStates    = 29808; // D4 canonical states across 10 types
    static constexpr std::array<int, kP10NumTypes>      kP10SrcType    = {0, 2, 3, 7, 8, 9, 10, 11, 12, 13};
    static constexpr std::array<int, kP10NumTypes>      kP10NumCells   = {8, 8, 8, 8, 8, 8,  8,  8,  7,  8};
    static constexpr std::array<uint16_t, kP10NumTypes> kP10TypeOff    = {0, 3321, 6966, 10368, 13689, 17010, 20331, 23652, 25353, 26487};
    static constexpr std::array<uint16_t, kP10NumTypes> kP10TypeStates = {3321, 3645, 3402, 3321, 3321, 3321, 3321, 1701, 1134, 3321};
    static constexpr std::array<int, 16>                kP10OwnFrowIdx = {0, 1, 2, 3, 8, 9, 10, 11, 12, 13, 14, 15, 24, 25, 26, 27};
    static constexpr int     kMobStates         = 32;      // Exact legal move count clamped to [0..31]
    static constexpr int     kMobDiffStates     = 65;      // 32 + my_mob - opp_mob in [1..63] subset of [0..64]
    static constexpr int     kFmRank            = 16; // k = 16 (2 NEON int16x8_t regs)
    static constexpr int     kFmNumTypes        = 5;  // v3: T0,T3,T7,T10,T11 | v4: T0,T1,T4,T7,T8
    static constexpr int     kFmStatesPerType   = 6561; // 3^8
    static constexpr int     kFmTotalPatStates  = kFmNumTypes * kFmStatesPerType; // 32,805
    static constexpr int     kFmNumPatInsts     = 16;   // 4 + 4 + 4 + 2 + 2
    static constexpr float   kFmScaleV          = 64.0f;   // int8_t [-127, 127] -> [-1.984, +1.984]
    static constexpr float   kFmScaleAlpha      = 1024.0f; // int16_t [-4096, 4096] -> [-4.0, +4.0]
    static constexpr float   kFmScaleGamma      = 2048.0f; // int16_t [-4096, 4096] -> [-2.0, +2.0] (no 0.5 factor)
    static constexpr float   kFmScaleBeta       = 1024.0f; // int16_t [-4096, 4096] -> [-4.0, +4.0]
    static constexpr std::array<int, kFmNumTypes> kFmSrcType = (PatternVer == 4)
        ? std::array<int, kFmNumTypes>{0, 1, 4, 7, 8}
        : std::array<int, kFmNumTypes>{0, 3, 7, 10, 11};
    static constexpr std::array<int, kFmNumPatInsts> kFmPatIdx = (PatternVer == 4)
        ? std::array<int, kFmNumPatInsts>{0, 1, 2, 3, 4, 5, 6, 7, 20, 21, 22, 23, 32, 33, 34, 35}
        : std::array<int, kFmNumPatInsts>{0, 1, 2, 3, 12, 13, 14, 15, 32, 33, 34, 35, 44, 45, 46, 47};

    __attribute__((always_inline)) static inline uint32_t fast_mod_6561(uint16_t x) noexcept {
        // Exact for all x in [0, 59048]: floor(x / 6561) == (x * 20457) >> 27
        const uint32_t ux = static_cast<uint32_t>(x);
        const uint32_t q  = (ux * 20457u) >> 27;
        return ux - q * 6561u;
    }

    // Phase E37-B: Zero-LUT D4 triangular canonical compression constants & arithmetic indexers (V3)
    static constexpr int kV3CanonI8States  = 417960;
    static constexpr int kV3CanonI16States = 6561 + 19683 + 6561; // 32,805
    static constexpr std::array<uint32_t, 16> kV3CanonI8Off = {
        0u, 29646u, 59292u, 89910u, 120528u, 179577u, 209466u, 240084u,
        269730u, 299376u, 329022u, 0u, 0u, 0u, 358668u, 388314u
    };

    __attribute__((always_inline)) static inline uint32_t canon_lr5(uint16_t x) noexcept {
        const uint32_t L = x & 0xFFu;
        const uint32_t R = x >> 8;
        const uint32_t a = (L < R) ? L : R;
        const uint32_t b = (L < R) ? R : L;
        return ((b * (b + 1u)) >> 1) + a; // [0, 29645]
    }
    __attribute__((always_inline)) static inline uint32_t canon_f4lr3(uint16_t x) noexcept {
        const uint32_t ux  = static_cast<uint32_t>(x);
        const uint32_t R   = (ux * 61371u) >> 27;   // exact ux / 2187
        const uint32_t rem = ux - R * 2187u;        // [0, 2186]
        const uint32_t L   = (rem * 3237u) >> 18;   // exact rem / 81
        const uint32_t F   = rem - L * 81u;         // [0, 80]
        const uint32_t a   = (L < R) ? L : R;
        const uint32_t b   = (L < R) ? R : L;
        return ((((b * (b + 1u)) >> 1) + a) * 81u) + F; // [0, 30617]
    }
    __attribute__((always_inline)) static inline uint32_t canon_f2lr4(uint16_t x) noexcept {
        const uint32_t ux  = static_cast<uint32_t>(x);
        const uint32_t R   = static_cast<uint32_t>((static_cast<uint64_t>(ux) * 92057ULL) >> 26); // exact ux / 729
        const uint32_t rem = ux - R * 729u;         // [0, 728]
        const uint32_t L   = (rem * 7282u) >> 16;   // exact rem / 9
        const uint32_t F   = rem - L * 9u;          // [0, 8]
        const uint32_t a   = (L < R) ? L : R;
        const uint32_t b   = (L < R) ? R : L;
        return ((((b * (b + 1u)) >> 1) + a) * 9u) + F; // [0, 29888]
    }

    static constexpr std::array<uint8_t, 243> make_canon_mod81() noexcept {
        std::array<uint8_t, 243> a{};
        for (int i = 0; i < 243; ++i) a[static_cast<size_t>(i)] = static_cast<uint8_t>(i % 81);
        return a;
    }
    static constexpr std::array<uint16_t, 243> make_canon_rev_mod81() noexcept {
        std::array<uint16_t, 243> a{};
        for (int r = 0; r < 243; ++r) {
            const int d7 = r % 3;
            const int d6 = (r / 3) % 3;
            const int d5 = (r / 9) % 3;
            const int d4 = (r / 27) % 3;
            a[static_cast<size_t>(r)] = static_cast<uint16_t>(d4 * 81 + d5 * 243 + d6 * 729 + d7 * 2187);
        }
        return a;
    }
    static constexpr std::array<uint16_t, 81> make_canon_t3_f8() noexcept {
        std::array<uint16_t, 81> a{};
        for (int f = 0; f < 81; ++f) {
            a[static_cast<size_t>(f)] = static_cast<uint16_t>((f % 3) * 1 + ((f / 3) % 3) * 81);
        }
        return a;
    }
    static constexpr std::array<uint16_t, 27> make_canon_t3_l8() noexcept {
        std::array<uint16_t, 27> a{};
        for (int l = 0; l < 27; ++l) {
            a[static_cast<size_t>(l)] = static_cast<uint16_t>((l % 3) * 3 + ((l / 3) % 3) * 9 + ((l / 9) % 3) * 243);
        }
        return a;
    }
    static constexpr std::array<uint16_t, 27> make_canon_t3_r8() noexcept {
        std::array<uint16_t, 27> a{};
        for (int r = 0; r < 27; ++r) {
            a[static_cast<size_t>(r)] = static_cast<uint16_t>((r % 3) * 27 + ((r / 3) % 3) * 729 + ((r / 9) % 3) * 2187);
        }
        return a;
    }
    static inline constexpr std::array<uint8_t,  243> kCanonMod81    = make_canon_mod81();
    static inline constexpr std::array<uint16_t, 243> kCanonRevMod81 = make_canon_rev_mod81();
    static inline constexpr std::array<uint16_t,  81> kCanonT3F8     = make_canon_t3_f8();
    static inline constexpr std::array<uint16_t,  27> kCanonT3L8     = make_canon_t3_l8();
    static inline constexpr std::array<uint16_t,  27> kCanonT3R8     = make_canon_t3_r8();

    __attribute__((always_inline)) static inline uint32_t fm_idx_lr5(uint16_t x) noexcept {
        if constexpr (CanonD4) {
            return static_cast<uint32_t>(kCanonMod81[x & 0xFFu]) + static_cast<uint32_t>(kCanonRevMod81[x >> 8]);
        } else {
            return fast_mod_6561(x);
        }
    }
    __attribute__((always_inline)) static inline uint32_t fm_idx_t3(uint16_t x) noexcept {
        if constexpr (CanonD4) {
            const uint32_t ux  = static_cast<uint32_t>(x);
            const uint32_t R   = (ux * 61371u) >> 27;
            const uint32_t rem = ux - R * 2187u;
            const uint32_t L   = (rem * 3237u) >> 18;
            const uint32_t F   = rem - L * 81u;
            return static_cast<uint32_t>(kCanonT3F8[F])
                 + static_cast<uint32_t>(kCanonT3L8[L])
                 + static_cast<uint32_t>(kCanonT3R8[R]);
        } else {
            return fast_mod_6561(x);
        }
    }
    static inline uint8_t mob_idx(uint64_t moves) noexcept {
        const int c = bb::popcount(moves);
        return static_cast<uint8_t>(c < kMobStates ? c : (kMobStates - 1));
    }
    static constexpr bool v3_is_i16_type(int tid) noexcept {
        if constexpr (PatternVer == 4) {
            return tid >= 5;
        } else {
            return tid == 11 || tid == 12 || tid == 13;
        }
    }
    static constexpr int v3_group_of_type(int tid) noexcept {
        if constexpr (PatternVer == 4) {
            if (tid == 0 || tid == 1 || tid == 2) return 0; // Group A: Edge+2X, Corner3x3+Diag, Corner2x5
            if (tid == 3) return 1;                         // Group B: Corner10_tri
            if (tid == 4) return 2;                         // Group C: Line2+2C
            return -1;                                      // int16: types 5..9
        } else {
            if (tid == 0 || tid == 1 || tid == 3 || tid == 4 || tid == 14) return 0; // Group A: 5 types, 24 inst
            if (tid == 2 || tid == 5) return 1;                                      // Group B: 2 types, 8 inst
            if (tid == 6 || tid == 7 || tid == 8 || tid == 9 || tid == 10 || tid == 15) return 2; // Group C: 6 types, 22 inst
            return -1; // int16: types 11, 12, 13 (3 types, 10 inst)
        }
    }
    static constexpr int v3_scale_from_shift(uint8_t shift) noexcept {
        return 1024 >> shift; // shift in {4,5,6,7} -> {64,32,16,8}/disc
    }
    static constexpr int v3_scale_per_disc(int tid) noexcept {
        if constexpr (PatternVer == 4) {
            if (tid >= 5) return 1024;
            if (tid <= 2) return 8;
            return 16;
        } else {
            if (tid == 11 || tid == 12 || tid == 13) return 1024;
            if (tid == 0 || tid == 1 || tid == 3 || tid == 4 || tid == 14) return 8;
            return 16;
        }
    }

    // Split uint8_t var states:
    //   v1: 8 S1 types, 30 instances = 183,708
    //   v2: 7 S1 types, 26 instances = 164,025 (CornerCross10 has_var=0)
    //   v3: 5 S1 types, 18 instances = 150,903 (Edge+2X/2C, Center2x4, Diag7+2Corner, Diag6+2C)
    //   v4: 5 S1 types, 18 instances =  98,415 (Edge+2X, Line3, Line4, Center2x4, Diag7+2Cnr)
    static constexpr int kVarTypes       = (PatternVer == 1) ? 8 : ((PatternVer == 2) ? 7 : 5);
    static constexpr int kVarInsts       = (PatternVer == 1) ? 30 : ((PatternVer == 2) ? 26 : 18);
    static constexpr int kVarStates      = (PatternVer == 1) ? 183708
                                         : ((PatternVer == 2) ? 164025
                                         : ((PatternVer == 3) ? 150903 : 98415));

    static constexpr int kNlHidden       = 4;
    static constexpr int kWeightScaleQ3  = 1024; // 1 disc = 1024 (8 * SCORE_UNIT)
    static constexpr int kVarScaleQ6     = 64;   // 1 disc^2 = 64 units in uint8_t var

    static constexpr std::array<uint8_t, 60> kPlyToStage22 = {
        0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1,
        2, 3, 2, 3, 2, 3, 2, 3,
        4, 5, 4, 5, 4, 5,
        6, 7, 6, 7,
        8, 9, 8, 9,
        10, 11,
        12, 13,
        14, 15,
        16, 17, 16, 17,
        18, 19, 18, 19,
        20, 21, 20, 21, 20, 21, 20, 21, 20, 21, 20, 21
    };

    static constexpr int stage_for_ply(int ply) noexcept {
        const int p = (ply < 0) ? 0 : ((ply >= kNumPlies) ? (kNumPlies - 1) : ply);
        return static_cast<int>(kPlyToStage22[static_cast<size_t>(p)]);
    }

    inline int stage_idx(int ply) const noexcept {
        if (__builtin_expect(num_stages_ == kMaxStages, 1)) {
            return (static_cast<unsigned>(ply) < static_cast<unsigned>(kMaxStages))
                ? ply : ((ply < 0) ? 0 : (kMaxStages - 1));
        }
        return stage_for_ply(ply);
    }

    struct alignas(64) PreInvertedState {
        alignas(64) uint16_t base[kNumPatterns]{};
        uint8_t  my_discs  = 0u;
        uint8_t  opp_discs = 0u;
        uint8_t  parity    = 0u;
        uint64_t P         = 0ULL;
        uint64_t O         = 0ULL;
    };

    // v3: Mixed int8 (13 x 10-cell = 767,637 B) + int16 (3 x 8-9-cell = 65,610 B)
    //     + surplus[65] + 3 global LUTs + 8-param D4-equivariant 4-quadrant bilinear head
    //     Total: exact 833,664 B (814.125 KiB < 1 MiB L2).
    struct alignas(64) StageTableV3 {
        int8_t   w_i8[13 * 59049]{};                   // 767,637 B
        uint8_t  pad_i8[3]{};                          //       3 B -> 767,640
        int16_t  w_i16[6561 + 19683 + 6561]{};         //  65,610 B -> 833,250
        int16_t  surplus[kSurplusStates]{};            //     130 B -> 833,380
        int16_t  parity_lut[kParityStates]{};          //      32 B -> 833,412
        int16_t  potmob_diff[kPotMobStates]{};         //     130 B -> 833,542
        int16_t  edge_stab_diff[kEdgeStabStates]{};    //      66 B -> 833,608
        int32_t  linear_bias = 0;                      //       4 B -> 833,612
        float    qb_w[kQuadBilinearDim]{};             //      32 B -> 833,644
        uint8_t  qb_enabled = 0;                       //       1 B -> 833,645
        uint8_t  stage_shift_a = 7u;                   //       1 B -> 833,646 (Group A: types 0,1,3,4,14)
        uint8_t  stage_shift_b = 6u;                   //       1 B -> 833,647 (Group B: types 2,5)
        uint8_t  stage_shift_c = 6u;                   //       1 B -> 833,648 (Group C: types 6,7,8,9,10,15)
        uint8_t  tail_pad[16]{};                       //      16 B -> 833,664 (814.125 KiB)
    };
    static_assert(sizeof(StageTableV3) == 833664, "StageTableV3 must be exactly 833,664 bytes (814.125 KiB)");
    template <typename TabT>
    static constexpr uint8_t v3_stage_shift_for_type(const TabT& tab, int tid) noexcept {
        const int g = v3_group_of_type(tid);
        if (g == 0) return tab.stage_shift_a;
        if (g == 1) return tab.stage_shift_b;
        if (g == 2) return tab.stage_shift_c;
        return 0u;
    }
    using StageTable = StageTableV3;
    static_assert(sizeof(StageTable) % 64 == 0, "P2CoreEvalBase::StageTable must be 64-byte aligned");
    static_assert(sizeof(StageTable) < 960 * 1024, "P2CoreEvalBase::StageTable must fit in 960 KiB (< 1 MiB L2)");

    struct alignas(64) VarStageTable {
        uint8_t  var[kVarStates]{};
        uint8_t  pad[(64u - (static_cast<size_t>(kVarStates) % 64u)) % 64u]{};
    };
    static_assert(sizeof(VarStageTable) % 64 == 0, "P2CoreEvalBase::VarStageTable must be 64-byte aligned");

    template <int Rank>
    struct alignas(64) FoldedFmTableT {
        static constexpr int kRank = Rank;
        int8_t   v_pat[kFmNumTypes][kFmStatesPerType][Rank]{};
        int8_t   v_surplus[kSurplusStates][Rank]{};
        int8_t   v_parity[kParityStates][Rank]{};
        int8_t   v_potmob[kPotMobStates][Rank]{};
        int8_t   v_estab[kEdgeStabStates][Rank]{};
        int16_t  alpha[kMaxStages][Rank]{};
        int16_t  fm_bias[kMaxStages][Rank]{};
        uint8_t  stage_enabled[kMaxStages]{};
        uint8_t  enabled = 0u;
        uint8_t  pad[3]{};
    };
    using FoldedFmTable  = FoldedFmTableT<16>;
    using FoldedFmTable8 = FoldedFmTableT<8>;
    static_assert(sizeof(FoldedFmTable) == 531648 && sizeof(FoldedFmTable) % 64 == 0,
                  "FoldedFmTable(k=16) must be 531,648 bytes (64-byte aligned)");
    static_assert(sizeof(FoldedFmTable8) == 265856 && sizeof(FoldedFmTable8) % 64 == 0,
                  "FoldedFmTable8(k=8) must be 265,856 bytes (64-byte aligned)");

    template <int Rank>
    struct alignas(64) DualScreluTableT {
        static constexpr int kRank = Rank;
        struct alignas(64) StageDs {
            int16_t bias[kRank]{};                 // Q6 scale kFmScaleV=64, [-1024, 1024]
            int16_t w_pos[kRank]{};                // scale kFmScaleAlpha=1024, [-4096, 4096]
            int16_t w_neg[kRank]{};                // scale kFmScaleAlpha=1024, [-4096, 4096]
            int16_t lin_mymob[kMobStates]{};       //  64 B (Q3 scale 1024, [-32767, 32767])
            int16_t lin_oppmob[kMobStates]{};      //  64 B (Q3 scale 1024, [-32767, 32767])
            int16_t lin_mob_diff[kMobDiffStates]{};// 130 B (Q3 scale 1024, [-32767, 32767])
            uint8_t pair_align_pad[14]{};          // 14 B -> 16B-aligned offset (368 for H=16, 464 for H=32)
            int16_t w_pair[kRank / 2]{};           // scale kFmScaleAlpha=1024, [-4096, 4096] (16 B / 32 B)
            // H=16: 384 B exact (0 B tail); H=32: 496 B -> alignas(64) pads 16 B to 512 B
        };

        int8_t  v_pat[kFmNumTypes][kFmStatesPerType][kRank]{};
        int8_t  v_surplus[kSurplusStates][kRank]{};
        int8_t  v_parity[kParityStates][kRank]{};
        int8_t  v_potmob[kPotMobStates][kRank]{};
        int8_t  v_estab[kEdgeStabStates][kRank]{};
        int8_t  v_mymob[kMobStates][kRank]{};
        int8_t  v_oppmob[kMobStates][kRank]{};
        StageDs stages[kMaxStages]{};
        uint8_t stage_enabled[kMaxStages]{};
        uint8_t enabled       = 0u;
        uint8_t use_exact_mob = 1u;                            // 0 = Dual-SCReLU only, skip bb::get_moves!
        uint8_t use_pairwise  = 0u;                            // E53-C: 1 = Signed Pairwise[kRank/2] enabled (0 = legacy compat)
        uint8_t pad[1]{};
    };
    using DualScreluTable   = DualScreluTableT<16>;
    using DualScreluTable32 = DualScreluTableT<32>;
    static_assert(sizeof(typename DualScreluTable::StageDs) == 384, "StageDs(H=16) must be 384 bytes");
    static_assert(sizeof(typename DualScreluTable32::StageDs) == 512, "StageDs(H=32) must be 512 bytes");
    static_assert(offsetof(typename DualScreluTable::StageDs, w_pair) == 368, "StageDs(H=16)::w_pair must be 16B-aligned at 368");
    static_assert(offsetof(typename DualScreluTable32::StageDs, w_pair) == 464, "StageDs(H=32)::w_pair must be 16B-aligned at 464");
    static_assert(sizeof(DualScreluTable) == 551872 && sizeof(DualScreluTable) % 64 == 0,
                  "DualScreluTable(H=16) must be 551,872 bytes");
    static_assert(sizeof(DualScreluTable32) == 1088320 && sizeof(DualScreluTable32) % 64 == 0,
                  "DualScreluTable32(H=32) must be 1,088,320 bytes");

    struct alignas(64) DualScreluP10Table {
        static constexpr int kRank = 32;
        using StageDs = typename DualScreluTable32::StageDs;

        int8_t  v_pat[kP10TotalPatStates][32]{};     // 953,856 B
        int8_t  v_surplus[kSurplusStates][32]{};     //   2,080 B
        int8_t  v_parity[kParityStates][32]{};       //     512 B
        int8_t  v_potmob[kPotMobStates][32]{};       //   2,080 B
        int8_t  v_estab[kEdgeStabStates][32]{};      //   1,056 B
        int8_t  v_mymob[kMobStates][32]{};           //   1,024 B
        int8_t  v_oppmob[kMobStates][32]{};          //   1,024 B -> 961,632 B
        uint8_t emb_align_pad[32]{};                 //      32 B -> 961,664 B (64B aligned)
        StageDs stages[kMaxStages]{};                //  30,720 B -> 992,384 B
        uint8_t stage_enabled[kMaxStages]{};         //      60 B
        uint8_t enabled       = 0u;                  //       1 B
        uint8_t use_exact_mob = 1u;                  //       1 B
        uint8_t use_pairwise  = 0u;                  //       1 B
        uint8_t pad[1]{};                            //       1 B -> 992,448 B (969.2 KiB)
    };
    static_assert(sizeof(DualScreluP10Table) == 992448 && sizeof(DualScreluP10Table) % 64 == 0,
                  "DualScreluP10Table must be 992,448 bytes (64-byte aligned)");

    struct alignas(64) P10CanonLuts {
        std::array<uint16_t, 6561> lr{};  // T0, T7, T8, T9, T10 -> [0, 3320]
        std::array<uint16_t, 6561> t2{};  // T2                  -> [0, 3644]
        std::array<uint16_t, 6561> t3{};  // T3                  -> [0, 3401]
        std::array<uint16_t, 6561> t11{}; // T11                 -> [0, 1700]
        std::array<uint16_t, 2187> t12{}; // T12 (7-cell)        -> [0, 1133]
        std::array<uint16_t, 6561> t13{}; // T13                 -> [0, 3320]
    };

    static const P10CanonLuts& p10_canon_luts() noexcept {
        static const P10CanonLuts luts = []() {
            P10CanonLuts out{};
            if constexpr (PatternVer == 3) {
                const auto& tbl = tables();
                uint32_t pow3[9];
                pow3[0] = 1u;
                for (int i = 1; i <= 8; ++i) pow3[i] = pow3[i - 1] * 3u;

                auto build_one = [&](int tid, int k, uint16_t* dst, uint16_t expected_cnt) {
                    const auto& ts = tbl.types[static_cast<size_t>(tid)];
                    const uint32_t sc = pow3[k];
                    std::vector<int32_t> remap(sc, -1);
                    uint32_t cnt = 0u;
                    uint8_t digits[8]{};
                    for (uint32_t s = 0; s < sc; ++s) {
                        uint32_t tmp = s;
                        for (int i = 0; i < k; ++i) {
                            digits[i] = static_cast<uint8_t>(tmp % 3u);
                            tmp /= 3u;
                        }
                        uint32_t canon = s;
                        for (int si = 1; si < ts.num_stab; ++si) {
                            uint32_t ps = 0u;
                            for (int i = 0; i < k; ++i) {
                                ps += static_cast<uint32_t>(digits[ts.stab_perms[si][i]]) * pow3[i];
                            }
                            if (ps < canon) canon = ps;
                        }
                        if (remap[canon] < 0) remap[canon] = static_cast<int32_t>(cnt++);
                        dst[s] = static_cast<uint16_t>(remap[canon]);
                    }
                    if (cnt != expected_cnt) std::abort();
                };
                build_one(0,  8, out.lr.data(),  3321u);
                build_one(2,  8, out.t2.data(),  3645u);
                build_one(3,  8, out.t3.data(),  3402u);
                build_one(11, 8, out.t11.data(), 1701u);
                build_one(12, 7, out.t12.data(), 1134u);
                build_one(13, 8, out.t13.data(), 3321u);
            }
            return out;
        }();
        return luts;
    }

    static inline void symmetrize_dual_screlu_p10(DualScreluP10Table& ds) noexcept {
        static constexpr uint8_t kParityCanon[kParityStates] = {
            0, 1, 1, 3, 1, 5, 3, 7, 1, 3, 5, 7, 3, 7, 7, 15
        };
        int32_t p_sum[kParityStates][32]{};
        uint32_t p_cnt[kParityStates]{};
        for (int m = 0; m < kParityStates; ++m) {
            const uint8_t c = kParityCanon[m];
            ++p_cnt[c];
            for (int f = 0; f < 32; ++f) p_sum[c][f] += ds.v_parity[m][f];
        }
        for (int m = 0; m < kParityStates; ++m) {
            const uint8_t c = kParityCanon[m];
            const double inv = 1.0 / static_cast<double>(p_cnt[c]);
            for (int f = 0; f < 32; ++f) {
                const long avg = std::lround(static_cast<double>(p_sum[c][f]) * inv);
                ds.v_parity[m][f] = static_cast<int8_t>(std::clamp<long>(avg, -127L, 127L));
            }
        }
    }

    static constexpr int kDsExtNumTypes = 3; // V3 only: T8 (Line3+2B), T9 (Line4+2B), T13 (Diag6+2C)
    static constexpr std::array<int, kDsExtNumTypes> kDsExtSrcType = {8, 9, 13};
    static constexpr int kDsL2Dim = 16;

    // Phase E58-B: Zero-additional-load 2nd hidden layer on top of DS32 (64 -> 16 -> 1)
    struct alignas(64) DualScreluL2Stage {
        int8_t  w1[16][64]{};   // Q6: round(w1 * 64.0), range [-127, 127]
        int32_t b1[16]{};       // Q13: round(b1 * 8192.0)
        int16_t w2[16]{};       // Q10: round(w2 * 1024.0)
        uint8_t pad[32]{};      // 64B alignment -> 1,152 B/stage (18 cache lines)
    };
    static_assert(sizeof(DualScreluL2Stage) == 1152, "DualScreluL2Stage must be 1152 bytes");

    struct alignas(64) DualScreluL2Table {
        uint8_t enabled = 0u;
        uint8_t reserved[63]{};
        DualScreluL2Stage stages[kMaxStages]{};
    };
    static_assert(sizeof(DualScreluL2Table) % 64 == 0, "DualScreluL2Table must be 64-byte aligned");

    struct alignas(8) P2CoreHeader {
        char     magic[8];        // "P2CORE64"
        uint32_t version;         // 1
        uint32_t num_stages;      // 22
        uint32_t total_states;    // 370656
        uint32_t var_states;      // 183708
        uint64_t payload_bytes;   // kNumStages * sizeof(StageTable)
        uint64_t checksum_fnv1a64;
        uint8_t  reserved[24];
    };
    static_assert(sizeof(P2CoreHeader) == 64, "P2CoreHeader must be 64 bytes");

    struct PatSpec {
        uint8_t  type_id      = 0;
        uint8_t  group_id     = 0;
        uint8_t  num_cells    = 0;
        uint8_t  has_var      = 0;
        uint32_t max_idx      = 0;
        uint32_t empty_idx    = 0;
        uint32_t state_count  = 0;
        uint32_t w_offset     = 0;
        uint32_t var_offset   = 0;
        uint8_t  cells[10]{};
    };

    struct TypeInfo {
        uint8_t  num_cells    = 0;
        uint8_t  group_id     = 0;
        uint8_t  has_var      = 0;
        uint8_t  num_stab     = 0;
        uint32_t state_count  = 0;
        uint32_t w_offset     = 0;
        uint32_t var_offset   = 0;
        uint8_t  stab_perms[8][10]{};
    };

    struct SqPatUpdate {
        uint16_t pow3 = 0;
        uint8_t  pat  = 0;
    };

    struct PatternTables {
        std::array<PatSpec, kNumPatterns>          pats{};
        std::array<TypeInfo, kNumTypes>            types{};
        alignas(16) std::array<uint16_t, kNumPatterns> max_idx_arr{};
        alignas(16) std::array<uint32_t, kNumPatterns> w_off{};
        alignas(16) std::array<uint8_t,  kVarInsts>    var_pat_idx{};
        alignas(16) std::array<uint32_t, kVarInsts>    var_off{};
        std::array<uint8_t, 64>                    sq_count{};
        std::array<std::array<SqPatUpdate, kMaxSqPats>, 64> sq_updates{};
        alignas(16) std::array<std::array<uint16_t, kNumPatterns>, 64> delta_pow3{};
        alignas(16) std::array<std::array<uint16_t, kNumPatterns>, 65> delta_pow3_x2{}; // row 64 is all-zero sentinel
    };

    __attribute__((always_inline)) static inline uint64_t ctz_or_64(uint64_t x) noexcept {
#if defined(__aarch64__)
        uint64_t r;
        __asm__("rbit %0, %1\n\tclz %0, %0" : "=&r"(r) : "r"(x));
        return r;
#else
        return x ? static_cast<uint64_t>(__builtin_ctzll(x)) : 64ULL;
#endif
    }

    __attribute__((always_inline)) static inline const PatternTables& tables() noexcept {
        return kTables;
    }

    static const std::array<std::array<uint16_t, kFmStatesPerType>, kFmNumTypes>& fm_canon8_tables() noexcept {
        static const auto tbls = []() {
            const auto& tbl = tables();
            std::array<std::array<uint16_t, kFmStatesPerType>, kFmNumTypes> out{};
            uint32_t pow3_8[8];
            pow3_8[0] = 1u;
            for (int i = 1; i < 8; ++i) pow3_8[i] = pow3_8[i - 1] * 3u;
            for (int ft = 0; ft < kFmNumTypes; ++ft) {
                const auto& ts = tbl.types[static_cast<size_t>(kFmSrcType[static_cast<size_t>(ft)])];
                uint8_t digits[8]{};
                for (uint32_t s = 0; s < static_cast<uint32_t>(kFmStatesPerType); ++s) {
                    uint32_t tmp = s;
                    for (int i = 0; i < 8; ++i) {
                        digits[i] = static_cast<uint8_t>(tmp % 3u);
                        tmp /= 3u;
                    }
                    uint32_t canon = s;
                    for (int si = 1; si < ts.num_stab; ++si) {
                        uint32_t ps = 0;
                        for (int i = 0; i < 8; ++i) {
                            ps += static_cast<uint32_t>(digits[ts.stab_perms[si][i]]) * pow3_8[i];
                        }
                        if (ps < canon) canon = ps;
                    }
                    out[static_cast<size_t>(ft)][s] = static_cast<uint16_t>(canon);
                }
            }
            return out;
        }();
        return tbls;
    }

    template <int Rank>
    static void symmetrize_folded_fm(FoldedFmTableT<Rank>& fm) {
        static constexpr uint8_t kParityCanon[kParityStates] = {
            0, 1, 1, 3, 1, 5, 3, 7, 1, 3, 5, 7, 3, 7, 7, 15
        };
        const auto& canon8 = fm_canon8_tables();
        std::vector<int32_t> sum(static_cast<size_t>(kFmStatesPerType) * Rank, 0);
        std::vector<uint32_t> cnt(static_cast<size_t>(kFmStatesPerType), 0u);
        for (int ft = 0; ft < kFmNumTypes; ++ft) {
            std::fill(sum.begin(), sum.end(), 0);
            std::fill(cnt.begin(), cnt.end(), 0u);
            for (int s = 0; s < kFmStatesPerType; ++s) {
                const uint16_t c = canon8[static_cast<size_t>(ft)][static_cast<size_t>(s)];
                ++cnt[c];
                for (int f = 0; f < Rank; ++f) {
                    sum[static_cast<size_t>(c) * Rank + f] += fm.v_pat[ft][s][f];
                }
            }
            for (int s = 0; s < kFmStatesPerType; ++s) {
                const uint16_t c = canon8[static_cast<size_t>(ft)][static_cast<size_t>(s)];
                const double inv = 1.0 / static_cast<double>(cnt[c]);
                for (int f = 0; f < Rank; ++f) {
                    const long avg = std::lround(static_cast<double>(sum[static_cast<size_t>(c) * Rank + f]) * inv);
                    fm.v_pat[ft][s][f] = static_cast<int8_t>(std::clamp<long>(avg, -127L, 127L));
                }
            }
        }
        int32_t p_sum[kParityStates][Rank]{};
        uint32_t p_cnt[kParityStates]{};
        for (int m = 0; m < kParityStates; ++m) {
            const uint8_t c = kParityCanon[m];
            ++p_cnt[c];
            for (int f = 0; f < Rank; ++f) p_sum[c][f] += fm.v_parity[m][f];
        }
        for (int m = 0; m < kParityStates; ++m) {
            const uint8_t c = kParityCanon[m];
            const double inv = 1.0 / static_cast<double>(p_cnt[c]);
            for (int f = 0; f < Rank; ++f) {
                const long avg = std::lround(static_cast<double>(p_sum[c][f]) * inv);
                fm.v_parity[m][f] = static_cast<int8_t>(std::clamp<long>(avg, -127L, 127L));
            }
        }
    }

    template <typename DsTable>
    static inline void symmetrize_dual_screlu(DsTable& ds) noexcept {
        static constexpr int kRank = DsTable::kRank;
        static constexpr uint8_t kParityCanon[kParityStates] = {
            0, 1, 1, 3, 1, 5, 3, 7, 1, 3, 5, 7, 3, 7, 7, 15
        };
        const auto& canon8 = fm_canon8_tables();
        uint32_t cnt[kFmStatesPerType]{};
        int32_t  sum[kFmStatesPerType]{};
        for (int ft = 0; ft < kFmNumTypes; ++ft) {
            std::fill(cnt, cnt + kFmStatesPerType, 0u);
            for (int s = 0; s < kFmStatesPerType; ++s) {
                ++cnt[canon8[static_cast<size_t>(ft)][static_cast<size_t>(s)]];
            }
            for (int f = 0; f < kRank; ++f) {
                std::fill(sum, sum + kFmStatesPerType, 0);
                for (int s = 0; s < kFmStatesPerType; ++s) {
                    const uint16_t c = canon8[static_cast<size_t>(ft)][static_cast<size_t>(s)];
                    sum[c] += ds.v_pat[ft][s][f];
                }
                for (int s = 0; s < kFmStatesPerType; ++s) {
                    const uint16_t c = canon8[static_cast<size_t>(ft)][static_cast<size_t>(s)];
                    const long avg = std::lround(static_cast<double>(sum[c]) / static_cast<double>(cnt[c]));
                    ds.v_pat[ft][s][f] = static_cast<int8_t>(std::clamp<long>(avg, -127L, 127L));
                }
            }
        }
        int32_t p_sum[kParityStates][kRank]{};
        uint32_t p_cnt[kParityStates]{};
        for (int m = 0; m < kParityStates; ++m) {
            const uint8_t c = kParityCanon[m];
            ++p_cnt[c];
            for (int f = 0; f < kRank; ++f) p_sum[c][f] += ds.v_parity[m][f];
        }
        for (int m = 0; m < kParityStates; ++m) {
            const uint8_t c = kParityCanon[m];
            const double inv = 1.0 / static_cast<double>(p_cnt[c]);
            for (int f = 0; f < kRank; ++f) {
                const long avg = std::lround(static_cast<double>(p_sum[c][f]) * inv);
                ds.v_parity[m][f] = static_cast<int8_t>(std::clamp<long>(avg, -127L, 127L));
            }
        }
    }

    static const std::array<std::array<uint16_t, kFmStatesPerType>, kDsExtNumTypes>& ds_ext_canon8_tables() noexcept {
        static const auto tbls = []() {
            std::array<std::array<uint16_t, kFmStatesPerType>, kDsExtNumTypes> out{};
            if constexpr (PatternVer == 3) {
                const auto& tbl = tables();
                uint32_t pow3_8[8];
                pow3_8[0] = 1u;
                for (int i = 1; i < 8; ++i) pow3_8[i] = pow3_8[i - 1] * 3u;
                for (int et = 0; et < kDsExtNumTypes; ++et) {
                    const auto& ts = tbl.types[static_cast<size_t>(kDsExtSrcType[static_cast<size_t>(et)])];
                    uint8_t digits[8]{};
                    for (uint32_t s = 0; s < static_cast<uint32_t>(kFmStatesPerType); ++s) {
                        uint32_t tmp = s;
                        for (int i = 0; i < 8; ++i) {
                            digits[i] = static_cast<uint8_t>(tmp % 3u);
                            tmp /= 3u;
                        }
                        uint32_t canon = s;
                        for (int si = 1; si < ts.num_stab; ++si) {
                            uint32_t ps = 0;
                            for (int i = 0; i < 8; ++i) {
                                ps += static_cast<uint32_t>(digits[ts.stab_perms[si][i]]) * pow3_8[i];
                            }
                            if (ps < canon) canon = ps;
                        }
                        out[static_cast<size_t>(et)][s] = static_cast<uint16_t>(canon);
                    }
                }
            }
            return out;
        }();
        return tbls;
    }

    static constexpr int orbit_heat(int sq) noexcept {
        const int r0 = sq >> 3, c0 = sq & 7;
        const int r = (r0 < 4) ? r0 : (7 - r0);
        const int c = (c0 < 4) ? c0 : (7 - c0);
        const int a = (r < c) ? r : c;
        const int b = (r < c) ? c : r;
        if (a == 3 && b == 3) return 0; // (3,3)
        if (a == 2 && b == 3) return 1; // (2,3)
        if (a == 2 && b == 2) return 2; // (2,2)
        if (a == 1 && b == 3) return 3; // (1,3)
        if (a == 1 && b == 2) return 4; // (1,2)
        if (a == 0 && b == 3) return 5; // (0,3)
        if (a == 1 && b == 1) return 6; // (1,1)
        if (a == 0 && b == 2) return 7; // (0,2)
        if (a == 0 && b == 1) return 8; // (0,1)
        return 9;                       // (0,0)
    }

    struct RuntimeV3Data {
        PatternTables                 tbl{};
        HugePageBuffer<StageTable>    stages;
        HugePageBuffer<VarStageTable> var_stages;
        HugePageBuffer<DualScreluTable32> ds32;
        std::unique_ptr<P10CanonLuts> p10_luts;
    };

