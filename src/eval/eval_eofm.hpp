#pragma once

#include <algorithm>
#include <array>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <memory>
#include <sstream>
#include <string>
#include <vector>

#if defined(__ARM_NEON) || defined(__aarch64__)
#include <arm_neon.h>
#endif

#include "core/bitboard_simd.hpp"
#include "core/board.hpp"
#include "core/types.hpp"
#include "eval/eval_common.hpp"
#include "eval/eval_interface.hpp"

namespace p2c::eval {

// -----------------------------------------------------------------------------
// Phase E6-A: EoFmEval (eofm_50)
//   - A1b_Compact_50 pattern set:
//       * Stage-1 (EO-FM): 7 types, 26 instances, 164,025 states/stage
//       * Gate-2  (VMob) : 2 lightweight L1D-resident antisymmetric LUTs (4.0 KiB/stage)
//       * Stage-2 (Rest) : 5 types, 24 instances, 180,063 states/stage
//   - 22-stage non-uniform parity-separated schedule (PLY_TO_STAGE[60])
//   - Stage-Major HugePages allocation (~62.7 MiB -> 32 x 2 MiB HugePages)
//   - 7 Q-register (56-lane) NEON incremental update & 0-unmake PreInvertedState
//   - Zero-shuffle Stage-1 EO-FM NEON kernel + SQRT_LUT[256] sigma
//   - 2-stage Sigma-Adaptive Cascade FastGate (NORMAL_NW / MPC_PROBE)
// -----------------------------------------------------------------------------

// Exact odd-symmetric integer truncation-toward-zero right shift (never floors toward -inf).
template <int Shift>
inline constexpr int64_t sym_div_pow2_64(int64_t x) noexcept {
    static_assert(Shift >= 1 && Shift <= 30, "Shift out of range");
    if (x >= 0) {
        return static_cast<int64_t>(static_cast<uint64_t>(x) >> Shift);
    }
    const uint64_t mag = 0ULL - static_cast<uint64_t>(x);
    return -static_cast<int64_t>(mag >> Shift);
}

inline constexpr int16_t clamp_score_i64(int64_t x) noexcept {
    if (x >  SCORE_MAX) return static_cast<int16_t>( SCORE_MAX);
    if (x < -SCORE_MAX) return static_cast<int16_t>(-SCORE_MAX);
    return static_cast<int16_t>(x);
}

inline constexpr int16_t clamp_s16_sym(int32_t x) noexcept {
    if (x >  32767) return static_cast<int16_t>( 32767);
    if (x < -32767) return static_cast<int16_t>(-32767);
    return static_cast<int16_t>(x);
}

// 22-stage non-uniform parity-separated schedule (ply 0..59 -> stage 0..21).
// Allocates 1 ply/stage across ply 34..39 (20..25 empties).
inline constexpr std::array<uint8_t, 60> PLY_TO_STAGE = {
    // B0: ply 0..11 -> 0 / 1
    0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1,
    // B1: ply 12..19 -> 2 / 3
    2, 3, 2, 3, 2, 3, 2, 3,
    // B2: ply 20..25 -> 4 / 5
    4, 5, 4, 5, 4, 5,
    // B3: ply 26..29 -> 6 / 7
    6, 7, 6, 7,
    // B4: ply 30..33 -> 8 / 9
    8, 9, 8, 9,
    // B5: ply 34..35 -> 10 / 11 (1 ply/stage)
    10, 11,
    // B6: ply 36..37 -> 12 / 13 (1 ply/stage)
    12, 13,
    // B7: ply 38..39 -> 14 / 15 (1 ply/stage)
    14, 15,
    // B8: ply 40..43 -> 16 / 17
    16, 17, 16, 17,
    // B9: ply 44..47 -> 18 / 19
    18, 19, 18, 19,
    // B10: ply 48..59 -> 20 / 21
    20, 21, 20, 21, 20, 21, 20, 21, 20, 21, 20, 21
};

// L1D-resident 256-entry integer sqrt LUT:
// var_sum unit = 2048 units/disc^2; idx = min(var_sum >> 8, 255) spans 0.00..5.65 discs
// with 8x higher resolution across 0.5..2.0 discs (sigma_q = 128 per disc).
inline const std::array<uint16_t, 256>& eofm_sqrt_lut() noexcept {
    alignas(64) static const std::array<uint16_t, 256> lut = []() {
        std::array<uint16_t, 256> t{};
        t[0] = 0;
        for (int i = 1; i < 256; ++i) {
            t[static_cast<size_t>(i)] = static_cast<uint16_t>(
                std::lround(128.0 * std::sqrt(static_cast<double>(i) / 8.0))
            );
        }
        return t;
    }();
    return lut;
}

class EoFmEval {
public:
    static constexpr bool kIncremental        = true;
    static constexpr bool kHasSigma           = true;
    static constexpr bool kHasFastGate        = true;
    static constexpr bool kHasRegDiff         = true;
    static constexpr bool kHasCascadeFastGate = true;
    static constexpr bool kHasMoDelta         = true;

    static constexpr int kNumPlies       = 60;
    static constexpr int kNumStages      = 22;
    static constexpr int kNumS1Types     = 7;
    static constexpr int kNumS2Types     = 5;
    static constexpr int kNumTypes       = kNumS1Types + kNumS2Types;
    static constexpr int kNumS1Inst      = 26;
    static constexpr int kNumS2Inst      = 24;
    static constexpr int kNumPatterns    = kNumS1Inst + kNumS2Inst; // 50
    static constexpr int kPaddedLanes    = 56; // 7 Q-registers (50 patterns + 6 zero pad)
    static constexpr int kS1States       = 164025;
    static constexpr int kS2States       = 180063;
    static constexpr int kVmobBins       = 32;
    static constexpr int kDefaultFmScale = 256;

    struct alignas(16) PreInvertedState {
        alignas(16) uint16_t base[kPaddedLanes]{};
    };

    // Strict 16-byte Stage-1 EO-FM + Sigma entry (Q4 weight unit: 1 SCORE_UNIT = 16, 1 disc = 2048).
    struct alignas(16) FmEntry16_EO12_Sigma {
        int16_t  w_tilde; // odd-symmetric linear weight (self-interaction pre-absorbed)
        uint16_t var;     // even-symmetric local residual variance slot [0..65535]
        int8_t   e[6];    // even factors (strictly even: e(inv(s)) == +e(s))
        int8_t   o[6];    // odd  factors (strictly odd : o(inv(s)) == -o(s))
    };
    static_assert(sizeof(FmEntry16_EO12_Sigma) == 16, "FmEntry16_EO12_Sigma must be 16 bytes");

    struct alignas(64) StageTable {
        FmEntry16_EO12_Sigma s1[kS1States]{};
        int16_t  s2[kS2States]{};
        int16_t  s2_pad = 0;
        int16_t  vmob_mob[kVmobBins][kVmobBins]{};
        int16_t  vmob_pot[kVmobBins][kVmobBins]{};
        int32_t  linear_bias  = 0;
        int16_t  fm_scale     = kDefaultFmScale;
        uint16_t reserved_pad = 0;
        uint8_t  tail_pad[40]{}; // Zero compiler padding for deterministic fnv1a64
    };
    static_assert(sizeof(StageTable) % 64 == 0, "StageTable must be 64-byte aligned in size");

    struct StageGateParams {
        uint16_t c1_q8 = 512;
        int16_t  b1    = 512;
        uint16_t c2_q8 = 384;
        int16_t  b2    = 384;
    };

    struct FastGateParams {
        static constexpr int kModeNormal   = 0;
        static constexpr int kModeMpcProbe = 1;

        std::array<std::array<StageGateParams, 2>, kNumStages> params{};

        FastGateParams() noexcept { default_init(); }

        void default_init() noexcept {
            for (int st = 0; st < kNumStages; ++st) {
                params[static_cast<size_t>(st)][kModeNormal]   = StageGateParams{512, 512, 384, 384};
                params[static_cast<size_t>(st)][kModeMpcProbe] = StageGateParams{640, 640, 512, 512};
            }
        }

        bool operator==(const FastGateParams& rhs) const noexcept {
            for (int st = 0; st < kNumStages; ++st) {
                for (int m = 0; m < 2; ++m) {
                    const auto& a = params[static_cast<size_t>(st)][static_cast<size_t>(m)];
                    const auto& b = rhs.params[static_cast<size_t>(st)][static_cast<size_t>(m)];
                    if (a.c1_q8 != b.c1_q8 || a.b1 != b.b1 || a.c2_q8 != b.c2_q8 || a.b2 != b.b2) {
                        return false;
                    }
                }
            }
            return true;
        }

        bool save_csv(const std::string& path) const {
            std::ofstream ofs(path);
            if (!ofs) return false;
            ofs << "stage,mode,c1_q8,b1,c2_q8,b2\n";
            for (int st = 0; st < kNumStages; ++st) {
                for (int m = 0; m < 2; ++m) {
                    const auto& p = params[static_cast<size_t>(st)][static_cast<size_t>(m)];
                    ofs << st << ',' << m << ',' << p.c1_q8 << ',' << p.b1 << ','
                        << p.c2_q8 << ',' << p.b2 << '\n';
                }
            }
            return static_cast<bool>(ofs);
        }

        bool load_csv(const std::string& path) {
            std::ifstream ifs(path);
            if (!ifs) return false;
            FastGateParams tmp;
            std::string line;
            int parsed = 0;
            while (std::getline(ifs, line)) {
                if (line.empty()) continue;
                size_t pos = line.find_first_not_of(" \t\r\n");
                if (pos == std::string::npos) continue;
                std::string work = line.substr(pos);
                const std::string prefix = "# eofm_fg:";
                if (work.rfind(prefix, 0) == 0) {
                    work = work.substr(prefix.size());
                } else if (work[0] == '#') {
                    continue;
                }
                for (char& ch : work) {
                    if (ch == ',') ch = ' ';
                }
                std::istringstream iss(work);
                int st = -1, mode = -1;
                int c1 = 0, b1 = 0, c2 = 0, b2 = 0;
                if (!(iss >> st >> mode >> c1 >> b1 >> c2 >> b2)) continue;
                if (st < 0 || st >= kNumStages || mode < 0 || mode > 1) continue;
                tmp.params[static_cast<size_t>(st)][static_cast<size_t>(mode)] = StageGateParams{
                    static_cast<uint16_t>(std::clamp(c1, 0, 65535)),
                    static_cast<int16_t>(std::clamp(b1, 0, 32767)),
                    static_cast<uint16_t>(std::clamp(c2, 0, 65535)),
                    static_cast<int16_t>(std::clamp(b2, 0, 32767))
                };
                ++parsed;
            }
            if (parsed <= 0) return false;
            *this = tmp;
            return true;
        }
    };

    struct alignas(8) EoFmHeader {
        char     magic[8];        // "EOFM050\0"
        uint32_t version;         // 1
        uint32_t num_stages;      // 22
        uint32_t s1_states;       // 164025
        uint32_t s2_states;       // 180063
        uint64_t payload_bytes;   // kNumStages * sizeof(StageTable)
        uint64_t checksum_fnv1a64;
        uint8_t  reserved[24];
    };
    static_assert(sizeof(EoFmHeader) == 64, "EoFmHeader must be 64 bytes");

    struct PatSpec {
        uint8_t  type_id      = 0;
        uint8_t  num_cells    = 0;
        uint8_t  stage_group  = 0; // 0 = Stage-1 (EO-FM 26), 1 = Stage-2 (Rest 24)
        uint32_t max_idx      = 0;
        uint32_t empty_idx    = 0;
        uint32_t state_count  = 0;
        uint32_t table_offset = 0;
        uint8_t  cells[10]{};
    };

    struct SqPatUpdate {
        uint16_t pow3   = 0;
        uint8_t  pat_id = 0;
    };

    struct TypeSymInfo {
        uint8_t  num_cells    = 0;
        uint8_t  stage_group  = 0; // 0 = Stage-1, 1 = Stage-2
        uint32_t state_count  = 0;
        uint32_t table_offset = 0;
        uint8_t  num_stab     = 0;
        uint8_t  stab_perms[8][10]{};
    };

    struct PatternTables {
        alignas(64) std::array<std::array<uint16_t, kPaddedLanes>, 64> delta_pow3{};
        alignas(16) std::array<uint16_t, kPaddedLanes> max_idx_arr{};
        alignas(16) std::array<uint32_t, 28> s1_byte_off{}; // 26 used + 2 zero pad
        alignas(16) std::array<uint32_t, 24> s2_byte_off{}; // 24 used
        std::array<PatSpec, kNumPatterns>          pats{};
        std::array<TypeSymInfo, kNumTypes>         types{};
        std::array<std::array<SqPatUpdate, 20>, 64> sq_updates{};
        std::array<uint8_t, 64>                    sq_count{};
    };

    static const PatternTables& tables() {
        static const PatternTables tbl = build_tables();
        return tbl;
    }

    struct Weights {
        HugePageBuffer<StageTable> stages;

        Weights() { zero_init(); }

        void zero_init() {
            stages.assign(kNumStages, StageTable{});
            for (int st = 0; st < kNumStages; ++st) {
                stages[static_cast<size_t>(st)].fm_scale = kDefaultFmScale;
            }
        }

        size_t memory_bytes() const noexcept {
            return stages.size() * sizeof(StageTable);
        }

        // Symmetrization preserving free tempo / parity / zugzwang (matching FusedNTupleEval):
        //   - D4 stabilizer orbit only: w_tilde, s2 (color inversion kept independent)
        //   - G x Z2 combined orbit  : e[6], o[6], var (even/odd/even under color inversion)
        //   - Free linear_bias & vmob tables (no forced antisymmetry)
        void symmetrize() {
            const auto& tbl = tables();
            uint32_t pow3_arr[11];
            pow3_arr[0] = 1;
            for (int i = 1; i <= 10; ++i) pow3_arr[i] = pow3_arr[i - 1] * 3u;

            for (int tid = 0; tid < kNumTypes; ++tid) {
                const auto& ts = tbl.types[static_cast<size_t>(tid)];
                const int k = ts.num_cells;
                const uint32_t sc = ts.state_count;
                const uint32_t max_i = sc - 1u;
                std::vector<uint8_t> digits(static_cast<size_t>(k), 0);

                auto min_orbit = [&](uint32_t s) noexcept -> uint32_t {
                    uint32_t tmp = s;
                    for (int i = 0; i < k; ++i) {
                        digits[static_cast<size_t>(i)] = static_cast<uint8_t>(tmp % 3u);
                        tmp /= 3u;
                    }
                    uint32_t canon = s;
                    for (int si = 1; si < ts.num_stab; ++si) {
                        uint32_t ps = 0;
                        for (int i = 0; i < k; ++i) {
                            ps += static_cast<uint32_t>(digits[ts.stab_perms[si][i]]) * pow3_arr[i];
                        }
                        if (ps < canon) canon = ps;
                    }
                    return canon;
                };

                std::vector<uint32_t> d4_canon(sc);
                std::vector<uint32_t> gz2_canon;
                std::vector<uint8_t>  gz2_mode;
                if (ts.stage_group == 0) {
                    gz2_canon.resize(sc);
                    gz2_mode.resize(sc);
                }
                for (uint32_t s = 0; s < sc; ++s) {
                    const uint32_t cp = min_orbit(s);
                    d4_canon[s] = cp;
                    if (ts.stage_group == 0) {
                        const uint32_t cn = min_orbit(max_i - s);
                        if (cp == cn) {
                            gz2_canon[s] = cp;
                            gz2_mode[s]  = 2u;
                        } else if (cp < cn) {
                            gz2_canon[s] = cp;
                            gz2_mode[s]  = 0u;
                        } else {
                            gz2_canon[s] = cn;
                            gz2_mode[s]  = 1u;
                        }
                    }
                }

                for (int st = 0; st < kNumStages; ++st) {
                    auto& tab = stages[static_cast<size_t>(st)];
                    if (ts.stage_group == 0) {
                        FmEntry16_EO12_Sigma* ptr = tab.s1 + ts.table_offset;
                        for (uint32_t s = 0; s < sc; ++s) {
                            const int16_t w_src = clamp_s16_sym(ptr[d4_canon[s]].w_tilde);
                            const uint32_t gc   = gz2_canon[s];
                            const uint8_t  gm   = gz2_mode[s];
                            FmEntry16_EO12_Sigma dst = ptr[gc];
                            dst.w_tilde = w_src;
                            for (int d = 0; d < 6; ++d) {
                                dst.e[d] = clamp_s8_sym(dst.e[d]);
                                dst.o[d] = clamp_s8_sym(dst.o[d]);
                            }
                            if (gm == 2u) {
                                for (int d = 0; d < 6; ++d) dst.o[d] = 0;
                            } else if (gm == 1u) {
                                for (int d = 0; d < 6; ++d) {
                                    dst.o[d] = static_cast<int8_t>(-dst.o[d]);
                                }
                            }
                            ptr[s] = dst;
                        }
                    } else {
                        int16_t* ptr = tab.s2 + ts.table_offset;
                        for (uint32_t s = 0; s < sc; ++s) {
                            ptr[s] = clamp_s16_sym(ptr[d4_canon[s]]);
                        }
                    }
                }
            }

            for (int st = 0; st < kNumStages; ++st) {
                auto& tab = stages[static_cast<size_t>(st)];
                tab.s2_pad       = 0;
                tab.reserved_pad = 0;
                std::memset(tab.tail_pad, 0, sizeof(tab.tail_pad));
                for (int a = 0; a < kVmobBins; ++a) {
                    for (int b = 0; b < kVmobBins; ++b) {
                        tab.vmob_mob[a][b] = clamp_s16_sym(tab.vmob_mob[a][b]);
                        tab.vmob_pot[a][b] = clamp_s16_sym(tab.vmob_pot[a][b]);
                    }
                }
            }
        }

        void randomize(uint64_t seed, bool extreme = false) {
            auto next_rng = [](uint64_t& st) -> uint64_t {
                uint64_t z = (st += 0x9E3779B97F4A7C15ULL);
                z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
                z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
                return z ^ (z >> 31);
            };
            uint64_t rng = seed ^ 0xE0F5005012345678ULL;
            (void)tables();

            stages.resize(kNumStages);
            for (int st = 0; st < kNumStages; ++st) {
                auto& tab = stages[static_cast<size_t>(st)];
                for (int i = 0; i < kS1States; ++i) {
                    auto& e = tab.s1[i];
                    uint64_t r0 = next_rng(rng);
                    e.w_tilde = extreme
                        ? ((r0 & 1ULL) ? static_cast<int16_t>(32767) : static_cast<int16_t>(-32767))
                        : static_cast<int16_t>(static_cast<int>(r0 % 1025ULL) - 512);
                    uint64_t rv = next_rng(rng);
                    e.var = extreme
                        ? static_cast<uint16_t>(65535u)
                        : static_cast<uint16_t>(rv % 2048u);
                    for (int d = 0; d < 6; ++d) {
                        uint64_t re = next_rng(rng);
                        uint64_t ro = next_rng(rng);
                        e.e[d] = extreme
                            ? ((re & 1ULL) ? static_cast<int8_t>(127) : static_cast<int8_t>(-127))
                            : static_cast<int8_t>(static_cast<int>(re % 97ULL) - 48);
                        e.o[d] = extreme
                            ? ((ro & 1ULL) ? static_cast<int8_t>(127) : static_cast<int8_t>(-127))
                            : static_cast<int8_t>(static_cast<int>(ro % 97ULL) - 48);
                    }
                }
                for (int i = 0; i < kS2States; ++i) {
                    uint64_t r = next_rng(rng);
                    tab.s2[i] = extreme
                        ? ((r & 1ULL) ? static_cast<int16_t>(32767) : static_cast<int16_t>(-32767))
                        : static_cast<int16_t>(static_cast<int>(r % 1025ULL) - 512);
                }
                for (int a = 0; a < kVmobBins; ++a) {
                    for (int b = 0; b < kVmobBins; ++b) {
                        uint64_t r1 = next_rng(rng);
                        uint64_t r2 = next_rng(rng);
                        tab.vmob_mob[a][b] = extreme
                            ? ((r1 & 1ULL) ? static_cast<int16_t>(32767) : static_cast<int16_t>(-32767))
                            : static_cast<int16_t>(static_cast<int>(r1 % 1025ULL) - 512);
                        tab.vmob_pot[a][b] = extreme
                            ? ((r2 & 1ULL) ? static_cast<int16_t>(32767) : static_cast<int16_t>(-32767))
                            : static_cast<int16_t>(static_cast<int>(r2 % 1025ULL) - 512);
                    }
                }
                const uint64_t rb = next_rng(rng);
                tab.linear_bias = extreme
                    ? ((rb & 1ULL) ? 2047 : -2047)
                    : static_cast<int32_t>(static_cast<int>(rb % 2049ULL) - 1024);
                tab.fm_scale    = extreme ? static_cast<int16_t>(32767) : kDefaultFmScale;
            }
            symmetrize();
        }

        bool save_p2z(const std::string& path) const {
            if (stages.size() != kNumStages) return false;
            const uint64_t payload = static_cast<uint64_t>(kNumStages) * sizeof(StageTable);
            const uint64_t cksum   = fnv1a64(stages.data(), payload);

            EoFmHeader hdr{};
            std::memcpy(hdr.magic, "EOFM050\0", 8);
            hdr.version         = 1u;
            hdr.num_stages      = static_cast<uint32_t>(kNumStages);
            hdr.s1_states       = static_cast<uint32_t>(kS1States);
            hdr.s2_states       = static_cast<uint32_t>(kS2States);
            hdr.payload_bytes   = payload;
            hdr.checksum_fnv1a64 = cksum;

            std::ofstream ofs(path, std::ios::binary);
            if (!ofs) return false;
            ofs.write(reinterpret_cast<const char*>(&hdr), sizeof(hdr));
            ofs.write(reinterpret_cast<const char*>(stages.data()), static_cast<std::streamsize>(payload));
            return static_cast<bool>(ofs);
        }

        bool load_p2z(const std::string& path) {
            std::ifstream ifs(path, std::ios::binary);
            if (!ifs) return false;

            EoFmHeader hdr{};
            ifs.read(reinterpret_cast<char*>(&hdr), sizeof(hdr));
            if (!ifs) return false;

            const uint64_t expected_payload = static_cast<uint64_t>(kNumStages) * sizeof(StageTable);
            if (std::memcmp(hdr.magic, "EOFM050\0", 8) != 0) return false;
            if (hdr.version    != 1u) return false;
            if (hdr.num_stages != static_cast<uint32_t>(kNumStages)) return false;
            if (hdr.s1_states  != static_cast<uint32_t>(kS1States)) return false;
            if (hdr.s2_states  != static_cast<uint32_t>(kS2States)) return false;
            if (hdr.payload_bytes != expected_payload) return false;

            HugePageBuffer<StageTable> tmp(kNumStages);
            ifs.read(reinterpret_cast<char*>(tmp.data()), static_cast<std::streamsize>(expected_payload));
            if (!ifs) return false;

            if (fnv1a64(tmp.data(), expected_payload) != hdr.checksum_fnv1a64) return false;

            stages = std::move(tmp);
            symmetrize();
            return true;
        }
    };

    EoFmEval() : weights_(default_zero_weights()) {
        reset(Board::initial().P, Board::initial().O);
    }

    explicit EoFmEval(std::shared_ptr<const Weights> weights,
                      FastGateParams fg = FastGateParams{})
        : weights_(weights ? std::move(weights) : default_zero_weights()),
          fg_params_(fg) {
        reset(Board::initial().P, Board::initial().O);
    }

    const std::shared_ptr<const Weights>& weights() const noexcept { return weights_; }
    const FastGateParams& fast_gate_params() const noexcept { return fg_params_; }
    bool has_explicit_fg_params() const noexcept { return fg_explicit_; }
    void set_fast_gate_params(const FastGateParams& fg, bool is_explicit = true) noexcept {
        fg_params_   = fg;
        fg_explicit_ = is_explicit;
    }
    bool load_fast_gate_csv(const std::string& path) {
        if (!fg_params_.load_csv(path)) return false;
        fg_explicit_ = true;
        return true;
    }

    size_t footprint_bytes() const noexcept {
        return weights_ ? weights_->memory_bytes() : 0u;
    }

    void reset(uint64_t P, uint64_t O) noexcept {
        compute_indices_rel(P, O, idx_);
        stm_ = 0u;
    }

    void make_move(uint64_t, uint64_t, int sq, uint64_t flipped) noexcept {
#if defined(__ARM_NEON) || defined(__aarch64__)
        if (stm_ == 0) apply_move_neon<false>(sq, flipped);
        else           apply_move_neon<true>(sq, flipped);
#else
        apply_move_scalar(stm_ == 0 ? -1 : 1, sq, flipped);
#endif
        stm_ ^= 1u;
    }

    void unmake_move(uint64_t, uint64_t, int sq, uint64_t flipped) noexcept {
        stm_ ^= 1u;
#if defined(__ARM_NEON) || defined(__aarch64__)
        if (stm_ == 0) apply_move_neon<true>(sq, flipped);
        else           apply_move_neon<false>(sq, flipped);
#else
        apply_move_scalar(stm_ == 0 ? 1 : -1, sq, flipped);
#endif
    }

    void make_pass() noexcept { stm_ ^= 1u; }
    void unmake_pass() noexcept { stm_ ^= 1u; }

    EvalOutput evaluate(uint64_t P, uint64_t O, int ply) const noexcept {
        return evaluate_with_indices_neon(P, O, ply, idx_, stm_, ~0ULL);
    }

    EvalOutput evaluate_with_moves(uint64_t P, uint64_t O, int ply, uint64_t mP_known) const noexcept {
        return evaluate_with_indices_neon(P, O, ply, idx_, stm_, mP_known);
    }

    EvalOutput evaluate_stateless(uint64_t P, uint64_t O, int ply) const noexcept {
        alignas(16) uint16_t local_idx[kPaddedLanes]{};
        compute_indices_rel(P, O, local_idx);
        return evaluate_with_indices_neon(P, O, ply, local_idx, 0u, ~0ULL);
    }

    EvalOutput evaluate_stateless_fast(uint64_t P, uint64_t O, int ply) const noexcept {
        alignas(16) uint16_t local_idx[kPaddedLanes]{};
        compute_indices_rel(P, O, local_idx);
        const int stage = stage_for_ply(ply);
        const auto& tab = weights_->stages[static_cast<size_t>(stage)];
        int64_t y_s1_q4 = 0;
        uint16_t sigma_q = 0;
#if defined(__ARM_NEON) || defined(__aarch64__)
        uint16x8_t eff_v[7];
        load_eff_v(local_idx, 0u, eff_v);
        eval_stage1_neon(tab, eff_v, y_s1_q4, sigma_q);
#else
        (void)P; (void)O;
        eval_stage1_scalar(tab, local_idx, 0u, y_s1_q4, sigma_q);
#endif
        return EvalOutput{clamp_score_i64(sym_div_pow2_64<4>(y_s1_q4)), sigma_q};
    }

    void evaluate_components(uint64_t P, uint64_t O, int ply, uint64_t mP_known,
                             int16_t& out_y_s1, int16_t& out_y_g2,
                             int16_t& out_y_full, uint16_t& out_sigma_q) const noexcept {
#if defined(__ARM_NEON) || defined(__aarch64__)
        uint16x8_t eff_v[7];
        load_eff_v(idx_, stm_, eff_v);
        eval_components_eff_v_neon(P, O, ply, eff_v, mP_known, out_y_s1, out_y_g2, out_y_full, out_sigma_q);
#else
        eval_components_scalar(P, O, ply, idx_, stm_, mP_known, out_y_s1, out_y_g2, out_y_full, out_sigma_q);
#endif
    }

    void evaluate_d1_child_components(const PreInvertedState& st, int sq, uint64_t flipped,
                                      uint64_t cP, uint64_t cO, int child_ply, uint64_t c_moves,
                                      int16_t& out_y_s1, int16_t& out_y_g2,
                                      int16_t& out_y_full, uint16_t& out_sigma_q) const noexcept {
#if defined(__ARM_NEON) || defined(__aarch64__)
        uint16x8_t eff_v[7];
        compute_d1_eff_neon(st, sq, flipped, eff_v);
        eval_components_eff_v_neon(cP, cO, child_ply, eff_v, c_moves, out_y_s1, out_y_g2, out_y_full, out_sigma_q);
#else
        alignas(16) uint16_t eff_buf[kPaddedLanes]{};
        compute_d1_eff_scalar(st, sq, flipped, eff_buf);
        eval_components_scalar(cP, cO, child_ply, eff_buf, 0u, c_moves, out_y_s1, out_y_g2, out_y_full, out_sigma_q);
#endif
    }

    EvalOutput evaluate_cascade_lazy(uint64_t P, uint64_t O, int ply, uint64_t mP_known,
                                     int alpha, int beta, int fg_mode,
                                     bool& out_lazy_hit,
                                     uint8_t* out_gate_stage = nullptr,
                                     int empties_known = -1) const noexcept {
        const bool use_fg = (beta == alpha + 1);
        return evaluate_cascade_with_indices_neon(P, O, ply, idx_, stm_, mP_known,
                                                  alpha, beta, fg_mode, use_fg,
                                                  out_lazy_hit, out_gate_stage,
                                                  empties_known);
    }

    EvalOutput evaluate_lazy_with_moves(uint64_t P, uint64_t O, int ply, uint64_t mP_known,
                                        int alpha, int beta, int /*margin*/,
                                        bool& out_lazy_hit) const noexcept {
        return evaluate_cascade_lazy(P, O, ply, mP_known, alpha, beta, 0, out_lazy_hit, nullptr);
    }

    EvalOutput evaluate_lazy(uint64_t P, uint64_t O, int ply,
                             int alpha, int beta, int /*margin*/,
                             bool& out_lazy_hit) const noexcept {
        return evaluate_cascade_lazy(P, O, ply, ~0ULL, alpha, beta, 0, out_lazy_hit, nullptr);
    }

    void prepare_d1_state(PreInvertedState& st) const noexcept {
#if defined(__ARM_NEON) || defined(__aarch64__)
        if (stm_ == 0) {
            const uint16_t* mp = tables().max_idx_arr.data();
            for (int k = 0; k < 7; ++k) {
                const int off = k * 8;
                vst1q_u16(st.base + off, vsubq_u16(vld1q_u16(mp + off), vld1q_u16(idx_ + off)));
            }
        } else {
            for (int k = 0; k < 7; ++k) {
                const int off = k * 8;
                vst1q_u16(st.base + off, vld1q_u16(idx_ + off));
            }
        }
#else
        if (stm_ == 0) {
            const auto& mp = tables().max_idx_arr;
            for (int p = 0; p < kNumPatterns; ++p) {
                st.base[p] = static_cast<uint16_t>(mp[p] - idx_[p]);
            }
            for (int p = kNumPatterns; p < kPaddedLanes; ++p) st.base[p] = 0u;
        } else {
            std::memcpy(st.base, idx_, sizeof(idx_));
        }
#endif
    }

    EvalOutput evaluate_d1_child(const PreInvertedState& st, int sq, uint64_t flipped,
                                 uint64_t cP, uint64_t cO, int child_ply,
                                 int alpha, int beta, int fg_mode,
                                 bool use_fg, uint64_t c_moves = ~0ULL,
                                 bool* out_lazy_hit = nullptr,
                                 uint8_t* out_gate_stage = nullptr,
                                 int empties_known = -1) const noexcept {
#if defined(__ARM_NEON) || defined(__aarch64__)
        uint16x8_t eff_v[7];
        compute_d1_eff_neon(st, sq, flipped, eff_v);
        if (use_fg && (beta == alpha + 1)) {
            bool hit = false;
            const EvalOutput eo = evaluate_cascade_eff_v_neon(
                cP, cO, child_ply, eff_v, c_moves, alpha, beta, fg_mode, true, hit, out_gate_stage,
                empties_known
            );
            if (out_lazy_hit) *out_lazy_hit = hit;
            return eo;
        }
        if (out_lazy_hit)   *out_lazy_hit   = false;
        if (out_gate_stage) *out_gate_stage = 3u;
        return evaluate_full_eff_v_neon(cP, cO, child_ply, eff_v, c_moves);
#else
        alignas(16) uint16_t eff_buf[kPaddedLanes]{};
        compute_d1_eff_scalar(st, sq, flipped, eff_buf);
        bool hit = false;
        const EvalOutput eo = evaluate_cascade_with_indices_scalar(
            cP, cO, child_ply, eff_buf, 0u, c_moves, alpha, beta, fg_mode,
            use_fg && (beta == alpha + 1), hit, out_gate_stage, empties_known
        );
        if (out_lazy_hit) *out_lazy_hit = hit;
        return eo;
#endif
    }

    // 7-Q zero-unmake pure linear 50-pattern delta MO (zero FM cross-term, zero vmob, zero get_moves).
    int16_t eval_mo_delta_neon(const PreInvertedState& st, int sq, uint64_t flipped,
                               int child_ply) const noexcept {
        const auto& tbl   = tables();
        const int stage   = stage_for_ply(child_ply);
        const auto& tab   = weights_->stages[static_cast<size_t>(stage)];
        const auto* s1b   = reinterpret_cast<const uint8_t*>(tab.s1);
        const auto* s2b   = reinterpret_cast<const uint8_t*>(tab.s2);
        const uint32_t* s1bo = tbl.s1_byte_off.data();
        const uint32_t* s2bo = tbl.s2_byte_off.data();

        int32_t lin_sum_q4 = tab.linear_bias;
#if defined(__ARM_NEON) || defined(__aarch64__)
        uint16x8_t eff_v[7];
        compute_d1_eff_neon(st, sq, flipped, eff_v);

        auto get_s1_half = [&](int blk4) -> uint16x4_t {
            const uint16x8_t v = eff_v[blk4 >> 1];
            return (blk4 & 1) ? vget_high_u16(v) : vget_low_u16(v);
        };
        const uint16x8_t s2_v[3] = {
            vextq_u16(eff_v[3], eff_v[4], 2), // lanes 26..33
            vextq_u16(eff_v[4], eff_v[5], 2), // lanes 34..41
            vextq_u16(eff_v[5], eff_v[6], 2)  // lanes 42..49
        };
        auto get_s2_half = [&](int s2_blk4) -> uint16x4_t {
            const uint16x8_t v = s2_v[s2_blk4 >> 1];
            return (s2_blk4 & 1) ? vget_high_u16(v) : vget_low_u16(v);
        };

        uint32_t bo_ring[3][4];
        auto prfm_s1 = [&](int blk4) {
            uint32_t* dst = bo_ring[blk4 % 3];
            calc_4_addrs_neon<4>(get_s1_half(blk4), s1bo + blk4 * 4, dst);
            __builtin_prefetch(s1b + dst[0], 0, 3);
            __builtin_prefetch(s1b + dst[1], 0, 3);
            if (blk4 < 6) {
                __builtin_prefetch(s1b + dst[2], 0, 3);
                __builtin_prefetch(s1b + dst[3], 0, 3);
            }
        };
        auto prfm_s2 = [&](int s2_blk4, int ring_slot) {
            uint32_t* dst = bo_ring[ring_slot];
            calc_4_addrs_neon<1>(get_s2_half(s2_blk4), s2bo + s2_blk4 * 4, dst);
            __builtin_prefetch(s2b + dst[0], 0, 3);
            __builtin_prefetch(s2b + dst[1], 0, 3);
            __builtin_prefetch(s2b + dst[2], 0, 3);
            __builtin_prefetch(s2b + dst[3], 0, 3);
        };

        prfm_s1(0);
        prfm_s1(1);
        for (int blk = 0; blk < 6; ++blk) {
            if (blk < 5) prfm_s1(blk + 2);
            const uint32_t* cur = bo_ring[blk % 3];
            lin_sum_q4 += static_cast<int32_t>(reinterpret_cast<const FmEntry16_EO12_Sigma*>(s1b + cur[0])->w_tilde);
            lin_sum_q4 += static_cast<int32_t>(reinterpret_cast<const FmEntry16_EO12_Sigma*>(s1b + cur[1])->w_tilde);
            lin_sum_q4 += static_cast<int32_t>(reinterpret_cast<const FmEntry16_EO12_Sigma*>(s1b + cur[2])->w_tilde);
            lin_sum_q4 += static_cast<int32_t>(reinterpret_cast<const FmEntry16_EO12_Sigma*>(s1b + cur[3])->w_tilde);
        }
        // S1 tail (blk == 6: 2 entries), prefetch S2 block 0 & 1 ahead
        prfm_s2(0, 1);
        {
            const uint32_t* cur = bo_ring[6 % 3];
            lin_sum_q4 += static_cast<int32_t>(reinterpret_cast<const FmEntry16_EO12_Sigma*>(s1b + cur[0])->w_tilde);
            lin_sum_q4 += static_cast<int32_t>(reinterpret_cast<const FmEntry16_EO12_Sigma*>(s1b + cur[1])->w_tilde);
        }
        prfm_s2(1, 2);
        for (int s2_blk = 0; s2_blk < 6; ++s2_blk) {
            if (s2_blk + 2 < 6) prfm_s2(s2_blk + 2, (s2_blk + 3) % 3);
            const uint32_t* cur = bo_ring[(s2_blk + 1) % 3];
            lin_sum_q4 += static_cast<int32_t>(*reinterpret_cast<const int16_t*>(s2b + cur[0]));
            lin_sum_q4 += static_cast<int32_t>(*reinterpret_cast<const int16_t*>(s2b + cur[1]));
            lin_sum_q4 += static_cast<int32_t>(*reinterpret_cast<const int16_t*>(s2b + cur[2]));
            lin_sum_q4 += static_cast<int32_t>(*reinterpret_cast<const int16_t*>(s2b + cur[3]));
        }
#else
        alignas(16) uint16_t eff_buf[kPaddedLanes]{};
        compute_d1_eff_scalar(st, sq, flipped, eff_buf);
        for (int p = 0; p < kNumS1Inst; ++p) {
            const uint32_t off = s1bo[p] + (static_cast<uint32_t>(eff_buf[p]) << 4);
            lin_sum_q4 += static_cast<int32_t>(reinterpret_cast<const FmEntry16_EO12_Sigma*>(s1b + off)->w_tilde);
        }
        for (int p = 0; p < kNumS2Inst; ++p) {
            const uint32_t off = s2bo[p] + (static_cast<uint32_t>(eff_buf[kNumS1Inst + p]) << 1);
            lin_sum_q4 += static_cast<int32_t>(*reinterpret_cast<const int16_t*>(s2b + off));
        }
#endif
        return clamp_score_i64(sym_div_pow2_64<4>(static_cast<int64_t>(lin_sum_q4)));
    }

    int16_t eval_linear64_delta_neon(const PreInvertedState& st, int sq, uint64_t flipped,
                                     int child_ply) const noexcept {
        return eval_mo_delta_neon(st, sq, flipped, child_ply);
    }

    EvalOutput evaluate_scalar_ref(uint64_t P, uint64_t O, int ply,
                                   uint64_t mP_known = ~0ULL) const noexcept {
        bool dummy_hit = false;
        return evaluate_cascade_with_indices_scalar(P, O, ply, idx_, stm_, mP_known,
                                                    -SCORE_MAX, SCORE_MAX, 0, false, dummy_hit, nullptr);
    }

    EvalOutput evaluate_stateless_scalar_ref(uint64_t P, uint64_t O, int ply,
                                             uint64_t mP_known = ~0ULL) const noexcept {
        alignas(16) uint16_t local_idx[kPaddedLanes]{};
        compute_indices_rel(P, O, local_idx);
        bool dummy_hit = false;
        return evaluate_cascade_with_indices_scalar(P, O, ply, local_idx, 0u, mP_known,
                                                    -SCORE_MAX, SCORE_MAX, 0, false, dummy_hit, nullptr);
    }

    EvalOutput evaluate_cascade_scalar_ref(uint64_t P, uint64_t O, int ply, uint64_t mP_known,
                                           int alpha, int beta, int fg_mode,
                                           bool& out_lazy_hit,
                                           uint8_t* out_gate_stage = nullptr) const noexcept {
        return evaluate_cascade_with_indices_scalar(P, O, ply, idx_, stm_, mP_known,
                                                    alpha, beta, fg_mode, (beta == alpha + 1),
                                                    out_lazy_hit, out_gate_stage);
    }

    const uint16_t* raw_indices() const noexcept { return idx_; }
    uint8_t stm() const noexcept { return stm_; }

    static constexpr int stage_for_ply(int ply) noexcept {
        const int p = (ply < 0) ? 0 : ((ply >= kNumPlies) ? (kNumPlies - 1) : ply);
        return static_cast<int>(PLY_TO_STAGE[static_cast<size_t>(p)]);
    }

    static void compute_indices_rel(uint64_t P, uint64_t O, uint16_t out_idx[kPaddedLanes]) noexcept {
        const auto& tbl = tables();
        uint8_t trit[64];
        for (int sq = 0; sq < 64; ++sq) {
            const uint64_t bit = 1ULL << sq;
            trit[sq] = (O & bit) ? 2u : ((P & bit) ? 0u : 1u);
        }
        for (int p = 0; p < kNumPatterns; ++p) {
            const auto& ps = tbl.pats[static_cast<size_t>(p)];
            uint32_t idx = 0;
            uint32_t mul = 1;
            for (int i = 0; i < ps.num_cells; ++i) {
                idx += static_cast<uint32_t>(trit[ps.cells[i]]) * mul;
                mul *= 3u;
            }
            out_idx[p] = static_cast<uint16_t>(idx);
        }
        for (int p = kNumPatterns; p < kPaddedLanes; ++p) {
            out_idx[p] = 0u;
        }
    }

private:
    static std::shared_ptr<const Weights> default_zero_weights() {
        static auto z = std::make_shared<const Weights>();
        return z;
    }

    static int32_t eval_vmob_q4(uint64_t P, uint64_t O, uint64_t mP_known,
                                const StageTable& tab) noexcept {
        constexpr uint64_t kCornerMask = 0x8100000000000081ULL;
        const uint64_t mP = (mP_known != ~0ULL) ? mP_known : bb::get_moves(P, O);
        const uint64_t mO = bb::get_moves(O, P);
        const uint64_t E  = ~(P | O);

#if defined(__ARM_NEON) || defined(__aarch64__)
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
        const uint64x2_t vPot    = vandq_u64(dilOP, vdupq_n_u64(E));
        const uint64x2_t vMoves  = {mP, mO};
        const uint64x2_t vCorn   = vandq_u64(vMoves, vdupq_n_u64(kCornerMask));
        auto pop2 = [](uint64x2_t v) noexcept -> uint64x2_t {
            const uint8x16_t c = vcntq_u8(vreinterpretq_u8_u64(v));
            return vpaddlq_u32(vpaddlq_u16(vpaddlq_u8(c)));
        };
        const uint64x2_t pMoves  = pop2(vMoves);
        const uint64x2_t pPotAdj = vaddq_u64(pop2(vPot), vshlq_n_u64(pop2(vCorn), 1));
        const uint32x4_t packed  = vminq_u32(
            vuzp1q_u32(vreinterpretq_u32_u64(pMoves), vreinterpretq_u32_u64(pPotAdj)),
            vdupq_n_u32(31u)
        );
        const uint64_t lo_pair = vgetq_lane_u64(vreinterpretq_u64_u32(packed), 0);
        const uint64_t hi_pair = vgetq_lane_u64(vreinterpretq_u64_u32(packed), 1);
        const int idx_mP = static_cast<int>(lo_pair & 0xFFFFFFFFULL);
        const int idx_mO = static_cast<int>(lo_pair >> 32);
        const int idx_pP = static_cast<int>(hi_pair & 0xFFFFFFFFULL);
        const int idx_pO = static_cast<int>(hi_pair >> 32);
#else
        const uint64_t potP = dilate8(O) & E;
        const uint64_t potO = dilate8(P) & E;
        const int idx_mP = std::min(bb::popcount(mP), 31);
        const int idx_mO = std::min(bb::popcount(mO), 31);
        const int idx_pP = std::min(bb::popcount(potP) + bb::popcount(mP & kCornerMask) * 2, 31);
        const int idx_pO = std::min(bb::popcount(potO) + bb::popcount(mO & kCornerMask) * 2, 31);
#endif

        return static_cast<int32_t>(tab.vmob_mob[idx_mP][idx_mO])
             + static_cast<int32_t>(tab.vmob_pot[idx_pP][idx_pO]);
    }

    void apply_move_scalar(int sign, int sq, uint64_t flipped) noexcept {
        const auto& tbl = tables();
        const uint8_t sc = tbl.sq_count[sq];
        const auto& su   = tbl.sq_updates[sq];
        for (uint8_t i = 0; i < sc; ++i) {
            idx_[su[i].pat_id] = static_cast<uint16_t>(
                static_cast<int>(idx_[su[i].pat_id]) + sign * static_cast<int>(su[i].pow3));
        }
        uint64_t f = flipped;
        while (f) {
            const int fsq = bb::ctz(f);
            f &= (f - 1);
            const uint8_t fc = tbl.sq_count[fsq];
            const auto& fu   = tbl.sq_updates[fsq];
            for (uint8_t i = 0; i < fc; ++i) {
                idx_[fu[i].pat_id] = static_cast<uint16_t>(
                    static_cast<int>(idx_[fu[i].pat_id]) + sign * 2 * static_cast<int>(fu[i].pow3));
            }
        }
    }

    static void compute_d1_eff_scalar(const PreInvertedState& st, int sq, uint64_t flipped,
                                      uint16_t eff_buf[kPaddedLanes]) noexcept {
        std::memcpy(eff_buf, st.base, sizeof(uint16_t) * kPaddedLanes);
        const auto& tbl = tables();
        const uint8_t sc = tbl.sq_count[sq];
        const auto& su   = tbl.sq_updates[sq];
        for (uint8_t i = 0; i < sc; ++i) {
            eff_buf[su[i].pat_id] = static_cast<uint16_t>(eff_buf[su[i].pat_id] + su[i].pow3);
        }
        uint64_t f = flipped;
        while (f) {
            const int fsq = bb::ctz(f);
            f &= (f - 1);
            const uint8_t fc = tbl.sq_count[fsq];
            const auto& fu   = tbl.sq_updates[fsq];
            for (uint8_t i = 0; i < fc; ++i) {
                eff_buf[fu[i].pat_id] = static_cast<uint16_t>(eff_buf[fu[i].pat_id] + 2u * fu[i].pow3);
            }
        }
    }

#if defined(__ARM_NEON) || defined(__aarch64__)
    template <bool Add>
    void apply_move_neon(int sq, uint64_t flipped) noexcept {
        const auto& dp3 = tables().delta_pow3;
        uint16x8_t f0 = vdupq_n_u16(0), f1 = vdupq_n_u16(0), f2 = vdupq_n_u16(0), f3 = vdupq_n_u16(0);
        uint16x8_t f4 = vdupq_n_u16(0), f5 = vdupq_n_u16(0), f6 = vdupq_n_u16(0);
        uint64_t f = flipped;
        while (f) {
            const int fsq = bb::ctz(f);
            f &= (f - 1);
            const uint16_t* fp = dp3[static_cast<size_t>(fsq)].data();
            f0 = vaddq_u16(f0, vld1q_u16(fp + 0));
            f1 = vaddq_u16(f1, vld1q_u16(fp + 8));
            f2 = vaddq_u16(f2, vld1q_u16(fp + 16));
            f3 = vaddq_u16(f3, vld1q_u16(fp + 24));
            f4 = vaddq_u16(f4, vld1q_u16(fp + 32));
            f5 = vaddq_u16(f5, vld1q_u16(fp + 40));
            f6 = vaddq_u16(f6, vld1q_u16(fp + 48));
        }

        const uint16_t* sp = dp3[static_cast<size_t>(sq)].data();
        const uint16x8_t d0 = vaddq_u16(vld1q_u16(sp + 0),  vshlq_n_u16(f0, 1));
        const uint16x8_t d1 = vaddq_u16(vld1q_u16(sp + 8),  vshlq_n_u16(f1, 1));
        const uint16x8_t d2 = vaddq_u16(vld1q_u16(sp + 16), vshlq_n_u16(f2, 1));
        const uint16x8_t d3 = vaddq_u16(vld1q_u16(sp + 24), vshlq_n_u16(f3, 1));
        const uint16x8_t d4 = vaddq_u16(vld1q_u16(sp + 32), vshlq_n_u16(f4, 1));
        const uint16x8_t d5 = vaddq_u16(vld1q_u16(sp + 40), vshlq_n_u16(f5, 1));
        const uint16x8_t d6 = vaddq_u16(vld1q_u16(sp + 48), vshlq_n_u16(f6, 1));

        uint16x8_t v0 = vld1q_u16(idx_ + 0),  v1 = vld1q_u16(idx_ + 8);
        uint16x8_t v2 = vld1q_u16(idx_ + 16), v3 = vld1q_u16(idx_ + 24);
        uint16x8_t v4 = vld1q_u16(idx_ + 32), v5 = vld1q_u16(idx_ + 40);
        uint16x8_t v6 = vld1q_u16(idx_ + 48);

        if constexpr (Add) {
            v0 = vaddq_u16(v0, d0); v1 = vaddq_u16(v1, d1);
            v2 = vaddq_u16(v2, d2); v3 = vaddq_u16(v3, d3);
            v4 = vaddq_u16(v4, d4); v5 = vaddq_u16(v5, d5);
            v6 = vaddq_u16(v6, d6);
        } else {
            v0 = vsubq_u16(v0, d0); v1 = vsubq_u16(v1, d1);
            v2 = vsubq_u16(v2, d2); v3 = vsubq_u16(v3, d3);
            v4 = vsubq_u16(v4, d4); v5 = vsubq_u16(v5, d5);
            v6 = vsubq_u16(v6, d6);
        }

        vst1q_u16(idx_ + 0,  v0); vst1q_u16(idx_ + 8,  v1);
        vst1q_u16(idx_ + 16, v2); vst1q_u16(idx_ + 24, v3);
        vst1q_u16(idx_ + 32, v4); vst1q_u16(idx_ + 40, v5);
        vst1q_u16(idx_ + 48, v6);
    }

    static inline void compute_d1_eff_neon(const PreInvertedState& st, int sq, uint64_t flipped,
                                           uint16x8_t eff_v[7]) noexcept {
        const auto& dp3 = tables().delta_pow3;
        uint16x8_t f0 = vdupq_n_u16(0), f1 = vdupq_n_u16(0), f2 = vdupq_n_u16(0), f3 = vdupq_n_u16(0);
        uint16x8_t f4 = vdupq_n_u16(0), f5 = vdupq_n_u16(0), f6 = vdupq_n_u16(0);
        uint64_t f = flipped;
        while (f) {
            const int fsq = bb::ctz(f);
            f &= (f - 1);
            const uint16_t* fp = dp3[static_cast<size_t>(fsq)].data();
            f0 = vaddq_u16(f0, vld1q_u16(fp + 0));
            f1 = vaddq_u16(f1, vld1q_u16(fp + 8));
            f2 = vaddq_u16(f2, vld1q_u16(fp + 16));
            f3 = vaddq_u16(f3, vld1q_u16(fp + 24));
            f4 = vaddq_u16(f4, vld1q_u16(fp + 32));
            f5 = vaddq_u16(f5, vld1q_u16(fp + 40));
            f6 = vaddq_u16(f6, vld1q_u16(fp + 48));
        }
        const uint16_t* sp = dp3[static_cast<size_t>(sq)].data();
        eff_v[0] = vaddq_u16(vld1q_u16(st.base + 0),  vaddq_u16(vld1q_u16(sp + 0),  vshlq_n_u16(f0, 1)));
        eff_v[1] = vaddq_u16(vld1q_u16(st.base + 8),  vaddq_u16(vld1q_u16(sp + 8),  vshlq_n_u16(f1, 1)));
        eff_v[2] = vaddq_u16(vld1q_u16(st.base + 16), vaddq_u16(vld1q_u16(sp + 16), vshlq_n_u16(f2, 1)));
        eff_v[3] = vaddq_u16(vld1q_u16(st.base + 24), vaddq_u16(vld1q_u16(sp + 24), vshlq_n_u16(f3, 1)));
        eff_v[4] = vaddq_u16(vld1q_u16(st.base + 32), vaddq_u16(vld1q_u16(sp + 32), vshlq_n_u16(f4, 1)));
        eff_v[5] = vaddq_u16(vld1q_u16(st.base + 40), vaddq_u16(vld1q_u16(sp + 40), vshlq_n_u16(f5, 1)));
        eff_v[6] = vaddq_u16(vld1q_u16(st.base + 48), vaddq_u16(vld1q_u16(sp + 48), vshlq_n_u16(f6, 1)));
    }

    template <int Shift>
    static inline void calc_4_addrs_neon(uint16x4_t idx4, const uint32_t* byte_off_ptr,
                                         uint32_t out_off[4]) noexcept {
        const uint32x4_t bo    = vaddq_u32(vshll_n_u16(idx4, Shift), vld1q_u32(byte_off_ptr));
        const uint64x2_t pairs = vreinterpretq_u64_u32(bo);
        const uint64_t   p0    = vgetq_lane_u64(pairs, 0);
        const uint64_t   p1    = vgetq_lane_u64(pairs, 1);
        out_off[0] = static_cast<uint32_t>(p0);
        out_off[1] = static_cast<uint32_t>(p0 >> 32);
        out_off[2] = static_cast<uint32_t>(p1);
        out_off[3] = static_cast<uint32_t>(p1 >> 32);
    }

    static inline void eval_stage1_neon(const StageTable& tab, const uint16x8_t eff_v[7],
                                        int64_t& out_y_s1_q4, uint16_t& out_sigma_q) noexcept {
        const auto& tbl      = tables();
        const auto* s1base   = reinterpret_cast<const uint8_t*>(tab.s1);
        const uint32_t* s1bo = tbl.s1_byte_off.data();

        auto get_s1_half = [&](int blk4) -> uint16x4_t {
            const uint16x8_t v = eff_v[blk4 >> 1];
            return (blk4 & 1) ? vget_high_u16(v) : vget_low_u16(v);
        };

        uint32_t bo_ring[3][4];
        auto prfm_s1 = [&](int blk4) {
            uint32_t* dst = bo_ring[blk4 % 3];
            calc_4_addrs_neon<4>(get_s1_half(blk4), s1bo + blk4 * 4, dst);
            __builtin_prefetch(s1base + dst[0], 0, 3);
            __builtin_prefetch(s1base + dst[1], 0, 3);
            if (blk4 < 6) {
                __builtin_prefetch(s1base + dst[2], 0, 3);
                __builtin_prefetch(s1base + dst[3], 0, 3);
            }
        };

        prfm_s1(0);
        prfm_s1(1);

        int32x4_t  acc_w  = vdupq_n_s32(0);
        uint32x4_t acc_v  = vdupq_n_u32(0);
        int16x8_t  acc_lo = vdupq_n_s16(0);
        int16x8_t  acc_hi = vdupq_n_s16(0);

        auto accum_entry = [&](uint32_t off) noexcept {
            const int8x16_t raw = vld1q_s8(reinterpret_cast<const int8_t*>(s1base + off));
            acc_w  = vaddw_s16(acc_w, vget_low_s16(vreinterpretq_s16_s8(raw)));
            acc_v  = vaddw_u16(acc_v, vget_low_u16(vreinterpretq_u16_s8(raw)));
            acc_lo = vaddw_s8(acc_lo, vget_low_s8(raw));
            acc_hi = vaddw_s8(acc_hi, vget_high_s8(raw));
        };

        for (int blk = 0; blk < 6; ++blk) {
            if (blk < 5) prfm_s1(blk + 2);
            const uint32_t* cur = bo_ring[blk % 3];
            accum_entry(cur[0]);
            accum_entry(cur[1]);
            accum_entry(cur[2]);
            accum_entry(cur[3]);
        }
        {
            const uint32_t* cur = bo_ring[6 % 3];
            accum_entry(cur[0]);
            accum_entry(cur[1]);
        }

        const int32_t  lin_sum_q4 = tab.linear_bias + vgetq_lane_s32(acc_w, 0);
        const uint32_t var_sum    = vgetq_lane_u32(acc_v, 1);

        const int16x8_t vec_e = vextq_s16(acc_lo, acc_hi, 4);
        const int16x8_t vec_o = vextq_s16(acc_hi, vdupq_n_s16(0), 2);
        int32x4_t prod        = vmull_s16(vget_low_s16(vec_e), vget_low_s16(vec_o));
        prod                  = vmlal_high_s16(prod, vec_e, vec_o);
        const int32_t fm_dot  = vaddvq_s32(prod);

        const int64_t fm_q4   = sym_div_pow2_64<12>(static_cast<int64_t>(fm_dot) * static_cast<int64_t>(tab.fm_scale));
        out_y_s1_q4           = static_cast<int64_t>(lin_sum_q4) + fm_q4;
        out_sigma_q           = eofm_sqrt_lut()[std::min<uint32_t>(var_sum >> 8, 255u)];
    }

    static inline int32_t eval_stage2_neon(const StageTable& tab, const uint16x8_t eff_v[7]) noexcept {
        const auto& tbl      = tables();
        const auto* s2base   = reinterpret_cast<const uint8_t*>(tab.s2);
        const uint32_t* s2bo = tbl.s2_byte_off.data();

        const uint16x8_t s2_v[3] = {
            vextq_u16(eff_v[3], eff_v[4], 2), // lanes 26..33
            vextq_u16(eff_v[4], eff_v[5], 2), // lanes 34..41
            vextq_u16(eff_v[5], eff_v[6], 2)  // lanes 42..49
        };
        auto get_s2_half = [&](int s2_blk4) -> uint16x4_t {
            const uint16x8_t v = s2_v[s2_blk4 >> 1];
            return (s2_blk4 & 1) ? vget_high_u16(v) : vget_low_u16(v);
        };

        uint32_t bo_ring[3][4];
        auto prfm_s2 = [&](int s2_blk4) {
            uint32_t* dst = bo_ring[s2_blk4 % 3];
            calc_4_addrs_neon<1>(get_s2_half(s2_blk4), s2bo + s2_blk4 * 4, dst);
            __builtin_prefetch(s2base + dst[0], 0, 3);
            __builtin_prefetch(s2base + dst[1], 0, 3);
            __builtin_prefetch(s2base + dst[2], 0, 3);
            __builtin_prefetch(s2base + dst[3], 0, 3);
        };

        prfm_s2(0);
        prfm_s2(1);

        int32_t s2_sum_q4 = 0;
        for (int s2_blk = 0; s2_blk < 6; ++s2_blk) {
            if (s2_blk + 2 < 6) prfm_s2(s2_blk + 2);
            const uint32_t* cur = bo_ring[s2_blk % 3];
            s2_sum_q4 += static_cast<int32_t>(*reinterpret_cast<const int16_t*>(s2base + cur[0]));
            s2_sum_q4 += static_cast<int32_t>(*reinterpret_cast<const int16_t*>(s2base + cur[1]));
            s2_sum_q4 += static_cast<int32_t>(*reinterpret_cast<const int16_t*>(s2base + cur[2]));
            s2_sum_q4 += static_cast<int32_t>(*reinterpret_cast<const int16_t*>(s2base + cur[3]));
        }
        return s2_sum_q4;
    }

    EvalOutput evaluate_full_eff_v_neon(uint64_t P, uint64_t O, int ply,
                                        const uint16x8_t eff_v[7],
                                        uint64_t mP_known) const noexcept {
        const auto& tbl      = tables();
        const int stage      = stage_for_ply(ply);
        const auto& tab      = weights_->stages[static_cast<size_t>(stage)];
        const auto* s1base   = reinterpret_cast<const uint8_t*>(tab.s1);
        const auto* s2base   = reinterpret_cast<const uint8_t*>(tab.s2);
        const uint32_t* s1bo = tbl.s1_byte_off.data();
        const uint32_t* s2bo = tbl.s2_byte_off.data();

        auto get_s1_half = [&](int blk4) -> uint16x4_t {
            const uint16x8_t v = eff_v[blk4 >> 1];
            return (blk4 & 1) ? vget_high_u16(v) : vget_low_u16(v);
        };
        const uint16x8_t s2_v[3] = {
            vextq_u16(eff_v[3], eff_v[4], 2),
            vextq_u16(eff_v[4], eff_v[5], 2),
            vextq_u16(eff_v[5], eff_v[6], 2)
        };
        auto get_s2_half = [&](int s2_blk4) -> uint16x4_t {
            const uint16x8_t v = s2_v[s2_blk4 >> 1];
            return (s2_blk4 & 1) ? vget_high_u16(v) : vget_low_u16(v);
        };

        uint32_t bo_ring[3][4];
        auto prfm_s1 = [&](int blk4) {
            uint32_t* dst = bo_ring[blk4 % 3];
            calc_4_addrs_neon<4>(get_s1_half(blk4), s1bo + blk4 * 4, dst);
            __builtin_prefetch(s1base + dst[0], 0, 3);
            __builtin_prefetch(s1base + dst[1], 0, 3);
            if (blk4 < 6) {
                __builtin_prefetch(s1base + dst[2], 0, 3);
                __builtin_prefetch(s1base + dst[3], 0, 3);
            }
        };
        auto prfm_s2 = [&](int s2_blk4) {
            uint32_t* dst = bo_ring[(s2_blk4 + 7) % 3];
            calc_4_addrs_neon<1>(get_s2_half(s2_blk4), s2bo + s2_blk4 * 4, dst);
            __builtin_prefetch(s2base + dst[0], 0, 3);
            __builtin_prefetch(s2base + dst[1], 0, 3);
            __builtin_prefetch(s2base + dst[2], 0, 3);
            __builtin_prefetch(s2base + dst[3], 0, 3);
        };

        prfm_s1(0);
        prfm_s1(1);

        int32x4_t  acc_w  = vdupq_n_s32(0);
        uint32x4_t acc_v  = vdupq_n_u32(0);
        int16x8_t  acc_lo = vdupq_n_s16(0);
        int16x8_t  acc_hi = vdupq_n_s16(0);

        auto accum_entry = [&](uint32_t off) noexcept {
            const int8x16_t raw = vld1q_s8(reinterpret_cast<const int8_t*>(s1base + off));
            acc_w  = vaddw_s16(acc_w, vget_low_s16(vreinterpretq_s16_s8(raw)));
            acc_v  = vaddw_u16(acc_v, vget_low_u16(vreinterpretq_u16_s8(raw)));
            acc_lo = vaddw_s8(acc_lo, vget_low_s8(raw));
            acc_hi = vaddw_s8(acc_hi, vget_high_s8(raw));
        };

        for (int blk = 0; blk < 6; ++blk) {
            if (blk + 2 <= 6) prfm_s1(blk + 2);
            else              prfm_s2(blk + 2 - 7); // blk == 5 -> s2_blk 0
            const uint32_t* cur = bo_ring[blk % 3];
            accum_entry(cur[0]);
            accum_entry(cur[1]);
            accum_entry(cur[2]);
            accum_entry(cur[3]);
        }
        prfm_s2(1);
        {
            const uint32_t* cur = bo_ring[6 % 3];
            accum_entry(cur[0]);
            accum_entry(cur[1]);
        }

        const int32_t  lin_sum_q4 = tab.linear_bias + vgetq_lane_s32(acc_w, 0);
        const uint32_t var_sum    = vgetq_lane_u32(acc_v, 1);

        const int16x8_t vec_e = vextq_s16(acc_lo, acc_hi, 4);
        const int16x8_t vec_o = vextq_s16(acc_hi, vdupq_n_s16(0), 2);
        int32x4_t prod        = vmull_s16(vget_low_s16(vec_e), vget_low_s16(vec_o));
        prod                  = vmlal_high_s16(prod, vec_e, vec_o);
        const int32_t fm_dot  = vaddvq_s32(prod);

        const int64_t fm_q4     = sym_div_pow2_64<12>(static_cast<int64_t>(fm_dot) * static_cast<int64_t>(tab.fm_scale));
        const int64_t y_s1_q4   = static_cast<int64_t>(lin_sum_q4) + fm_q4;
        const uint16_t sigma_q  = eofm_sqrt_lut()[std::min<uint32_t>(var_sum >> 8, 255u)];

        int32_t s2_sum_q4 = 0;
        for (int s2_blk = 0; s2_blk < 6; ++s2_blk) {
            if (s2_blk + 2 < 6) prfm_s2(s2_blk + 2);
            const uint32_t* cur = bo_ring[(s2_blk + 7) % 3];
            s2_sum_q4 += static_cast<int32_t>(*reinterpret_cast<const int16_t*>(s2base + cur[0]));
            s2_sum_q4 += static_cast<int32_t>(*reinterpret_cast<const int16_t*>(s2base + cur[1]));
            s2_sum_q4 += static_cast<int32_t>(*reinterpret_cast<const int16_t*>(s2base + cur[2]));
            s2_sum_q4 += static_cast<int32_t>(*reinterpret_cast<const int16_t*>(s2base + cur[3]));
        }

        const int64_t y_full_q4 = y_s1_q4 + static_cast<int64_t>(eval_vmob_q4(P, O, mP_known, tab))
                                + static_cast<int64_t>(s2_sum_q4);
        return EvalOutput{clamp_score_i64(sym_div_pow2_64<4>(y_full_q4)), sigma_q};
    }

    EvalOutput evaluate_cascade_eff_v_neon(uint64_t P, uint64_t O, int ply,
                                           const uint16x8_t eff_v[7],
                                           uint64_t mP_known,
                                           int alpha, int beta, int fg_mode, bool use_fg,
                                           bool& out_lazy_hit,
                                           uint8_t* out_gate_stage,
                                           int empties_known = -1) const noexcept {
        const int stage   = stage_for_ply(ply);
        const auto& tab   = weights_->stages[static_cast<size_t>(stage)];
        const int empties = (empties_known >= 0) ? empties_known : (64 - bb::popcount(P | O));

        if (!use_fg || (beta != alpha + 1) || (empties <= 20)) {
            out_lazy_hit = false;
            if (out_gate_stage) *out_gate_stage = 3u;
            return evaluate_full_eff_v_neon(P, O, ply, eff_v, mP_known);
        }

        int64_t  y_s1_q4 = 0;
        uint16_t sigma_q = 0;
        eval_stage1_neon(tab, eff_v, y_s1_q4, sigma_q);

        const auto& gp = fg_params_.params[static_cast<size_t>(stage)][static_cast<size_t>(fg_mode & 1)];

        // Gate 1: Stage-1 EO-FM only (bypassed above at empties <= 20; strengthened safety ramp at <= 24 / <= 28)
        {
            int m1 = ((static_cast<int>(gp.c1_q8) * static_cast<int>(sigma_q)) >> 8) + static_cast<int>(gp.b1);
            if (empties <= 24) {
                m1 += (29 - empties) * 96;
            } else if (empties <= 28) {
                m1 += (29 - empties) * 64;
            }
            const int y_s1 = clamp_score_i64(sym_div_pow2_64<4>(y_s1_q4));
            if (y_s1 + m1 <= alpha) {
                out_lazy_hit = true;
                if (out_gate_stage) *out_gate_stage = 1u;
                return EvalOutput{static_cast<int16_t>(std::clamp(alpha, -SCORE_MAX, SCORE_MAX)), sigma_q};
            }
            if (y_s1 - m1 >= beta) {
                out_lazy_hit = true;
                if (out_gate_stage) *out_gate_stage = 1u;
                return EvalOutput{static_cast<int16_t>(std::clamp(beta, -SCORE_MAX, SCORE_MAX)), sigma_q};
            }
        }

        // Gate 2: Stage-1 + lightweight Virtual Mobility
        const int64_t y_g2_q4 = y_s1_q4 + static_cast<int64_t>(eval_vmob_q4(P, O, mP_known, tab));
        {
            int m2 = ((static_cast<int>(gp.c2_q8) * static_cast<int>(sigma_q)) >> 8) + static_cast<int>(gp.b2);
            if (empties <= 24) {
                m2 += (29 - empties) * 48;
            } else if (empties <= 28) {
                m2 += (29 - empties) * 32;
            }
            const int y_g2 = clamp_score_i64(sym_div_pow2_64<4>(y_g2_q4));
            if (y_g2 + m2 <= alpha) {
                out_lazy_hit = true;
                if (out_gate_stage) *out_gate_stage = 2u;
                return EvalOutput{static_cast<int16_t>(std::clamp(alpha, -SCORE_MAX, SCORE_MAX)), sigma_q};
            }
            if (y_g2 - m2 >= beta) {
                out_lazy_hit = true;
                if (out_gate_stage) *out_gate_stage = 2u;
                return EvalOutput{static_cast<int16_t>(std::clamp(beta, -SCORE_MAX, SCORE_MAX)), sigma_q};
            }
        }

        // Stage 3: Full (+ Rest-24)
        const int32_t s2_q4     = eval_stage2_neon(tab, eff_v);
        const int64_t y_full_q4 = y_g2_q4 + static_cast<int64_t>(s2_q4);
        out_lazy_hit = false;
        if (out_gate_stage) *out_gate_stage = 3u;
        return EvalOutput{clamp_score_i64(sym_div_pow2_64<4>(y_full_q4)), sigma_q};
    }

    static inline void load_eff_v(const uint16_t pat_idx[kPaddedLanes], uint8_t stm,
                                  uint16x8_t eff_v[7]) noexcept {
        if (stm) {
            const uint16_t* mp = tables().max_idx_arr.data();
            for (int k = 0; k < 7; ++k) {
                const int off = k * 8;
                eff_v[k] = vsubq_u16(vld1q_u16(mp + off), vld1q_u16(pat_idx + off));
            }
        } else {
            for (int k = 0; k < 7; ++k) {
                eff_v[k] = vld1q_u16(pat_idx + k * 8);
            }
        }
    }

    inline void eval_components_eff_v_neon(uint64_t P, uint64_t O, int ply,
                                           const uint16x8_t eff_v[7], uint64_t mP_known,
                                           int16_t& out_y_s1, int16_t& out_y_g2,
                                           int16_t& out_y_full, uint16_t& out_sigma_q) const noexcept {
        const int stage = stage_for_ply(ply);
        const auto& tab = weights_->stages[static_cast<size_t>(stage)];
        int64_t y_s1_q4 = 0;
        eval_stage1_neon(tab, eff_v, y_s1_q4, out_sigma_q);
        const int64_t y_g2_q4 = y_s1_q4 + static_cast<int64_t>(eval_vmob_q4(P, O, mP_known, tab));
        const int64_t y_full_q4 = y_g2_q4 + static_cast<int64_t>(eval_stage2_neon(tab, eff_v));
        out_y_s1   = clamp_score_i64(sym_div_pow2_64<4>(y_s1_q4));
        out_y_g2   = clamp_score_i64(sym_div_pow2_64<4>(y_g2_q4));
        out_y_full = clamp_score_i64(sym_div_pow2_64<4>(y_full_q4));
    }
#endif

    static inline void eval_stage1_scalar(const StageTable& tab,
                                          const uint16_t pat_idx[kPaddedLanes],
                                          uint8_t stm,
                                          int64_t& out_y_s1_q4,
                                          uint16_t& out_sigma_q) noexcept {
        const auto& tbl = tables();
        int32_t  lin_sum_q4 = tab.linear_bias;
        uint32_t var_sum    = 0;
        int32_t  acc_e[6]{};
        int32_t  acc_o[6]{};
        for (int p = 0; p < kNumS1Inst; ++p) {
            const auto& ps   = tbl.pats[static_cast<size_t>(p)];
            const uint32_t i = stm ? (ps.max_idx - pat_idx[p]) : pat_idx[p];
            const FmEntry16_EO12_Sigma& e = tab.s1[ps.table_offset + i];
            lin_sum_q4 += static_cast<int32_t>(e.w_tilde);
            var_sum    += static_cast<uint32_t>(e.var);
            for (int d = 0; d < 6; ++d) {
                acc_e[d] += static_cast<int32_t>(e.e[d]);
                acc_o[d] += static_cast<int32_t>(e.o[d]);
            }
        }
        int32_t fm_dot = 0;
        for (int d = 0; d < 6; ++d) fm_dot += acc_e[d] * acc_o[d];
        const int64_t fm_q4 = sym_div_pow2_64<12>(static_cast<int64_t>(fm_dot) * static_cast<int64_t>(tab.fm_scale));
        out_y_s1_q4         = static_cast<int64_t>(lin_sum_q4) + fm_q4;
        out_sigma_q         = eofm_sqrt_lut()[std::min<uint32_t>(var_sum >> 8, 255u)];
    }

    inline void eval_components_scalar(uint64_t P, uint64_t O, int ply,
                                       const uint16_t pat_idx[kPaddedLanes],
                                       uint8_t stm, uint64_t mP_known,
                                       int16_t& out_y_s1, int16_t& out_y_g2,
                                       int16_t& out_y_full, uint16_t& out_sigma_q) const noexcept {
        const auto& tbl = tables();
        const int stage = stage_for_ply(ply);
        const auto& tab = weights_->stages[static_cast<size_t>(stage)];
        int64_t y_s1_q4 = 0;
        eval_stage1_scalar(tab, pat_idx, stm, y_s1_q4, out_sigma_q);
        const int64_t y_g2_q4 = y_s1_q4 + static_cast<int64_t>(eval_vmob_q4(P, O, mP_known, tab));
        int32_t s2_sum_q4 = 0;
        for (int p = kNumS1Inst; p < kNumPatterns; ++p) {
            const auto& ps   = tbl.pats[static_cast<size_t>(p)];
            const uint32_t i = stm ? (ps.max_idx - pat_idx[p]) : pat_idx[p];
            s2_sum_q4 += static_cast<int32_t>(tab.s2[ps.table_offset + i]);
        }
        const int64_t y_full_q4 = y_g2_q4 + static_cast<int64_t>(s2_sum_q4);
        out_y_s1   = clamp_score_i64(sym_div_pow2_64<4>(y_s1_q4));
        out_y_g2   = clamp_score_i64(sym_div_pow2_64<4>(y_g2_q4));
        out_y_full = clamp_score_i64(sym_div_pow2_64<4>(y_full_q4));
    }

    EvalOutput evaluate_with_indices_neon(uint64_t P, uint64_t O, int ply,
                                          const uint16_t pat_idx[kPaddedLanes],
                                          uint8_t stm, uint64_t mP_known) const noexcept {
#if defined(__ARM_NEON) || defined(__aarch64__)
        uint16x8_t eff_v[7];
        load_eff_v(pat_idx, stm, eff_v);
        return evaluate_full_eff_v_neon(P, O, ply, eff_v, mP_known);
#else
        bool dummy_hit = false;
        return evaluate_cascade_with_indices_scalar(P, O, ply, pat_idx, stm, mP_known,
                                                    -SCORE_MAX, SCORE_MAX, 0, false, dummy_hit, nullptr);
#endif
    }

    EvalOutput evaluate_cascade_with_indices_neon(uint64_t P, uint64_t O, int ply,
                                                  const uint16_t pat_idx[kPaddedLanes],
                                                  uint8_t stm, uint64_t mP_known,
                                                  int alpha, int beta, int fg_mode, bool use_fg,
                                                  bool& out_lazy_hit,
                                                  uint8_t* out_gate_stage,
                                                  int empties_known = -1) const noexcept {
#if defined(__ARM_NEON) || defined(__aarch64__)
        uint16x8_t eff_v[7];
        load_eff_v(pat_idx, stm, eff_v);
        return evaluate_cascade_eff_v_neon(P, O, ply, eff_v, mP_known,
                                           alpha, beta, fg_mode, use_fg,
                                           out_lazy_hit, out_gate_stage,
                                           empties_known);
#else
        return evaluate_cascade_with_indices_scalar(P, O, ply, pat_idx, stm, mP_known,
                                                    alpha, beta, fg_mode, use_fg,
                                                    out_lazy_hit, out_gate_stage,
                                                    empties_known);
#endif
    }

    EvalOutput evaluate_cascade_with_indices_scalar(uint64_t P, uint64_t O, int ply,
                                                    const uint16_t pat_idx[kPaddedLanes],
                                                    uint8_t stm, uint64_t mP_known,
                                                    int alpha, int beta, int fg_mode, bool use_fg,
                                                    bool& out_lazy_hit,
                                                    uint8_t* out_gate_stage,
                                                    int empties_known = -1) const noexcept {
        const auto& tbl = tables();
        const int stage = stage_for_ply(ply);
        const auto& tab = weights_->stages[static_cast<size_t>(stage)];

        uint32_t eff_idx[kNumPatterns];
        for (int p = 0; p < kNumPatterns; ++p) {
            const auto& ps   = tbl.pats[static_cast<size_t>(p)];
            const uint32_t i = stm ? (ps.max_idx - pat_idx[p]) : pat_idx[p];
            eff_idx[p] = ps.table_offset + i;
        }

        int32_t  lin_sum_q4 = tab.linear_bias;
        uint32_t var_sum    = 0;
        int32_t  acc_e[6]{};
        int32_t  acc_o[6]{};

        for (int p = 0; p < kNumS1Inst; ++p) {
            const FmEntry16_EO12_Sigma& e = tab.s1[eff_idx[p]];
            lin_sum_q4 += static_cast<int32_t>(e.w_tilde);
            var_sum    += static_cast<uint32_t>(e.var);
            for (int d = 0; d < 6; ++d) {
                acc_e[d] += static_cast<int32_t>(e.e[d]);
                acc_o[d] += static_cast<int32_t>(e.o[d]);
            }
        }

        int32_t fm_dot = 0;
        for (int d = 0; d < 6; ++d) {
            fm_dot += acc_e[d] * acc_o[d];
        }
        const int64_t fm_q4   = sym_div_pow2_64<12>(static_cast<int64_t>(fm_dot) * static_cast<int64_t>(tab.fm_scale));
        const int64_t y_s1_q4 = static_cast<int64_t>(lin_sum_q4) + fm_q4;
        const uint16_t sigma_q = eofm_sqrt_lut()[std::min<uint32_t>(var_sum >> 8, 255u)];

        const int empties      = (empties_known >= 0) ? empties_known : (64 - bb::popcount(P | O));
        const bool gate_active = use_fg && (beta == alpha + 1) && (empties > 20);
        const auto& gp         = fg_params_.params[static_cast<size_t>(stage)][static_cast<size_t>(fg_mode & 1)];

        if (gate_active) {
            int m1 = ((static_cast<int>(gp.c1_q8) * static_cast<int>(sigma_q)) >> 8) + static_cast<int>(gp.b1);
            if (empties <= 24) {
                m1 += (29 - empties) * 96;
            } else if (empties <= 28) {
                m1 += (29 - empties) * 64;
            }
            const int y_s1 = clamp_score_i64(sym_div_pow2_64<4>(y_s1_q4));
            if (y_s1 + m1 <= alpha) {
                out_lazy_hit = true;
                if (out_gate_stage) *out_gate_stage = 1u;
                return EvalOutput{static_cast<int16_t>(std::clamp(alpha, -SCORE_MAX, SCORE_MAX)), sigma_q};
            }
            if (y_s1 - m1 >= beta) {
                out_lazy_hit = true;
                if (out_gate_stage) *out_gate_stage = 1u;
                return EvalOutput{static_cast<int16_t>(std::clamp(beta, -SCORE_MAX, SCORE_MAX)), sigma_q};
            }
        }

        const int64_t y_g2_q4 = y_s1_q4 + static_cast<int64_t>(eval_vmob_q4(P, O, mP_known, tab));
        if (gate_active) {
            int m2 = ((static_cast<int>(gp.c2_q8) * static_cast<int>(sigma_q)) >> 8) + static_cast<int>(gp.b2);
            if (empties <= 24) {
                m2 += (29 - empties) * 48;
            } else if (empties <= 28) {
                m2 += (29 - empties) * 32;
            }
            const int y_g2 = clamp_score_i64(sym_div_pow2_64<4>(y_g2_q4));
            if (y_g2 + m2 <= alpha) {
                out_lazy_hit = true;
                if (out_gate_stage) *out_gate_stage = 2u;
                return EvalOutput{static_cast<int16_t>(std::clamp(alpha, -SCORE_MAX, SCORE_MAX)), sigma_q};
            }
            if (y_g2 - m2 >= beta) {
                out_lazy_hit = true;
                if (out_gate_stage) *out_gate_stage = 2u;
                return EvalOutput{static_cast<int16_t>(std::clamp(beta, -SCORE_MAX, SCORE_MAX)), sigma_q};
            }
        }

        int32_t s2_sum_q4 = 0;
        for (int p = kNumS1Inst; p < kNumPatterns; ++p) {
            s2_sum_q4 += static_cast<int32_t>(tab.s2[eff_idx[p]]);
        }
        const int64_t y_full_q4 = y_g2_q4 + static_cast<int64_t>(s2_sum_q4);
        out_lazy_hit = false;
        if (out_gate_stage) *out_gate_stage = 3u;
        return EvalOutput{clamp_score_i64(sym_div_pow2_64<4>(y_full_q4)), sigma_q};
    }

    static PatternTables build_tables() {
        struct BaseDef {
            uint8_t num_cells;
            uint8_t stage_group; // 0 = Stage-1 (EO-FM), 1 = Stage-2 (Rest)
            uint8_t cells[10];
        };
        auto c = [](int r, int col) constexpr -> uint8_t {
            return static_cast<uint8_t>(r * 8 + col);
        };
        const std::array<BaseDef, kNumTypes> bases = {{
            // Stage-1 EO-FM (7 types, 26 instances, 164,025 states)
            {10, 0, {c(0,0),c(0,1),c(0,2),c(0,3),c(0,4),c(0,5),c(0,6),c(0,7),c(1,1),c(1,6)}}, // Edge+2X   (4 x 59,049)
            {10, 0, {c(0,0),c(0,1),c(0,2),c(0,3),c(0,4),c(0,5),c(0,6),c(0,7),c(1,2),c(1,5)}}, // Edge+2C   (4 x 59,049)
            { 9, 0, {c(0,0),c(0,1),c(0,2),c(1,0),c(1,1),c(1,2),c(2,0),c(2,1),c(2,2),0}},      // Corner3x3 (4 x 19,683)
            { 8, 0, {c(0,0),c(1,1),c(2,2),c(3,3),c(4,4),c(5,5),c(6,6),c(7,7),0,0}},           // Diag8     (2 x 6,561)
            { 8, 0, {c(1,0),c(1,1),c(1,2),c(1,3),c(1,4),c(1,5),c(1,6),c(1,7),0,0}},           // Line2     (4 x 6,561)
            { 8, 0, {c(2,0),c(2,1),c(2,2),c(2,3),c(2,4),c(2,5),c(2,6),c(2,7),0,0}},           // Line3     (4 x 6,561)
            { 8, 0, {c(3,0),c(3,1),c(3,2),c(3,3),c(3,4),c(3,5),c(3,6),c(3,7),0,0}},           // Line4     (4 x 6,561)
            // Stage-2 Rest (5 types, 24 instances, 180,063 states)
            {10, 1, {c(0,0),c(0,1),c(0,2),c(0,3),c(0,4),c(1,0),c(1,1),c(1,2),c(1,3),c(1,4)}}, // Corner2x5      (8 x 59,049)
            {10, 1, {c(0,0),c(0,1),c(0,2),c(1,0),c(1,1),c(1,2),c(2,0),c(2,1),c(2,2),c(3,3)}}, // Corner3x3+Diag (4 x 59,049)
            {10, 1, {c(0,0),c(0,1),c(0,2),c(0,3),c(1,0),c(1,1),c(1,2),c(2,0),c(2,1),c(3,0)}}, // Corner10_tri   (4 x 59,049)
            { 7, 1, {c(0,1),c(1,2),c(2,3),c(3,4),c(4,5),c(5,6),c(6,7),0,0,0}},                // Diag7          (4 x 2,187)
            { 6, 1, {c(0,2),c(1,3),c(2,4),c(3,5),c(4,6),c(5,7),0,0,0,0}}                      // Diag6          (4 x 729)
        }};

        uint32_t pow3_arr[11];
        pow3_arr[0] = 1;
        for (int i = 1; i <= 10; ++i) pow3_arr[i] = pow3_arr[i - 1] * 3u;

        PatternTables tbl{};
        int pat_idx    = 0;
        uint32_t off_1 = 0;
        uint32_t off_2 = 0;

        for (int tid = 0; tid < kNumTypes; ++tid) {
            const auto& bd    = bases[static_cast<size_t>(tid)];
            const int k       = bd.num_cells;
            const uint32_t sc = pow3_arr[k];
            const uint32_t toff = (bd.stage_group == 0) ? off_1 : off_2;

            auto& tinfo = tbl.types[static_cast<size_t>(tid)];
            tinfo.num_cells    = bd.num_cells;
            tinfo.stage_group  = bd.stage_group;
            tinfo.state_count  = sc;
            tinfo.table_offset = toff;

            uint64_t base_mask = 0ULL;
            for (int i = 0; i < k; ++i) base_mask |= (1ULL << bd.cells[i]);

            std::vector<uint64_t> seen_masks;
            for (int sym = 0; sym < 8; ++sym) {
                uint64_t m = 0ULL;
                uint8_t transformed[10]{};
                for (int i = 0; i < k; ++i) {
                    transformed[i] = static_cast<uint8_t>(d4_sq(bd.cells[i], sym));
                    m |= (1ULL << transformed[i]);
                }
                if (m == base_mask) {
                    const uint8_t si = tinfo.num_stab++;
                    for (int i = 0; i < k; ++i) {
                        for (int j = 0; j < k; ++j) {
                            if (transformed[i] == bd.cells[j]) {
                                tinfo.stab_perms[si][i] = static_cast<uint8_t>(j);
                                break;
                            }
                        }
                    }
                }
                bool dup = false;
                for (uint64_t sm : seen_masks) {
                    if (sm == m) {
                        dup = true;
                        break;
                    }
                }
                if (!dup) {
                    seen_masks.push_back(m);
                    auto& ps        = tbl.pats[static_cast<size_t>(pat_idx)];
                    ps.type_id      = static_cast<uint8_t>(tid);
                    ps.num_cells    = bd.num_cells;
                    ps.stage_group  = bd.stage_group;
                    ps.state_count  = sc;
                    ps.max_idx      = sc - 1u;
                    ps.empty_idx    = (sc - 1u) / 2u;
                    ps.table_offset = toff;
                    tbl.max_idx_arr[static_cast<size_t>(pat_idx)] = static_cast<uint16_t>(sc - 1u);
                    if (pat_idx < kNumS1Inst) {
                        tbl.s1_byte_off[static_cast<size_t>(pat_idx)] =
                            toff * static_cast<uint32_t>(sizeof(FmEntry16_EO12_Sigma));
                    } else {
                        tbl.s2_byte_off[static_cast<size_t>(pat_idx - kNumS1Inst)] =
                            toff * static_cast<uint32_t>(sizeof(int16_t));
                    }
                    for (int i = 0; i < k; ++i) {
                        ps.cells[i] = transformed[i];
                        const uint8_t sq   = transformed[i];
                        const uint8_t cidx = tbl.sq_count[sq]++;
                        tbl.sq_updates[sq][cidx] = SqPatUpdate{
                            static_cast<uint16_t>(pow3_arr[i]),
                            static_cast<uint8_t>(pat_idx)
                        };
                        tbl.delta_pow3[sq][static_cast<size_t>(pat_idx)] = static_cast<uint16_t>(pow3_arr[i]);
                    }
                    ++pat_idx;
                }
            }

            if (bd.stage_group == 0) off_1 += sc;
            else                     off_2 += sc;
        }

        if (pat_idx != kNumPatterns || off_1 != static_cast<uint32_t>(kS1States) ||
            off_2 != static_cast<uint32_t>(kS2States)) {
            std::abort();
        }
        return tbl;
    }

    std::shared_ptr<const Weights> weights_;
    FastGateParams fg_params_{};
    bool fg_explicit_ = false;
    alignas(16) uint16_t idx_[kPaddedLanes]{};
    uint8_t stm_ = 0u;
};

} // namespace p2c::eval
