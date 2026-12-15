#pragma once

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <memory>
#include <string>

#if defined(__ARM_NEON) || defined(__aarch64__)
#include <arm_neon.h>
#endif

#include "core/board.hpp"
#include "core/types.hpp"
#include "eval/endgame_mo.hpp"
#include "eval/eval_common.hpp"

namespace p2c::eval {

// -----------------------------------------------------------------------------
// MidMoEval (MIDMO3: 6-stage x 4-type 14-pattern, 2-Q NEON STLF-free Midgame MO)
//   - Reuses EndgameMoEval::V3Tables / MoState3 / init_state_v3 / invert_v3 / step_from_inv_v3
//   - 1 active stage = 91,854 B (89.70 KiB), all 6 stages = 551,124 B (538.21 KiB)
//   - int8_t weights at kScale = 8 units/disc (SCORE_UNIT = 128 -> * 16, zero division)
//   - Parity-specific bias[stage][ply & 1] in Q8 units
// -----------------------------------------------------------------------------
class MidMoEval {
public:
    static constexpr int kNumStages   = 6;
    static constexpr int kNumPatterns = EndgameMoEval::kV3NumPatterns; // 14
    static constexpr int kNumStates   = EndgameMoEval::kV3NumStates;   // 91,854
    static constexpr int kScale       = EndgameMoEval::kV3Scale;       // 8 units/disc

    static constexpr int stage_of_ply(int ply) noexcept {
        return std::clamp(ply / 10, 0, kNumStages - 1);
    }

    struct alignas(8) MidMoHeader {
        char     magic[8];        // "MIDMO3\0\0"
        uint32_t version;         // 1
        uint32_t num_states;      // 91854
        uint64_t payload_bytes;   // 6 * 91854 + sizeof(bias) = 551172
        uint64_t checksum_fnv1a64;
    };
    static_assert(sizeof(MidMoHeader) == 32, "MidMoHeader must be 32 bytes");

    HugePageBuffer<int8_t> weights{};
    int32_t bias[kNumStages][2]{}; // [stage][ply & 1] in Q8 units
    bool loaded = false;

    MidMoEval() = default;

    void init() {
        weights.assign(static_cast<size_t>(kNumStages) * static_cast<size_t>(kNumStates), int8_t{0});
        for (int s = 0; s < kNumStages; ++s) {
            bias[s][0] = 0;
            bias[s][1] = 0;
        }
        loaded = false;
    }

    bool is_valid() const noexcept {
        return loaded &&
               weights.size() == static_cast<size_t>(kNumStages) * static_cast<size_t>(kNumStates);
    }

    void symmetrize() noexcept {
        if (weights.size() != static_cast<size_t>(kNumStages) * static_cast<size_t>(kNumStates)) {
            return;
        }
        const auto& cmap = EndgameMoEval::tables_v3().canon_map;
        for (int st = 0; st < kNumStages; ++st) {
            int8_t* w = weights.data() + static_cast<size_t>(st) * static_cast<size_t>(kNumStates);
            for (int s = 0; s < kNumStates; ++s) {
                const uint32_t c = cmap[static_cast<size_t>(s)];
                if (c != static_cast<uint32_t>(s)) {
                    w[s] = w[c];
                }
            }
        }
    }

    // STLF-free 2-Q NEON register-direct evaluation in SCORE_UNIT (128 = 1 disc)
    const int8_t* stage_weights(int ply) const noexcept {
        return weights.data() + static_cast<size_t>(stage_of_ply(ply)) * static_cast<size_t>(kNumStates);
    }

    int32_t stage_bias(int ply) const noexcept {
        return bias[stage_of_ply(ply)][ply & 1];
    }

    static int32_t evaluate_state_with_ptr(const EndgameMoEval::MoState3& st,
                                           const int8_t* w, int32_t b) noexcept {
        const auto& tbl = EndgameMoEval::tables_v3();
        const uint32_t* po = tbl.pat_offset.data();

        static_assert(kNumPatterns == 14, "Unrolled accumulator expects 14 patterns");
        int32_t s0 = b, s1 = 0, s2 = 0, s3 = 0;
#if defined(__ARM_NEON) || defined(__aarch64__)
        const uint64x2_t q0 = vreinterpretq_u64_u16(st.lo);
        const uint64x2_t q1 = vreinterpretq_u64_u16(st.hi);
        const uint64_t u00 = vgetq_lane_u64(q0, 0);
        const uint64_t u01 = vgetq_lane_u64(q0, 1);
        const uint64_t u10 = vgetq_lane_u64(q1, 0);
        const uint64_t u11 = vgetq_lane_u64(q1, 1);

        s0 += static_cast<int32_t>(w[po[0]  + static_cast<uint16_t>(u00)]);
        s1 += static_cast<int32_t>(w[po[1]  + static_cast<uint16_t>(u00 >> 16)]);
        s2 += static_cast<int32_t>(w[po[2]  + static_cast<uint16_t>(u00 >> 32)]);
        s3 += static_cast<int32_t>(w[po[3]  + static_cast<uint16_t>(u00 >> 48)]);

        s0 += static_cast<int32_t>(w[po[4]  + static_cast<uint16_t>(u01)]);
        s1 += static_cast<int32_t>(w[po[5]  + static_cast<uint16_t>(u01 >> 16)]);
        s2 += static_cast<int32_t>(w[po[6]  + static_cast<uint16_t>(u01 >> 32)]);
        s3 += static_cast<int32_t>(w[po[7]  + static_cast<uint16_t>(u01 >> 48)]);

        s0 += static_cast<int32_t>(w[po[8]  + static_cast<uint16_t>(u10)]);
        s1 += static_cast<int32_t>(w[po[9]  + static_cast<uint16_t>(u10 >> 16)]);
        s2 += static_cast<int32_t>(w[po[10] + static_cast<uint16_t>(u10 >> 32)]);
        s3 += static_cast<int32_t>(w[po[11] + static_cast<uint16_t>(u10 >> 48)]);

        s0 += static_cast<int32_t>(w[po[12] + static_cast<uint16_t>(u11)]);
        s1 += static_cast<int32_t>(w[po[13] + static_cast<uint16_t>(u11 >> 16)]);
#else
        const uint16_t* idx = st.idx;
        s0 += static_cast<int32_t>(w[po[0]  + idx[0]]);
        s1 += static_cast<int32_t>(w[po[1]  + idx[1]]);
        s2 += static_cast<int32_t>(w[po[2]  + idx[2]]);
        s3 += static_cast<int32_t>(w[po[3]  + idx[3]]);
        s0 += static_cast<int32_t>(w[po[4]  + idx[4]]);
        s1 += static_cast<int32_t>(w[po[5]  + idx[5]]);
        s2 += static_cast<int32_t>(w[po[6]  + idx[6]]);
        s3 += static_cast<int32_t>(w[po[7]  + idx[7]]);
        s0 += static_cast<int32_t>(w[po[8]  + idx[8]]);
        s1 += static_cast<int32_t>(w[po[9]  + idx[9]]);
        s2 += static_cast<int32_t>(w[po[10] + idx[10]]);
        s3 += static_cast<int32_t>(w[po[11] + idx[11]]);
        s0 += static_cast<int32_t>(w[po[12] + idx[12]]);
        s1 += static_cast<int32_t>(w[po[13] + idx[13]]);
#endif
        return std::clamp<int32_t>((s0 + s1 + s2 + s3) * 16, -SCORE_MAX, SCORE_MAX);
    }

    int32_t evaluate_state(const EndgameMoEval::MoState3& st, int ply) const noexcept {
        if (!is_valid()) {
            return 0;
        }
        return evaluate_state_with_ptr(st, stage_weights(ply), stage_bias(ply));
    }

    int32_t evaluate(uint64_t P, uint64_t O, int ply) const noexcept {
        return evaluate_state(EndgameMoEval::init_state_v3(P, O), ply);
    }

    // Pure scalar reference for CI bit-exact verification
    int32_t evaluate_scalar_ref(uint64_t P, uint64_t O, int ply) const noexcept {
        if (!is_valid()) {
            return 0;
        }
        uint8_t trit[64];
        for (int sq = 0; sq < 64; ++sq) {
            const uint64_t bit = 1ULL << sq;
            trit[sq] = (O & bit) ? 2u : ((P & bit) ? 0u : 1u);
        }
        const auto& tbl = EndgameMoEval::tables_v3();
        const int st_id = stage_of_ply(ply);
        const int par   = ply & 1;
        const int8_t* w = weights.data() + static_cast<size_t>(st_id) * static_cast<size_t>(kNumStates);
        int32_t sum = bias[st_id][par];
        for (int p = 0; p < kNumPatterns; ++p) {
            const auto& ps = tbl.pats[static_cast<size_t>(p)];
            uint32_t idx = 0;
            uint32_t mul = 1;
            for (int i = 0; i < ps.num_cells; ++i) {
                idx += static_cast<uint32_t>(trit[ps.cells[i]]) * mul;
                mul *= 3u;
            }
            sum += static_cast<int32_t>(w[ps.table_offset + idx]);
        }
        return std::clamp<int32_t>(sum * 16, -SCORE_MAX, SCORE_MAX);
    }

    bool save(const std::string& path) const {
        if (weights.size() != static_cast<size_t>(kNumStages) * static_cast<size_t>(kNumStates)) {
            return false;
        }
        std::ofstream ofs(path, std::ios::binary);
        if (!ofs) return false;

        const uint64_t w_bytes = static_cast<uint64_t>(weights.byte_size());
        const uint64_t b_bytes = sizeof(bias);
        uint64_t ck = fnv1a64(weights.data(), static_cast<size_t>(w_bytes));
        const auto* bp = reinterpret_cast<const uint8_t*>(bias);
        for (size_t i = 0; i < b_bytes; ++i) {
            ck ^= static_cast<uint64_t>(bp[i]);
            ck *= 0x100000001B3ULL;
        }

        MidMoHeader hdr{};
        std::memcpy(hdr.magic, "MIDMO3\0\0", 8);
        hdr.version          = 1u;
        hdr.num_states       = static_cast<uint32_t>(kNumStates);
        hdr.payload_bytes    = w_bytes + b_bytes;
        hdr.checksum_fnv1a64 = ck;

        ofs.write(reinterpret_cast<const char*>(&hdr), sizeof(hdr));
        ofs.write(reinterpret_cast<const char*>(weights.data()), static_cast<std::streamsize>(w_bytes));
        ofs.write(reinterpret_cast<const char*>(bias), static_cast<std::streamsize>(b_bytes));
        ofs.flush();
        return static_cast<bool>(ofs);
    }

    bool load(const std::string& path) {
        std::ifstream ifs(path, std::ios::binary);
        if (!ifs) return false;

        MidMoHeader hdr{};
        if (!ifs.read(reinterpret_cast<char*>(&hdr), sizeof(hdr))) return false;

        constexpr uint64_t w_bytes = static_cast<uint64_t>(kNumStages) * static_cast<uint64_t>(kNumStates);
        constexpr uint64_t b_bytes = sizeof(bias);
        if (std::memcmp(hdr.magic, "MIDMO3\0\0", 8) != 0) return false;
        if (hdr.version != 1u) return false;
        if (hdr.num_states != static_cast<uint32_t>(kNumStates)) return false;
        if (hdr.payload_bytes != w_bytes + b_bytes) return false;

        auto tmp = std::make_unique<MidMoEval>();
        tmp->init();
        if (!ifs.read(reinterpret_cast<char*>(tmp->weights.data()), static_cast<std::streamsize>(w_bytes))) {
            return false;
        }
        if (!ifs.read(reinterpret_cast<char*>(tmp->bias), static_cast<std::streamsize>(b_bytes))) {
            return false;
        }

        uint64_t ck = fnv1a64(tmp->weights.data(), static_cast<size_t>(w_bytes));
        const auto* bp = reinterpret_cast<const uint8_t*>(tmp->bias);
        for (size_t i = 0; i < b_bytes; ++i) {
            ck ^= static_cast<uint64_t>(bp[i]);
            ck *= 0x100000001B3ULL;
        }
        if (ck != hdr.checksum_fnv1a64) return false;

        tmp->loaded = true;
        *this = std::move(*tmp);
        return true;
    }
};

} // namespace p2c::eval
