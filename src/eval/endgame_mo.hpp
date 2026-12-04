#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <memory>
#include <string>
#include <vector>

#include "core/bitboard_simd.hpp"
#include "core/board.hpp"
#include "core/types.hpp"
#include "eval/eval_common.hpp"

namespace p2c::eval {

// -----------------------------------------------------------------------------
// E2-2B: L2-Resident 4-Pattern Endgame Move-Ordering Evaluator (~358.8 KiB)
// - Same 4 Key-14 pattern types (14 instances, 91,854 states) as FusedNTupleEval:
//     edge+2X (10c), 3x3_corner (9c), diag8 (8c), hv2 (8c)
// - Split by parity (empties & 1) -> 2 * 91,854 * 2 B = 367,416 B (~358.8 KiB)
// - Weight scale: 4 * SCORE_UNIT (512 per disc); evaluate() returns SCORE_UNIT (128/disc)
// -----------------------------------------------------------------------------
class EndgameMoEval {
public:
    static constexpr int kNumTypes    = 4;
    static constexpr int kNumPatterns = 14;
    static constexpr int kNumStates   = 91854; // 59049 + 19683 + 6561 + 6561
    static constexpr int kNumParities = 2;

    struct alignas(8) EgMoHeader {
        char     magic[8];        // "P2CEGMO\0"
        uint32_t version;         // 1
        uint32_t num_states;      // 91854
        uint64_t payload_bytes;   // sizeof(weights) + sizeof(bias)
        uint64_t checksum_fnv1a64;
    };
    static_assert(sizeof(EgMoHeader) == 32, "EgMoHeader must be 32 bytes");

    struct PatSpec {
        uint8_t  type_id      = 0;
        uint8_t  num_cells    = 0;
        uint32_t max_idx      = 0;
        uint32_t state_count  = 0;
        uint32_t table_offset = 0;
        uint8_t  cells[10]{};
    };

    struct MoTables {
        std::array<PatSpec, kNumPatterns> pats{};
        std::array<uint32_t, kNumStates>  canon_map{};
    };

    static const MoTables& tables() {
        static const MoTables tbl = build_tables();
        return tbl;
    }

    alignas(64) int16_t weights[kNumParities][kNumStates]{};
    int32_t bias[kNumParities]{};
    bool    loaded = false;

    EndgameMoEval() = default;

    static void compute_offsets(uint64_t P, uint64_t O, uint32_t out_off[kNumPatterns]) noexcept {
        const auto& tbl = tables();
        uint8_t trit[64];
        for (int sq = 0; sq < 64; ++sq) {
            const uint64_t bit = 1ULL << sq;
            trit[sq] = (O & bit) ? 2u : ((P & bit) ? 0u : 1u);
        }
        for (int p = 0; p < kNumPatterns; ++p) {
            const auto& ps = tbl.pats[p];
            uint32_t idx = 0;
            uint32_t mul = 1;
            for (int i = 0; i < ps.num_cells; ++i) {
                idx += static_cast<uint32_t>(trit[ps.cells[i]]) * mul;
                mul *= 3u;
            }
            out_off[p] = ps.table_offset + idx;
        }
    }

    // Fast L2-resident STM score in SCORE_UNIT (128 = 1 disc)
    int32_t evaluate(uint64_t P, uint64_t O, int empties) const noexcept {
        const int par = empties & 1;
        const int16_t* tbl_p = weights[par];

        uint32_t off[kNumPatterns];
        compute_offsets(P, O, off);

        for (int p = 0; p < kNumPatterns; ++p) {
            __builtin_prefetch(tbl_p + off[p], 0, 3);
        }

        int32_t sum = bias[par];
        for (int p = 0; p < kNumPatterns; ++p) {
            sum += static_cast<int32_t>(tbl_p[off[p]]);
        }
        return std::clamp<int32_t>(asr32<2>(sum), -SCORE_MAX, SCORE_MAX);
    }

    void symmetrize() noexcept {
        const auto& cmap = tables().canon_map;
        for (int par = 0; par < kNumParities; ++par) {
            for (int s = 0; s < kNumStates; ++s) {
                const uint32_t c = cmap[static_cast<size_t>(s)];
                if (c != static_cast<uint32_t>(s)) {
                    weights[par][s] = weights[par][c];
                }
            }
        }
    }

    bool save(const std::string& path) const {
        std::ofstream ofs(path, std::ios::binary);
        if (!ofs) return false;

        const uint64_t w_bytes = sizeof(weights);
        const uint64_t b_bytes = sizeof(bias);
        uint64_t ck = fnv1a64(weights, static_cast<size_t>(w_bytes));
        const auto* bp = reinterpret_cast<const uint8_t*>(bias);
        for (size_t i = 0; i < b_bytes; ++i) {
            ck ^= static_cast<uint64_t>(bp[i]);
            ck *= 0x100000001B3ULL;
        }

        EgMoHeader hdr{};
        std::memcpy(hdr.magic, "P2CEGMO\0", 8);
        hdr.version         = 1u;
        hdr.num_states      = static_cast<uint32_t>(kNumStates);
        hdr.payload_bytes   = w_bytes + b_bytes;
        hdr.checksum_fnv1a64 = ck;

        ofs.write(reinterpret_cast<const char*>(&hdr), sizeof(hdr));
        ofs.write(reinterpret_cast<const char*>(weights), static_cast<std::streamsize>(w_bytes));
        ofs.write(reinterpret_cast<const char*>(bias), static_cast<std::streamsize>(b_bytes));
        ofs.flush();
        return static_cast<bool>(ofs);
    }

    bool load(const std::string& path) {
        std::ifstream ifs(path, std::ios::binary);
        if (!ifs) return false;

        EgMoHeader hdr{};
        if (!ifs.read(reinterpret_cast<char*>(&hdr), sizeof(hdr))) return false;

        const uint64_t w_bytes = sizeof(weights);
        const uint64_t b_bytes = sizeof(bias);
        if (std::memcmp(hdr.magic, "P2CEGMO\0", 8) != 0) return false;
        if (hdr.version != 1u) return false;
        if (hdr.num_states != static_cast<uint32_t>(kNumStates)) return false;
        if (hdr.payload_bytes != w_bytes + b_bytes) return false;

        auto tmp = std::make_unique<EndgameMoEval>();
        if (!ifs.read(reinterpret_cast<char*>(tmp->weights), static_cast<std::streamsize>(w_bytes))) {
            return false;
        }
        if (!ifs.read(reinterpret_cast<char*>(tmp->bias), static_cast<std::streamsize>(b_bytes))) {
            return false;
        }

        uint64_t ck = fnv1a64(tmp->weights, static_cast<size_t>(w_bytes));
        const auto* bp = reinterpret_cast<const uint8_t*>(tmp->bias);
        for (size_t i = 0; i < b_bytes; ++i) {
            ck ^= static_cast<uint64_t>(bp[i]);
            ck *= 0x100000001B3ULL;
        }
        if (ck != hdr.checksum_fnv1a64) return false;

        tmp->loaded = true;
        *this = *tmp;
        return true;
    }

    // Zero-config fallback extractor from FusedNTupleEval::Weights (averages Key-14 linear
    // weights over endgame plies 36..52 per parity and converts from 16*SCORE_UNIT to 4*SCORE_UNIT).
    template <typename NTupleWeights>
    static std::shared_ptr<EndgameMoEval> extract_from_ntuple(const NTupleWeights& w) {
        auto out = std::make_shared<EndgameMoEval>();
        constexpr int kFusedStates = 111537; // Key-14 (91854) + Center-10 (19683)

        for (int par = 0; par < kNumParities; ++par) {
            double bias_sum = 0.0;
            int cnt = 0;
            for (int ply = 36; ply <= 52; ++ply) {
                if ((ply & 1) != par) continue;
                bias_sum += static_cast<double>(w.head.linear_bias[ply]);
                ++cnt;
            }
            out->bias[par] = (cnt > 0)
                ? static_cast<int32_t>(std::lround(bias_sum / (4.0 * static_cast<double>(cnt))))
                : 0;
        }

        for (int par = 0; par < kNumParities; ++par) {
            int plies[12]{};
            int n_p = 0;
            for (int ply = 36; ply <= 52; ++ply) {
                if ((ply & 1) == par) plies[n_p++] = ply;
            }
            const double inv = (n_p > 0) ? (1.0 / (4.0 * static_cast<double>(n_p))) : 0.0;
            for (int s = 0; s < kNumStates; ++s) {
                double sum = 0.0;
                for (int pi = 0; pi < n_p; ++pi) {
                    const int ply = plies[pi];
                    const int blk = (ply / 8) * 2 + (ply & 1);
                    const int sub = (ply / 2) & 3;
                    sum += static_cast<double>(w.fused[static_cast<size_t>(blk) * kFusedStates + s].w[sub]);
                }
                const long q = std::lround(sum * inv);
                out->weights[par][s] = static_cast<int16_t>(std::clamp<long>(q, -32767L, 32767L));
            }
        }
        out->symmetrize();
        out->loaded = true;
        return out;
    }

private:
    static MoTables build_tables() {
        struct BaseDef {
            uint8_t num_cells;
            uint8_t cells[10];
        };
        auto c = [](int r, int col) constexpr -> uint8_t {
            return static_cast<uint8_t>(r * 8 + col);
        };
        const std::array<BaseDef, kNumTypes> bases = {{
            {10, {c(0,0),c(0,1),c(0,2),c(0,3),c(0,4),c(0,5),c(0,6),c(0,7),c(1,1),c(1,6)}},
            { 9, {c(0,0),c(0,1),c(0,2),c(1,0),c(1,1),c(1,2),c(2,0),c(2,1),c(2,2),0}},
            { 8, {c(0,0),c(1,1),c(2,2),c(3,3),c(4,4),c(5,5),c(6,6),c(7,7),0,0}},
            { 8, {c(1,0),c(1,1),c(1,2),c(1,3),c(1,4),c(1,5),c(1,6),c(1,7),0,0}}
        }};

        uint32_t pow3_arr[11];
        pow3_arr[0] = 1u;
        for (int i = 1; i <= 10; ++i) pow3_arr[i] = pow3_arr[i - 1] * 3u;

        MoTables tbl{};
        int pat_idx = 0;
        uint32_t off = 0;

        for (int tid = 0; tid < kNumTypes; ++tid) {
            const auto& bd    = bases[tid];
            const int k       = bd.num_cells;
            const uint32_t sc = pow3_arr[k];

            uint64_t base_mask = 0ULL;
            for (int i = 0; i < k; ++i) base_mask |= (1ULL << bd.cells[i]);

            uint8_t num_stab = 0;
            uint8_t stab_perms[8][10]{};
            std::vector<uint64_t> seen_masks;

            for (int sym = 0; sym < 8; ++sym) {
                uint64_t m = 0ULL;
                uint8_t transformed[10]{};
                for (int i = 0; i < k; ++i) {
                    transformed[i] = static_cast<uint8_t>(d4_sq(bd.cells[i], sym));
                    m |= (1ULL << transformed[i]);
                }
                if (m == base_mask) {
                    const uint8_t si = num_stab++;
                    for (int i = 0; i < k; ++i) {
                        for (int j = 0; j < k; ++j) {
                            if (transformed[i] == bd.cells[j]) {
                                stab_perms[si][i] = static_cast<uint8_t>(j);
                                break;
                            }
                        }
                    }
                }
                bool dup = false;
                for (uint64_t sm : seen_masks) {
                    if (sm == m) { dup = true; break; }
                }
                if (!dup) {
                    seen_masks.push_back(m);
                    auto& ps        = tbl.pats[pat_idx++];
                    ps.type_id      = static_cast<uint8_t>(tid);
                    ps.num_cells    = bd.num_cells;
                    ps.state_count  = sc;
                    ps.max_idx      = sc - 1u;
                    ps.table_offset = off;
                    for (int i = 0; i < k; ++i) ps.cells[i] = transformed[i];
                }
            }

            uint8_t digits[10]{};
            for (uint32_t s = 0; s < sc; ++s) {
                uint32_t tmp = s;
                for (int i = 0; i < k; ++i) {
                    digits[i] = static_cast<uint8_t>(tmp % 3u);
                    tmp /= 3u;
                }
                uint32_t canon = s;
                for (uint8_t si = 1; si < num_stab; ++si) {
                    uint32_t ps = 0;
                    for (int i = 0; i < k; ++i) {
                        ps += static_cast<uint32_t>(digits[stab_perms[si][i]]) * pow3_arr[i];
                    }
                    if (ps < canon) canon = ps;
                }
                tbl.canon_map[off + s] = off + canon;
            }
            off += sc;
        }
        return tbl;
    }
};

} // namespace p2c::eval
