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
#include "eval/eval_common.hpp"
#include "eval/eval_interface.hpp"

namespace p2c::eval {

// -----------------------------------------------------------------------------
// Candidate B: L2HybridEval (100% Private-L2 Resident < 512 KiB)
// - Module 1: Quadrant-Local + Global Dyadic-FM (all-ply shared 5-6 cell D4 atoms,
//             int8[16], int32 vmull_s16/vmlsl_s16 safe accumulation, ply/parity FiLM)
// - Module 2: L1D-resident 4-cell LUT Patch-Encoder (5 mirror-shared tables = 12.66 KiB,
//             int16 sum -> SCReLU -> SDOT 32->PatchProjDim [8 or 16])
// - Head: [Dyadic-FM 64] ++ [Patch 4*PatchProjDim] ++ [Mobility 16] -> SDOT 32->16->2(4) MLP
// -----------------------------------------------------------------------------
template <int PatchProjDim = 8>
class L2HybridEval {
public:
    static_assert(PatchProjDim == 8 || PatchProjDim == 16,
                  "Candidate B supports PatchProjDim == 8 (32->8) or 16 (32->16)");

    static constexpr bool kIncremental = false;
    static constexpr bool kHasSigma    = true;
    static constexpr bool kHasFastGate = false;

    static constexpr int kNumPlies       = 60;
    static constexpr int kNumEo16Blocks  = 16;
    static constexpr int kAtomDim        = 16;
    static constexpr int kPatchLutDim    = 32;
    static constexpr int kPatchProjDim   = PatchProjDim;
    static constexpr int kFmOutDim       = 64; // fm_q_sum(16) + fm_q_max(16) + fm_glob(16) + emb_glob(16)
    static constexpr int kPatchOutDim    = 4 * PatchProjDim; // corner sum/max + edge sum/max
    static constexpr int kHeadInDim      = kFmOutDim + kPatchOutDim + 16; // 112 or 144 (mult of 16)

    struct alignas(64) Weights {
        // --- Module 1: Shared 5-6 cell D4 atom embeddings (int8_t[16], ~53.16 KiB) ---
        alignas(16) int8_t emb_corner6[729][kAtomDim]{};
        alignas(16) int8_t emb_edge_outer6[729][kAtomDim]{};
        alignas(16) int8_t emb_edge_mid6[729][kAtomDim]{};
        alignas(16) int8_t emb_diag5[243][kAtomDim]{};
        alignas(16) int8_t emb_subdiag6[729][kAtomDim]{};
        alignas(16) int8_t emb_center5[243][kAtomDim]{};

        // Ply & parity-dependent FiLM modulation over 64 Dyadic-FM features (~7.5 KiB)
        alignas(16) int8_t film_gamma[kNumPlies][kFmOutDim]{};
        alignas(16) int8_t film_beta[kNumPlies][kFmOutDim]{};

        // --- Module 2: L1D-resident 4-cell LUT Patch-Encoder (5 * 81 * 32B = 12,960 B = 12.66 KiB) ---
        alignas(16) int8_t  patch_lut[5][81][kPatchLutDim]{};
        alignas(16) int16_t patch_bias_corner[kPatchLutDim]{};
        alignas(16) int16_t patch_bias_edge[kPatchLutDim]{};
        alignas(16) int8_t  w_corner_proj[(PatchProjDim / 4) * (32 / 4) * 16]{};
        alignas(16) int32_t b_corner_proj[PatchProjDim]{};
        alignas(16) int8_t  w_edge_proj[(PatchProjDim / 4) * (32 / 4) * 16]{};
        alignas(16) int32_t b_edge_proj[PatchProjDim]{};

        // --- Integrated SDOT MLP Head (kHeadInDim -> 32 -> 16 -> 2(4)) ---
        alignas(16) int8_t  w_h1[kNumEo16Blocks][(32 / 4) * (kHeadInDim / 4) * 16]{};
        alignas(16) int32_t b_h1[kNumPlies][32]{};
        alignas(16) int8_t  w_h2[kNumPlies][(16 / 4) * (32 / 4) * 16]{};
        alignas(16) int32_t b_h2[kNumPlies][16]{};
        alignas(16) int8_t  w_h3[kNumPlies][(4 / 4) * (16 / 4) * 16]{};
        alignas(16) int32_t b_h3[kNumPlies][4]{};

        Weights() = default;

        void zero_init() noexcept {
            *this = Weights{};
        }

        static constexpr size_t memory_bytes() noexcept {
            return sizeof(Weights);
        }

        // Enforce strict diagonal-mirror invariance for symmetric 5/6-cell atoms
        // and symmetric 2x2 corner blocks (tables 0 and 2).
        void symmetrize() noexcept {
            // Corner6 diag perm: [0, 2, 1, 3, 5, 4]
            for (int s = 0; s < 729; ++s) {
                int d[6];
                int t = s;
                for (int i = 0; i < 6; ++i) { d[i] = t % 3; t /= 3; }
                const int m = d[0] + d[2] * 3 + d[1] * 9 + d[3] * 27 + d[5] * 81 + d[4] * 243;
                if (m < s) {
                    std::memcpy(emb_corner6[s], emb_corner6[m], kAtomDim);
                }
            }
            // CenterBlock5 diag perm: [0, 2, 1, 3, 4]
            for (int s = 0; s < 243; ++s) {
                int d[5];
                int t = s;
                for (int i = 0; i < 5; ++i) { d[i] = t % 3; t /= 3; }
                const int m = d[0] + d[2] * 3 + d[1] * 9 + d[3] * 27 + d[4] * 81;
                if (m < s) {
                    std::memcpy(emb_center5[s], emb_center5[m], kAtomDim);
                }
            }
            // Patch tables 0 and 2 diag perm: swap cell 1 <-> cell 2
            for (int tbl : {0, 2}) {
                for (int s = 0; s < 81; ++s) {
                    const int d0 = s % 3;
                    const int d1 = (s / 3) % 3;
                    const int d2 = (s / 9) % 3;
                    const int d3 = (s / 27) % 3;
                    const int m  = d0 + d2 * 3 + d1 * 9 + d3 * 27;
                    if (m < s) {
                        std::memcpy(patch_lut[tbl][s], patch_lut[tbl][m], kPatchLutDim);
                    }
                }
            }
        }

        void randomize(uint64_t seed, bool extreme = false) noexcept {
            auto next_rng = [](uint64_t& st) -> uint64_t {
                uint64_t z = (st += 0x9E3779B97F4A7C15ULL);
                z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
                z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
                return z ^ (z >> 31);
            };
            uint64_t st = seed ^ 0x9E3779B97F4A7C15ULL;

            auto fill_s8 = [&](int8_t* ptr, size_t n, int8_t lo, int8_t hi) {
                const uint64_t span = static_cast<uint64_t>(hi - lo + 1);
                for (size_t i = 0; i < n; ++i) {
                    uint64_t r = next_rng(st);
                    ptr[i] = extreme ? ((r & 1ULL) ? hi : lo)
                                     : static_cast<int8_t>(lo + static_cast<int>(r % span));
                }
            };
            auto fill_s16 = [&](int16_t* ptr, size_t n, int16_t mag) {
                const uint64_t span = static_cast<uint64_t>(2 * mag + 1);
                for (size_t i = 0; i < n; ++i) {
                    uint64_t r = next_rng(st);
                    ptr[i] = extreme ? ((r & 1ULL) ? mag : static_cast<int16_t>(-mag))
                                     : static_cast<int16_t>(static_cast<int>(r % span) - mag);
                }
            };
            auto fill_s32 = [&](int32_t* ptr, size_t n, int32_t mag) {
                const uint64_t span = static_cast<uint64_t>(2 * mag + 1);
                for (size_t i = 0; i < n; ++i) {
                    uint64_t r = next_rng(st);
                    ptr[i] = extreme ? ((r & 1ULL) ? mag : -mag)
                                     : static_cast<int32_t>(static_cast<int>(r % span) - mag);
                }
            };

            fill_s8(&emb_corner6[0][0],     sizeof(emb_corner6),     -127, 127);
            fill_s8(&emb_edge_outer6[0][0], sizeof(emb_edge_outer6), -127, 127);
            fill_s8(&emb_edge_mid6[0][0],   sizeof(emb_edge_mid6),   -127, 127);
            fill_s8(&emb_diag5[0][0],       sizeof(emb_diag5),       -127, 127);
            fill_s8(&emb_subdiag6[0][0],    sizeof(emb_subdiag6),    -127, 127);
            fill_s8(&emb_center5[0][0],     sizeof(emb_center5),     -127, 127);

            fill_s8(&film_gamma[0][0], sizeof(film_gamma), -127, 127);
            fill_s8(&film_beta[0][0],  sizeof(film_beta),  -127, 127);

            fill_s8(&patch_lut[0][0][0], sizeof(patch_lut), -127, 127);
            fill_s16(patch_bias_corner, kPatchLutDim, 511);
            fill_s16(patch_bias_edge,   kPatchLutDim, 511);
            fill_s8(w_corner_proj, sizeof(w_corner_proj), -127, 127);
            fill_s32(b_corner_proj, PatchProjDim, 2047);
            fill_s8(w_edge_proj,   sizeof(w_edge_proj),   -127, 127);
            fill_s32(b_edge_proj,   PatchProjDim, 2047);

            fill_s8(&w_h1[0][0], sizeof(w_h1), -127, 127);
            fill_s32(&b_h1[0][0], kNumPlies * 32, 2047);
            fill_s8(&w_h2[0][0], sizeof(w_h2), -127, 127);
            fill_s32(&b_h2[0][0], kNumPlies * 16, 2047);

            std::memset(w_h3, 0, sizeof(w_h3));
            for (int p = 0; p < kNumPlies; ++p) {
                for (int o = 0; o < 2; ++o) {
                    for (int in = 0; in < 16; ++in) {
                        uint64_t r = next_rng(st);
                        const int8_t val = extreme
                            ? ((r & 1ULL) ? static_cast<int8_t>(127) : static_cast<int8_t>(-127))
                            : static_cast<int8_t>(static_cast<int>(r % 255ULL) - 127);
                        w_h3[p][sdot_weight_offset(16, o, in)] = val;
                    }
                }
                fill_s32(b_h3[p], 2, 2047);
                b_h3[p][2] = 0;
                b_h3[p][3] = 0;
            }

            symmetrize();
        }

        bool save_p2z(const std::string& path) const {
            const uint64_t payload = sizeof(Weights);
            const uint64_t cksum   = fnv1a64(this, sizeof(Weights));
            const P2zHeader hdr    = make_p2z_header(2u, static_cast<uint32_t>(PatchProjDim), payload, cksum);
            std::ofstream ofs(path, std::ios::binary);
            if (!ofs) return false;
            ofs.write(reinterpret_cast<const char*>(&hdr), sizeof(hdr));
            ofs.write(reinterpret_cast<const char*>(this), static_cast<std::streamsize>(sizeof(Weights)));
            return static_cast<bool>(ofs);
        }

        bool load_p2z(const std::string& path) {
            std::ifstream ifs(path, std::ios::binary);
            if (!ifs) return false;
            P2zHeader hdr{};
            ifs.read(reinterpret_cast<char*>(&hdr), sizeof(hdr));
            if (!ifs) return false;
            if (!validate_p2z_header(hdr, 2u, static_cast<uint32_t>(PatchProjDim), sizeof(Weights))) {
                return false;
            }
            auto tmp = std::make_unique<Weights>();
            ifs.read(reinterpret_cast<char*>(tmp.get()), static_cast<std::streamsize>(sizeof(Weights)));
            if (!ifs) return false;
            if (fnv1a64(tmp.get(), sizeof(Weights)) != hdr.checksum_fnv1a64) return false;
            *this = *tmp;
            return true;
        }
    };
    static_assert(sizeof(Weights) < 512 * 1024, "Candidate B model must fit inside 512 KiB (Private L2)");

    struct GeometryTables {
        // Quadrant atoms: 4 quadrants x 9 atoms (up to 6 cells each)
        uint8_t q_atom_cells[4][9][6]{};
        // Corner patches: 4 corners x 4 2x2 blocks x 4 cells
        uint8_t c_patch_cells[4][4][4]{};
        // Edge patches: 4 edges x 4 2x2 blocks x 4 cells
        uint8_t e_patch_cells[4][4][4]{};
        // Canonical swap (positions 1 <-> 2) for 4-cell corner tables 0 & 2
        uint8_t canon_swap12[81]{};
    };

    static const GeometryTables& geom() noexcept {
        static const GeometryTables g = build_geometry();
        return g;
    }

    explicit L2HybridEval(std::shared_ptr<const Weights> weights = nullptr)
        : weights_(weights ? std::move(weights) : default_zero_weights()) {}

    void set_weights(std::shared_ptr<const Weights> w) noexcept {
        weights_ = w ? std::move(w) : default_zero_weights();
    }
    const std::shared_ptr<const Weights>& weights() const noexcept { return weights_; }

    void reset(uint64_t, uint64_t) noexcept {}
    void make_move(uint64_t, uint64_t, int, uint64_t) noexcept {}
    void unmake_move(uint64_t, uint64_t, int, uint64_t) noexcept {}
    void make_pass() noexcept {}
    void unmake_pass() noexcept {}

    EvalOutput evaluate(uint64_t P, uint64_t O, int ply) const noexcept {
        return evaluate_neon(P, O, ply);
    }

    EvalOutput evaluate_with_moves(uint64_t P, uint64_t O, int ply, uint64_t) const noexcept {
        return evaluate_neon(P, O, ply);
    }

    EvalOutput evaluate_stateless(uint64_t P, uint64_t O, int ply) const noexcept {
        return evaluate_neon(P, O, ply);
    }

    EvalOutput evaluate_lazy(uint64_t P, uint64_t O, int ply,
                             int, int, int, bool& out_lazy_hit) const noexcept {
        out_lazy_hit = false;
        return evaluate_neon(P, O, ply);
    }

    EvalOutput evaluate_stateless_fast(uint64_t P, uint64_t O, int ply) const noexcept {
        return evaluate_stateless(P, O, ply);
    }

    EvalOutput evaluate_scalar_ref(uint64_t P, uint64_t O, int ply) const noexcept {
        return evaluate_scalar(P, O, ply);
    }

private:
    static std::shared_ptr<const Weights> default_zero_weights() {
        static auto z = std::make_shared<const Weights>();
        return z;
    }

    static inline uint32_t idx4(const uint8_t* cell, const uint8_t c[4]) noexcept {
        return static_cast<uint32_t>(cell[c[0]])
             + static_cast<uint32_t>(cell[c[1]]) * 3u
             + static_cast<uint32_t>(cell[c[2]]) * 9u
             + static_cast<uint32_t>(cell[c[3]]) * 27u;
    }

    static inline uint32_t idx5(const uint8_t* cell, const uint8_t c[6]) noexcept {
        return static_cast<uint32_t>(cell[c[0]])
             + static_cast<uint32_t>(cell[c[1]]) * 3u
             + static_cast<uint32_t>(cell[c[2]]) * 9u
             + static_cast<uint32_t>(cell[c[3]]) * 27u
             + static_cast<uint32_t>(cell[c[4]]) * 81u;
    }

    static inline uint32_t idx6(const uint8_t* cell, const uint8_t c[6]) noexcept {
        return idx5(cell, c) + static_cast<uint32_t>(cell[c[5]]) * 243u;
    }

    static void board_to_trits_scalar(uint64_t P, uint64_t O, uint8_t cell[64]) noexcept {
        for (int sq = 0; sq < 64; ++sq) {
            const uint64_t bit = 1ULL << sq;
            cell[sq] = (O & bit) ? 2u : ((P & bit) ? 0u : 1u);
        }
    }

    static void board_to_trits_neon(uint64_t P, uint64_t O, uint8_t cell[64]) noexcept {
#if defined(__ARM_NEON) || defined(__aarch64__)
        const uint8x16_t p_bytes = vreinterpretq_u8_u64(vdupq_n_u64(P));
        const uint8x16_t o_bytes = vreinterpretq_u8_u64(vdupq_n_u64(O));
        const uint8x16_t bitmask = {1, 2, 4, 8, 16, 32, 64, 128,
                                    1, 2, 4, 8, 16, 32, 64, 128};
        const uint8x16_t ones    = vdupq_n_u8(1);
        for (int blk = 0; blk < 4; ++blk) {
            const uint8_t b0 = static_cast<uint8_t>(blk * 2);
            const uint8_t b1 = static_cast<uint8_t>(blk * 2 + 1);
            const uint8x16_t shuf = {b0, b0, b0, b0, b0, b0, b0, b0,
                                     b1, b1, b1, b1, b1, b1, b1, b1};
            const uint8x16_t pb   = vqtbl1q_u8(p_bytes, shuf);
            const uint8x16_t ob   = vqtbl1q_u8(o_bytes, shuf);
            const uint8x16_t pm   = vtstq_u8(pb, bitmask); // 0xFF if P else 0
            const uint8x16_t om   = vtstq_u8(ob, bitmask); // 0xFF if O else 0
            const uint8x16_t t    = vsubq_u8(vaddq_u8(ones, pm), om);
            vst1q_u8(cell + blk * 16, t);
        }
#else
        board_to_trits_scalar(P, O, cell);
#endif
    }

    EvalOutput evaluate_neon(uint64_t P, uint64_t O, int ply) const noexcept {
#if defined(__ARM_NEON) || defined(__aarch64__)
        const auto& gm      = geom();
        const Weights& wt   = *weights_;
        const int ply_c     = std::clamp(ply, 0, kNumPlies - 1);
        const int eo16_blk  = (ply_c / 8) * 2 + (ply_c & 1);

        alignas(64) uint8_t cell[64];
        board_to_trits_neon(P, O, cell);

        alignas(16) int8_t head_in[kHeadInDim];

        // ---------------------------------------------------------------------
        // Module 1: Quadrant-Local + Global Dyadic-FM (int32 vmull_s16 / vmlsl_s16)
        // ---------------------------------------------------------------------
        int16x8_t s_all_lo = vdupq_n_s16(0), s_all_hi = vdupq_n_s16(0);
        int32x4_t sq_all0  = vdupq_n_s32(0), sq_all1  = vdupq_n_s32(0);
        int32x4_t sq_all2  = vdupq_n_s32(0), sq_all3  = vdupq_n_s32(0);
        int8x16_t q_vecs[4];

        for (int k = 0; k < 4; ++k) {
            const int8_t* ptrs[9] = {
                wt.emb_corner6[idx6(cell, gm.q_atom_cells[k][0])],
                wt.emb_edge_outer6[idx6(cell, gm.q_atom_cells[k][1])],
                wt.emb_edge_outer6[idx6(cell, gm.q_atom_cells[k][2])],
                wt.emb_edge_mid6[idx6(cell, gm.q_atom_cells[k][3])],
                wt.emb_edge_mid6[idx6(cell, gm.q_atom_cells[k][4])],
                wt.emb_diag5[idx5(cell, gm.q_atom_cells[k][5])],
                wt.emb_subdiag6[idx6(cell, gm.q_atom_cells[k][6])],
                wt.emb_subdiag6[idx6(cell, gm.q_atom_cells[k][7])],
                wt.emb_center5[idx5(cell, gm.q_atom_cells[k][8])]
            };

            int16x8_t sk_lo = vdupq_n_s16(0), sk_hi = vdupq_n_s16(0);
            int32x4_t sqk0  = vdupq_n_s32(0), sqk1  = vdupq_n_s32(0);
            int32x4_t sqk2  = vdupq_n_s32(0), sqk3  = vdupq_n_s32(0);

            for (int i = 0; i < 9; ++i) {
                const int8x16_t v  = vld1q_s8(ptrs[i]);
                const int16x8_t vl = vmovl_s8(vget_low_s8(v));
                const int16x8_t vh = vmovl_high_s8(v);
                sk_lo = vaddq_s16(sk_lo, vl);
                sk_hi = vaddq_s16(sk_hi, vh);
                sqk0  = vmlal_s16(sqk0, vget_low_s16(vl),  vget_low_s16(vl));
                sqk1  = vmlal_high_s16(sqk1, vl, vl);
                sqk2  = vmlal_s16(sqk2, vget_low_s16(vh),  vget_low_s16(vh));
                sqk3  = vmlal_high_s16(sqk3, vh, vh);
            }

            s_all_lo = vaddq_s16(s_all_lo, sk_lo);
            s_all_hi = vaddq_s16(s_all_hi, sk_hi);
            sq_all0  = vaddq_s32(sq_all0, sqk0);
            sq_all1  = vaddq_s32(sq_all1, sqk1);
            sq_all2  = vaddq_s32(sq_all2, sqk2);
            sq_all3  = vaddq_s32(sq_all3, sqk3);

            int32x4_t fm0 = vshrq_n_s32(vsubq_s32(vmull_s16(vget_low_s16(sk_lo), vget_low_s16(sk_lo)), sqk0), 10);
            int32x4_t fm1 = vshrq_n_s32(vsubq_s32(vmull_high_s16(sk_lo, sk_lo), sqk1), 10);
            int32x4_t fm2 = vshrq_n_s32(vsubq_s32(vmull_s16(vget_low_s16(sk_hi), vget_low_s16(sk_hi)), sqk2), 10);
            int32x4_t fm3 = vshrq_n_s32(vsubq_s32(vmull_high_s16(sk_hi, sk_hi), sqk3), 10);

            const int16x8_t q16_lo = vcombine_s16(vqmovn_s32(fm0), vqmovn_s32(fm1));
            const int16x8_t q16_hi = vcombine_s16(vqmovn_s32(fm2), vqmovn_s32(fm3));
            const int8x16_t raw_q  = vcombine_s8(vqmovn_s16(q16_lo), vqmovn_s16(q16_hi));
            q_vecs[k] = vmaxq_s8(raw_q, vdupq_n_s8(-127));
        }

        // Quadrant sum & max aggregation
        const int16x8_t sum_q_lo = vaddq_s16(
            vaddq_s16(vmovl_s8(vget_low_s8(q_vecs[0])), vmovl_s8(vget_low_s8(q_vecs[1]))),
            vaddq_s16(vmovl_s8(vget_low_s8(q_vecs[2])), vmovl_s8(vget_low_s8(q_vecs[3])))
        );
        const int16x8_t sum_q_hi = vaddq_s16(
            vaddq_s16(vmovl_high_s8(q_vecs[0]), vmovl_high_s8(q_vecs[1])),
            vaddq_s16(vmovl_high_s8(q_vecs[2]), vmovl_high_s8(q_vecs[3]))
        );
        const int8x16_t fm_q_sum = vmaxq_s8(
            vcombine_s8(vqmovn_s16(vshrq_n_s16(sum_q_lo, 2)),
                        vqmovn_s16(vshrq_n_s16(sum_q_hi, 2))),
            vdupq_n_s8(-127)
        );
        const int8x16_t fm_q_max = vmaxq_s8(
            vmaxq_s8(q_vecs[0], q_vecs[1]),
            vmaxq_s8(q_vecs[2], q_vecs[3])
        );

        // Global FM + Global mean embedding
        const int32x4_t fg0 = vshrq_n_s32(vsubq_s32(vmull_s16(vget_low_s16(s_all_lo), vget_low_s16(s_all_lo)), sq_all0), 12);
        const int32x4_t fg1 = vshrq_n_s32(vsubq_s32(vmull_high_s16(s_all_lo, s_all_lo), sq_all1), 12);
        const int32x4_t fg2 = vshrq_n_s32(vsubq_s32(vmull_s16(vget_low_s16(s_all_hi), vget_low_s16(s_all_hi)), sq_all2), 12);
        const int32x4_t fg3 = vshrq_n_s32(vsubq_s32(vmull_high_s16(s_all_hi, s_all_hi), sq_all3), 12);
        const int8x16_t fm_glob = vmaxq_s8(
            vcombine_s8(vqmovn_s16(vcombine_s16(vqmovn_s32(fg0), vqmovn_s32(fg1))),
                        vqmovn_s16(vcombine_s16(vqmovn_s32(fg2), vqmovn_s32(fg3)))),
            vdupq_n_s8(-127)
        );
        const int8x16_t emb_glob = vmaxq_s8(
            vcombine_s8(vqmovn_s16(vshrq_n_s16(s_all_lo, 5)),
                        vqmovn_s16(vshrq_n_s16(s_all_hi, 5))),
            vdupq_n_s8(-127)
        );

        // Ply & parity-dependent FiLM modulation on the 4 * 16B Dyadic-FM vectors
        const int8x16_t fm_raw[4] = {fm_q_sum, fm_q_max, fm_glob, emb_glob};
        for (int blk = 0; blk < 4; ++blk) {
            const int8x16_t g = vld1q_s8(wt.film_gamma[ply_c] + blk * 16);
            const int8x16_t b = vld1q_s8(wt.film_beta[ply_c]  + blk * 16);
            const int16x8_t p_lo = vmull_s8(vget_low_s8(fm_raw[blk]), vget_low_s8(g));
            const int16x8_t p_hi = vmull_high_s8(fm_raw[blk], g);
            const int16x8_t y_lo = vaddq_s16(vshrq_n_s16(p_lo, 6), vmovl_s8(vget_low_s8(b)));
            const int16x8_t y_hi = vaddq_s16(vshrq_n_s16(p_hi, 6), vmovl_high_s8(b));
            const int8x16_t out_v = vmaxq_s8(
                vcombine_s8(vqmovn_s16(y_lo), vqmovn_s16(y_hi)),
                vdupq_n_s8(-127)
            );
            vst1q_s8(head_in + blk * 16, out_v);
        }

        // ---------------------------------------------------------------------
        // Module 2: L1D-Resident 4-cell LUT Patch-Encoder
        // ---------------------------------------------------------------------
        auto run_4_patches = [&](const uint8_t patch_cells[4][4][4], bool is_corner,
                                 const int16_t* pbias, const int8_t* wproj, const int32_t* bproj,
                                 int8_t* out_sum, int8_t* out_max) noexcept {
            const int16x8_t bias0  = vld1q_s16(pbias + 0);
            const int16x8_t bias1  = vld1q_s16(pbias + 8);
            const int16x8_t bias2  = vld1q_s16(pbias + 16);
            const int16x8_t bias3  = vld1q_s16(pbias + 24);
            const int16x8_t zero16 = vdupq_n_s16(0);
            const int16x8_t c127   = vdupq_n_s16(127);
            const int8x16_t m127   = vdupq_n_s8(-127);

            int16x8_t agg_sum_lo = vdupq_n_s16(0);
            int16x8_t agg_sum_hi = vdupq_n_s16(0);
            int8x16_t agg_max_v  = vdupq_n_s8(-127);

            for (int p = 0; p < 4; ++p) {
                uint32_t i0, i1, i2, i3;
                const int8_t *t0, *t1, *t2, *t3;
                if (is_corner) {
                    i0 = gm.canon_swap12[idx4(cell, patch_cells[p][0])];
                    i1 = idx4(cell, patch_cells[p][1]);
                    i2 = idx4(cell, patch_cells[p][2]);
                    i3 = gm.canon_swap12[idx4(cell, patch_cells[p][3])];
                    t0 = wt.patch_lut[0][i0];
                    t1 = wt.patch_lut[1][i1];
                    t2 = wt.patch_lut[1][i2];
                    t3 = wt.patch_lut[2][i3];
                } else {
                    i0 = idx4(cell, patch_cells[p][0]);
                    i1 = idx4(cell, patch_cells[p][1]);
                    i2 = idx4(cell, patch_cells[p][2]);
                    i3 = idx4(cell, patch_cells[p][3]);
                    t0 = wt.patch_lut[3][i0];
                    t1 = wt.patch_lut[3][i1];
                    t2 = wt.patch_lut[4][i2];
                    t3 = wt.patch_lut[4][i3];
                }

                alignas(16) int8_t patch_act[32];
                const int8x16_t u0l = vld1q_s8(t0 + 0),  u0h = vld1q_s8(t0 + 16);
                const int8x16_t u1l = vld1q_s8(t1 + 0),  u1h = vld1q_s8(t1 + 16);
                const int8x16_t u2l = vld1q_s8(t2 + 0),  u2h = vld1q_s8(t2 + 16);
                const int8x16_t u3l = vld1q_s8(t3 + 0),  u3h = vld1q_s8(t3 + 16);

                auto sum_screlu_8 = [&](int16x8_t v, int16x8_t b) -> int8x8_t {
                    int16x8_t s = vshrq_n_s16(vaddq_s16(v, b), 2);
                    s = vminq_s16(vmaxq_s16(s, zero16), c127);
                    int16x8_t sq = vshrq_n_s16(vmulq_s16(s, s), 7);
                    return vmovn_s16(sq);
                };

                const int16x8_t s0 = vaddq_s16(vaddl_s8(vget_low_s8(u0l), vget_low_s8(u1l)),
                                               vaddl_s8(vget_low_s8(u2l), vget_low_s8(u3l)));
                const int16x8_t s1 = vaddq_s16(vaddl_high_s8(u0l, u1l),
                                               vaddl_high_s8(u2l, u3l));
                const int16x8_t s2 = vaddq_s16(vaddl_s8(vget_low_s8(u0h), vget_low_s8(u1h)),
                                               vaddl_s8(vget_low_s8(u2h), vget_low_s8(u3h)));
                const int16x8_t s3 = vaddq_s16(vaddl_high_s8(u0h, u1h),
                                               vaddl_high_s8(u2h, u3h));

                vst1q_s8(patch_act + 0,  vcombine_s8(sum_screlu_8(s0, bias0), sum_screlu_8(s1, bias1)));
                vst1q_s8(patch_act + 16, vcombine_s8(sum_screlu_8(s2, bias2), sum_screlu_8(s3, bias3)));

                alignas(16) int32_t proj32[PatchProjDim];
                sdot_linear_neon<32, PatchProjDim>(patch_act, wproj, bproj, proj32);

                const int16x8_t p16_lo = vcombine_s16(
                    vqmovn_s32(vshrq_n_s32(vld1q_s32(proj32 + 0), 7)),
                    vqmovn_s32(vshrq_n_s32(vld1q_s32(proj32 + 4), 7))
                );
                if constexpr (PatchProjDim == 8) {
                    const int8x8_t q8 = vmax_s8(vqmovn_s16(p16_lo), vget_low_s8(m127));
                    const int8x16_t q16 = vcombine_s8(q8, q8);
                    agg_sum_lo = vaddq_s16(agg_sum_lo, vmovl_s8(q8));
                    agg_max_v  = vmaxq_s8(agg_max_v, q16);
                } else {
                    const int16x8_t p16_hi = vcombine_s16(
                        vqmovn_s32(vshrq_n_s32(vld1q_s32(proj32 + 8), 7)),
                        vqmovn_s32(vshrq_n_s32(vld1q_s32(proj32 + 12), 7))
                    );
                    const int8x16_t q16 = vmaxq_s8(vcombine_s8(vqmovn_s16(p16_lo), vqmovn_s16(p16_hi)), m127);
                    agg_sum_lo = vaddq_s16(agg_sum_lo, vmovl_s8(vget_low_s8(q16)));
                    agg_sum_hi = vaddq_s16(agg_sum_hi, vmovl_high_s8(q16));
                    agg_max_v  = vmaxq_s8(agg_max_v, q16);
                }
            }

            if constexpr (PatchProjDim == 8) {
                const int8x8_t s8 = vmax_s8(vqmovn_s16(vshrq_n_s16(agg_sum_lo, 2)), vget_low_s8(m127));
                vst1_s8(out_sum, s8);
                vst1_s8(out_max, vget_low_s8(agg_max_v));
            } else {
                const int8x16_t s16 = vmaxq_s8(
                    vcombine_s8(vqmovn_s16(vshrq_n_s16(agg_sum_lo, 2)),
                                vqmovn_s16(vshrq_n_s16(agg_sum_hi, 2))),
                    m127
                );
                vst1q_s8(out_sum, s16);
                vst1q_s8(out_max, agg_max_v);
            }
        };

        run_4_patches(gm.c_patch_cells, true, wt.patch_bias_corner,
                      wt.w_corner_proj, wt.b_corner_proj,
                      head_in + kFmOutDim,
                      head_in + kFmOutDim + PatchProjDim);

        run_4_patches(gm.e_patch_cells, false, wt.patch_bias_edge,
                      wt.w_edge_proj, wt.b_edge_proj,
                      head_in + kFmOutDim + 2 * PatchProjDim,
                      head_in + kFmOutDim + 3 * PatchProjDim);

        // ---------------------------------------------------------------------
        // NEON Kogge-Stone 16 Mobility Features + SDOT Integrated MLP Head
        // ---------------------------------------------------------------------
        extract_mobility_features_16_neon(P, O, head_in + kFmOutDim + kPatchOutDim);

        const int16x8_t zero16 = vdupq_n_s16(0);
        const int16x8_t c127   = vdupq_n_s16(127);
        auto screlu8 = [&](const int32_t* p) -> int8x8_t {
            const int16x8_t q = vcombine_s16(
                vqmovn_s32(vshrq_n_s32(vld1q_s32(p + 0), 7)),
                vqmovn_s32(vshrq_n_s32(vld1q_s32(p + 4), 7))
            );
            const int16x8_t u = vminq_s16(vmaxq_s16(q, zero16), c127);
            return vmovn_s16(vshrq_n_s16(vmulq_s16(u, u), 7));
        };

        alignas(16) int32_t h1_out[32];
        sdot_linear_neon<kHeadInDim, 32>(head_in, wt.w_h1[eo16_blk], wt.b_h1[ply_c], h1_out);

        alignas(16) int8_t h1_act[32];
        vst1q_s8(h1_act + 0,  vcombine_s8(screlu8(h1_out + 0),  screlu8(h1_out + 8)));
        vst1q_s8(h1_act + 16, vcombine_s8(screlu8(h1_out + 16), screlu8(h1_out + 24)));

        alignas(16) int32_t h2_out[16];
        sdot_linear_neon<32, 16>(h1_act, wt.w_h2[ply_c], wt.b_h2[ply_c], h2_out);

        alignas(16) int8_t h2_act[16];
        vst1q_s8(h2_act, vcombine_s8(screlu8(h2_out + 0), screlu8(h2_out + 8)));

        alignas(16) int32_t h3_out[4];
        sdot_linear_neon<16, 4>(h2_act, wt.w_h3[ply_c], wt.b_h3[ply_c], h3_out);

        const int16_t score = static_cast<int16_t>(
            std::clamp<int32_t>(asr32<4>(h3_out[0]), -SCORE_MAX, SCORE_MAX)
        );
        const uint16_t sig = logit_to_sigma(h3_out[1]);
        return EvalOutput{score, sig};
#else
        return evaluate_scalar(P, O, ply);
#endif
    }

    EvalOutput evaluate_scalar(uint64_t P, uint64_t O, int ply) const noexcept {
        const auto& gm      = geom();
        const Weights& wt   = *weights_;
        const int ply_c     = std::clamp(ply, 0, kNumPlies - 1);
        const int eo16_blk  = (ply_c / 8) * 2 + (ply_c & 1);

        uint8_t cell[64];
        board_to_trits_scalar(P, O, cell);

        int8_t head_in[kHeadInDim];

        // Module 1: Quadrant-Local + Global Dyadic-FM
        int16_t s_all[kAtomDim]{};
        int32_t sq_all[kAtomDim]{};
        int8_t  q_vecs[4][kAtomDim]{};

        for (int k = 0; k < 4; ++k) {
            const int8_t* ptrs[9] = {
                wt.emb_corner6[idx6(cell, gm.q_atom_cells[k][0])],
                wt.emb_edge_outer6[idx6(cell, gm.q_atom_cells[k][1])],
                wt.emb_edge_outer6[idx6(cell, gm.q_atom_cells[k][2])],
                wt.emb_edge_mid6[idx6(cell, gm.q_atom_cells[k][3])],
                wt.emb_edge_mid6[idx6(cell, gm.q_atom_cells[k][4])],
                wt.emb_diag5[idx5(cell, gm.q_atom_cells[k][5])],
                wt.emb_subdiag6[idx6(cell, gm.q_atom_cells[k][6])],
                wt.emb_subdiag6[idx6(cell, gm.q_atom_cells[k][7])],
                wt.emb_center5[idx5(cell, gm.q_atom_cells[k][8])]
            };
            int16_t sk[kAtomDim]{};
            int32_t sqk[kAtomDim]{};
            for (int i = 0; i < 9; ++i) {
                for (int d = 0; d < kAtomDim; ++d) {
                    const int16_t v = ptrs[i][d];
                    sk[d]  = static_cast<int16_t>(sk[d] + v);
                    sqk[d] += static_cast<int32_t>(v) * static_cast<int32_t>(v);
                }
            }
            for (int d = 0; d < kAtomDim; ++d) {
                s_all[d]  = static_cast<int16_t>(s_all[d] + sk[d]);
                sq_all[d] += sqk[d];
                const int32_t fm = static_cast<int32_t>(sk[d]) * static_cast<int32_t>(sk[d]) - sqk[d];
                q_vecs[k][d] = clamp_s8_sym(asr32<10>(fm));
            }
        }

        int8_t fm_raw[kFmOutDim];
        for (int d = 0; d < kAtomDim; ++d) {
            const int16_t s = static_cast<int16_t>(q_vecs[0][d] + q_vecs[1][d] + q_vecs[2][d] + q_vecs[3][d]);
            fm_raw[0 + d]  = clamp_s8_sym(asr16<2>(s));
            fm_raw[16 + d] = std::max({q_vecs[0][d], q_vecs[1][d], q_vecs[2][d], q_vecs[3][d]});
            const int32_t fg = static_cast<int32_t>(s_all[d]) * static_cast<int32_t>(s_all[d]) - sq_all[d];
            fm_raw[32 + d] = clamp_s8_sym(asr32<12>(fg));
            fm_raw[48 + d] = clamp_s8_sym(asr16<5>(s_all[d]));
        }

        for (int c = 0; c < kFmOutDim; ++c) {
            const int32_t p = asr16<6>(static_cast<int16_t>(fm_raw[c]) * static_cast<int16_t>(wt.film_gamma[ply_c][c]));
            head_in[c] = clamp_s8_sym(p + static_cast<int32_t>(wt.film_beta[ply_c][c]));
        }

        // Module 2: L1D-Resident 4-cell LUT Patch-Encoder
        auto run_4_patches = [&](const uint8_t patch_cells[4][4][4], bool is_corner,
                                 const int16_t* pbias, const int8_t* wproj, const int32_t* bproj,
                                 int8_t* out_sum, int8_t* out_max) noexcept {
            int16_t agg_sum[PatchProjDim]{};
            int8_t  agg_max[PatchProjDim];
            std::fill_n(agg_max, PatchProjDim, int8_t{-127});

            for (int p = 0; p < 4; ++p) {
                const int8_t *t0, *t1, *t2, *t3;
                if (is_corner) {
                    t0 = wt.patch_lut[0][gm.canon_swap12[idx4(cell, patch_cells[p][0])]];
                    t1 = wt.patch_lut[1][idx4(cell, patch_cells[p][1])];
                    t2 = wt.patch_lut[1][idx4(cell, patch_cells[p][2])];
                    t3 = wt.patch_lut[2][gm.canon_swap12[idx4(cell, patch_cells[p][3])]];
                } else {
                    t0 = wt.patch_lut[3][idx4(cell, patch_cells[p][0])];
                    t1 = wt.patch_lut[3][idx4(cell, patch_cells[p][1])];
                    t2 = wt.patch_lut[4][idx4(cell, patch_cells[p][2])];
                    t3 = wt.patch_lut[4][idx4(cell, patch_cells[p][3])];
                }
                int8_t patch_act[32];
                for (int d = 0; d < 32; ++d) {
                    const int16_t s = static_cast<int16_t>(t0[d] + t1[d] + t2[d] + t3[d] + pbias[d]);
                    const int16_t a = clamp_u7(asr16<2>(s));
                    patch_act[d] = static_cast<int8_t>((a * a) >> 7);
                }

                int32_t proj32[PatchProjDim];
                sdot_linear_scalar<32, PatchProjDim>(patch_act, wproj, bproj, proj32);

                for (int d = 0; d < PatchProjDim; ++d) {
                    const int8_t q = clamp_s8_sym(asr32<7>(proj32[d]));
                    agg_sum[d] = static_cast<int16_t>(agg_sum[d] + q);
                    if (q > agg_max[d]) agg_max[d] = q;
                }
            }

            for (int d = 0; d < PatchProjDim; ++d) {
                out_sum[d] = clamp_s8_sym(asr16<2>(agg_sum[d]));
                out_max[d] = agg_max[d];
            }
        };

        run_4_patches(gm.c_patch_cells, true, wt.patch_bias_corner,
                      wt.w_corner_proj, wt.b_corner_proj,
                      head_in + kFmOutDim,
                      head_in + kFmOutDim + PatchProjDim);

        run_4_patches(gm.e_patch_cells, false, wt.patch_bias_edge,
                      wt.w_edge_proj, wt.b_edge_proj,
                      head_in + kFmOutDim + 2 * PatchProjDim,
                      head_in + kFmOutDim + 3 * PatchProjDim);

        extract_mobility_features_16_scalar(P, O, head_in + kFmOutDim + kPatchOutDim);

        int32_t h1_out[32];
        sdot_linear_scalar<kHeadInDim, 32>(head_in, wt.w_h1[eo16_blk], wt.b_h1[ply_c], h1_out);

        int8_t h1_act[32];
        for (int i = 0; i < 32; ++i) {
            const int32_t u = clamp_u7(asr32<7>(h1_out[i]));
            h1_act[i] = static_cast<int8_t>((u * u) >> 7);
        }

        int32_t h2_out[16];
        sdot_linear_scalar<32, 16>(h1_act, wt.w_h2[ply_c], wt.b_h2[ply_c], h2_out);

        int8_t h2_act[16];
        for (int i = 0; i < 16; ++i) {
            const int32_t u = clamp_u7(asr32<7>(h2_out[i]));
            h2_act[i] = static_cast<int8_t>((u * u) >> 7);
        }

        int32_t h3_out[4];
        sdot_linear_scalar<16, 4>(h2_act, wt.w_h3[ply_c], wt.b_h3[ply_c], h3_out);

        const int16_t score = static_cast<int16_t>(
            std::clamp<int32_t>(asr32<4>(h3_out[0]), -SCORE_MAX, SCORE_MAX)
        );
        const uint16_t sig = logit_to_sigma(h3_out[1]);
        return EvalOutput{score, sig};
    }

    static GeometryTables build_geometry() noexcept {
        GeometryTables gm{};
        auto c = [](int r, int col) constexpr -> uint8_t {
            return static_cast<uint8_t>(r * 8 + col);
        };

        // Q0 9 atoms (exact D4 quadrant-equivariant layout)
        const uint8_t q0_atoms[9][6] = {
            {c(0,0), c(0,1), c(1,0), c(1,1), c(0,2), c(2,0)}, // Corner6 (6)
            {c(0,0), c(0,1), c(0,2), c(0,3), c(1,1), c(1,2)}, // EdgeOuter6_h (6)
            {c(0,0), c(1,0), c(2,0), c(3,0), c(1,1), c(2,1)}, // EdgeOuter6_v (6)
            {c(0,2), c(0,3), c(1,2), c(1,3), c(2,2), c(2,3)}, // EdgeMid6_h (6)
            {c(2,0), c(3,0), c(2,1), c(3,1), c(2,2), c(3,2)}, // EdgeMid6_v (6)
            {c(0,0), c(1,1), c(2,2), c(3,3), c(4,4), 0     }, // Diag5 (5)
            {c(0,1), c(1,2), c(2,3), c(3,4), c(0,2), c(1,3)}, // SubDiag6_h (6)
            {c(1,0), c(2,1), c(3,2), c(4,3), c(2,0), c(3,1)}, // SubDiag6_v (6)
            {c(2,2), c(2,3), c(3,2), c(3,3), c(1,1), 0     }  // CenterBlock5 (5)
        };
        const int atom_len[9] = {6, 6, 6, 6, 6, 5, 6, 6, 5};
        for (int rot = 0; rot < 4; ++rot) {
            for (int a = 0; a < 9; ++a) {
                for (int i = 0; i < atom_len[a]; ++i) {
                    gm.q_atom_cells[rot][a][i] = static_cast<uint8_t>(d4_sq(q0_atoms[a][i], rot));
                }
            }
        }

        // 4x4 Corner patch base (rot = 0) split into four 2x2 blocks
        const uint8_t c0[4][4] = {
            {c(0,0), c(0,1), c(1,0), c(1,1)}, // Table 0 (outer 2x2)
            {c(0,2), c(0,3), c(1,2), c(1,3)}, // Table 1 (adj h)
            {c(2,0), c(3,0), c(2,1), c(3,1)}, // Table 1 (adj v)
            {c(2,2), c(2,3), c(3,2), c(3,3)}  // Table 2 (inner 2x2)
        };
        // 2x8 Edge patch base (rot = 0) split into four 2x2 blocks
        const uint8_t e0[4][4] = {
            {c(0,0), c(0,1), c(1,0), c(1,1)}, // Table 3 (outer L)
            {c(0,7), c(0,6), c(1,7), c(1,6)}, // Table 3 (outer R)
            {c(0,2), c(0,3), c(1,2), c(1,3)}, // Table 4 (mid L)
            {c(0,5), c(0,4), c(1,5), c(1,4)}  // Table 4 (mid R)
        };
        for (int rot = 0; rot < 4; ++rot) {
            for (int b = 0; b < 4; ++b) {
                for (int i = 0; i < 4; ++i) {
                    gm.c_patch_cells[rot][b][i] = static_cast<uint8_t>(d4_sq(c0[b][i], rot));
                    gm.e_patch_cells[rot][b][i] = static_cast<uint8_t>(d4_sq(e0[b][i], rot));
                }
            }
        }

        for (int s = 0; s < 81; ++s) {
            const int d0 = s % 3;
            const int d1 = (s / 3) % 3;
            const int d2 = (s / 9) % 3;
            const int d3 = (s / 27) % 3;
            const int m  = d0 + d2 * 3 + d1 * 9 + d3 * 27;
            gm.canon_swap12[s] = static_cast<uint8_t>(std::min(s, m));
        }

        return gm;
    }

    std::shared_ptr<const Weights> weights_;
};

} // namespace p2c::eval
