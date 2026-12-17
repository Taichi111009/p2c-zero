#pragma once

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <random>
#include <thread>
#include <vector>

#if defined(__ARM_NEON) || defined(__aarch64__)
#include <arm_neon.h>
#endif

namespace p2c::train {

// =============================================================================
// Fast batched SGEMM kernels for small table-completion MLPs (L1d-resident)
//   - ARM64 NEON 4x8 tiled micro-kernel (vfmaq_laneq_f32 / vfmaq_n_f32)
//   - Portable x86 / scalar fallback
// =============================================================================
namespace mlp_gemm {

// C[M x N] = bias[N] + A[M x K] * B[N x K]^T
inline void gemm_nt_add_bias_scalar(int M, int N, int K,
                                    const float* __restrict A,
                                    const float* __restrict B,
                                    const float* __restrict bias,
                                    float* __restrict C) noexcept {
    for (int m = 0; m < M; ++m) {
        const float* a_row = A + static_cast<size_t>(m) * K;
        float* c_row       = C + static_cast<size_t>(m) * N;
        for (int n = 0; n < N; ++n) {
            const float* b_row = B + static_cast<size_t>(n) * K;
            float acc = bias ? bias[n] : 0.0f;
            for (int k = 0; k < K; ++k) {
                acc += a_row[k] * b_row[k];
            }
            c_row[n] = acc;
        }
    }
}

// C[M x N] = A[M x K] * B[K x N]
inline void gemm_nn_scalar(int M, int N, int K,
                           const float* __restrict A,
                           const float* __restrict B,
                           float* __restrict C) noexcept {
    std::memset(C, 0, static_cast<size_t>(M) * static_cast<size_t>(N) * sizeof(float));
    for (int m = 0; m < M; ++m) {
        const float* a_row = A + static_cast<size_t>(m) * K;
        float* c_row       = C + static_cast<size_t>(m) * N;
        for (int k = 0; k < K; ++k) {
            const float av     = a_row[k];
            const float* b_row = B + static_cast<size_t>(k) * N;
            for (int n = 0; n < N; ++n) {
                c_row[n] += av * b_row[n];
            }
        }
    }
}

// C[M x N] += A[K x M]^T * B[K x N]
inline void gemm_tn_accum_scalar(int M, int N, int K,
                                 const float* __restrict A,
                                 const float* __restrict B,
                                 float* __restrict C) noexcept {
    for (int k = 0; k < K; ++k) {
        const float* a_row = A + static_cast<size_t>(k) * M;
        const float* b_row = B + static_cast<size_t>(k) * N;
        for (int m = 0; m < M; ++m) {
            const float av = a_row[m];
            float* c_row   = C + static_cast<size_t>(m) * N;
            for (int n = 0; n < N; ++n) {
                c_row[n] += av * b_row[n];
            }
        }
    }
}

#if defined(__ARM_NEON) || defined(__aarch64__)

// 4x8 NEON tiled C[M x N] = (bias ? bias[N] : 0) + A[M x K] * B[K x N]
inline void gemm_nn_bias_neon(int M, int N, int K,
                              const float* __restrict A,
                              const float* __restrict B,
                              const float* __restrict bias,
                              float* __restrict C) noexcept {
    int m = 0;
    for (; m + 4 <= M; m += 4) {
        const float* a0 = A + static_cast<size_t>(m + 0) * K;
        const float* a1 = A + static_cast<size_t>(m + 1) * K;
        const float* a2 = A + static_cast<size_t>(m + 2) * K;
        const float* a3 = A + static_cast<size_t>(m + 3) * K;
        float* c0       = C + static_cast<size_t>(m + 0) * N;
        float* c1       = C + static_cast<size_t>(m + 1) * N;
        float* c2       = C + static_cast<size_t>(m + 2) * N;
        float* c3       = C + static_cast<size_t>(m + 3) * N;

        int n = 0;
        for (; n + 8 <= N; n += 8) {
            float32x4_t s00 = bias ? vld1q_f32(bias + n)     : vdupq_n_f32(0.0f);
            float32x4_t s01 = bias ? vld1q_f32(bias + n + 4) : vdupq_n_f32(0.0f);
            float32x4_t s10 = s00, s11 = s01;
            float32x4_t s20 = s00, s21 = s01;
            float32x4_t s30 = s00, s31 = s01;

            int k = 0;
            for (; k + 4 <= K; k += 4) {
                const float32x4_t va0 = vld1q_f32(a0 + k);
                const float32x4_t va1 = vld1q_f32(a1 + k);
                const float32x4_t va2 = vld1q_f32(a2 + k);
                const float32x4_t va3 = vld1q_f32(a3 + k);

                const float* bk0 = B + static_cast<size_t>(k + 0) * N + n;
                const float32x4_t b00 = vld1q_f32(bk0);
                const float32x4_t b01 = vld1q_f32(bk0 + 4);
                s00 = vfmaq_laneq_f32(s00, b00, va0, 0);
                s01 = vfmaq_laneq_f32(s01, b01, va0, 0);
                s10 = vfmaq_laneq_f32(s10, b00, va1, 0);
                s11 = vfmaq_laneq_f32(s11, b01, va1, 0);
                s20 = vfmaq_laneq_f32(s20, b00, va2, 0);
                s21 = vfmaq_laneq_f32(s21, b01, va2, 0);
                s30 = vfmaq_laneq_f32(s30, b00, va3, 0);
                s31 = vfmaq_laneq_f32(s31, b01, va3, 0);

                const float* bk1 = B + static_cast<size_t>(k + 1) * N + n;
                const float32x4_t b10 = vld1q_f32(bk1);
                const float32x4_t b11 = vld1q_f32(bk1 + 4);
                s00 = vfmaq_laneq_f32(s00, b10, va0, 1);
                s01 = vfmaq_laneq_f32(s01, b11, va0, 1);
                s10 = vfmaq_laneq_f32(s10, b10, va1, 1);
                s11 = vfmaq_laneq_f32(s11, b11, va1, 1);
                s20 = vfmaq_laneq_f32(s20, b10, va2, 1);
                s21 = vfmaq_laneq_f32(s21, b11, va2, 1);
                s30 = vfmaq_laneq_f32(s30, b10, va3, 1);
                s31 = vfmaq_laneq_f32(s31, b11, va3, 1);

                const float* bk2 = B + static_cast<size_t>(k + 2) * N + n;
                const float32x4_t b20 = vld1q_f32(bk2);
                const float32x4_t b21 = vld1q_f32(bk2 + 4);
                s00 = vfmaq_laneq_f32(s00, b20, va0, 2);
                s01 = vfmaq_laneq_f32(s01, b21, va0, 2);
                s10 = vfmaq_laneq_f32(s10, b20, va1, 2);
                s11 = vfmaq_laneq_f32(s11, b21, va1, 2);
                s20 = vfmaq_laneq_f32(s20, b20, va2, 2);
                s21 = vfmaq_laneq_f32(s21, b21, va2, 2);
                s30 = vfmaq_laneq_f32(s30, b20, va3, 2);
                s31 = vfmaq_laneq_f32(s31, b21, va3, 2);

                const float* bk3 = B + static_cast<size_t>(k + 3) * N + n;
                const float32x4_t b30 = vld1q_f32(bk3);
                const float32x4_t b31 = vld1q_f32(bk3 + 4);
                s00 = vfmaq_laneq_f32(s00, b30, va0, 3);
                s01 = vfmaq_laneq_f32(s01, b31, va0, 3);
                s10 = vfmaq_laneq_f32(s10, b30, va1, 3);
                s11 = vfmaq_laneq_f32(s11, b31, va1, 3);
                s20 = vfmaq_laneq_f32(s20, b30, va2, 3);
                s21 = vfmaq_laneq_f32(s21, b31, va2, 3);
                s30 = vfmaq_laneq_f32(s30, b30, va3, 3);
                s31 = vfmaq_laneq_f32(s31, b31, va3, 3);
            }
            for (; k < K; ++k) {
                const float* bk = B + static_cast<size_t>(k) * N + n;
                const float32x4_t b0 = vld1q_f32(bk);
                const float32x4_t b1 = vld1q_f32(bk + 4);
                s00 = vfmaq_n_f32(s00, b0, a0[k]);
                s01 = vfmaq_n_f32(s01, b1, a0[k]);
                s10 = vfmaq_n_f32(s10, b0, a1[k]);
                s11 = vfmaq_n_f32(s11, b1, a1[k]);
                s20 = vfmaq_n_f32(s20, b0, a2[k]);
                s21 = vfmaq_n_f32(s21, b1, a2[k]);
                s30 = vfmaq_n_f32(s30, b0, a3[k]);
                s31 = vfmaq_n_f32(s31, b1, a3[k]);
            }
            vst1q_f32(c0 + n, s00);
            vst1q_f32(c0 + n + 4, s01);
            vst1q_f32(c1 + n, s10);
            vst1q_f32(c1 + n + 4, s11);
            vst1q_f32(c2 + n, s20);
            vst1q_f32(c2 + n + 4, s21);
            vst1q_f32(c3 + n, s30);
            vst1q_f32(c3 + n + 4, s31);
        }
        for (; n < N; ++n) {
            float v0 = bias ? bias[n] : 0.0f;
            float v1 = v0, v2 = v0, v3 = v0;
            for (int k = 0; k < K; ++k) {
                const float bv = B[static_cast<size_t>(k) * N + n];
                v0 += a0[k] * bv;
                v1 += a1[k] * bv;
                v2 += a2[k] * bv;
                v3 += a3[k] * bv;
            }
            c0[n] = v0;
            c1[n] = v1;
            c2[n] = v2;
            c3[n] = v3;
        }
    }
    for (; m < M; ++m) {
        const float* a_row = A + static_cast<size_t>(m) * K;
        float* c_row       = C + static_cast<size_t>(m) * N;
        for (int n = 0; n < N; ++n) {
            float acc = bias ? bias[n] : 0.0f;
            for (int k = 0; k < K; ++k) {
                acc += a_row[k] * B[static_cast<size_t>(k) * N + n];
            }
            c_row[n] = acc;
        }
    }
}

// 4x8 NEON tiled C[M x N] += A[K x M]^T * B[K x N]
inline void gemm_tn_accum_neon(int M, int N, int K,
                               const float* __restrict A,
                               const float* __restrict B,
                               float* __restrict C) noexcept {
    int m = 0;
    for (; m + 4 <= M; m += 4) {
        float* c0 = C + static_cast<size_t>(m + 0) * N;
        float* c1 = C + static_cast<size_t>(m + 1) * N;
        float* c2 = C + static_cast<size_t>(m + 2) * N;
        float* c3 = C + static_cast<size_t>(m + 3) * N;

        int n = 0;
        for (; n + 8 <= N; n += 8) {
            float32x4_t s00 = vld1q_f32(c0 + n);
            float32x4_t s01 = vld1q_f32(c0 + n + 4);
            float32x4_t s10 = vld1q_f32(c1 + n);
            float32x4_t s11 = vld1q_f32(c1 + n + 4);
            float32x4_t s20 = vld1q_f32(c2 + n);
            float32x4_t s21 = vld1q_f32(c2 + n + 4);
            float32x4_t s30 = vld1q_f32(c3 + n);
            float32x4_t s31 = vld1q_f32(c3 + n + 4);

            for (int k = 0; k < K; ++k) {
                const float32x4_t va = vld1q_f32(A + static_cast<size_t>(k) * M + m);
                const float* bk      = B + static_cast<size_t>(k) * N + n;
                const float32x4_t b0 = vld1q_f32(bk);
                const float32x4_t b1 = vld1q_f32(bk + 4);
                s00 = vfmaq_laneq_f32(s00, b0, va, 0);
                s01 = vfmaq_laneq_f32(s01, b1, va, 0);
                s10 = vfmaq_laneq_f32(s10, b0, va, 1);
                s11 = vfmaq_laneq_f32(s11, b1, va, 1);
                s20 = vfmaq_laneq_f32(s20, b0, va, 2);
                s21 = vfmaq_laneq_f32(s21, b1, va, 2);
                s30 = vfmaq_laneq_f32(s30, b0, va, 3);
                s31 = vfmaq_laneq_f32(s31, b1, va, 3);
            }
            vst1q_f32(c0 + n, s00);
            vst1q_f32(c0 + n + 4, s01);
            vst1q_f32(c1 + n, s10);
            vst1q_f32(c1 + n + 4, s11);
            vst1q_f32(c2 + n, s20);
            vst1q_f32(c2 + n + 4, s21);
            vst1q_f32(c3 + n, s30);
            vst1q_f32(c3 + n + 4, s31);
        }
        for (; n < N; ++n) {
            float v0 = c0[n], v1 = c1[n], v2 = c2[n], v3 = c3[n];
            for (int k = 0; k < K; ++k) {
                const float* ak = A + static_cast<size_t>(k) * M + m;
                const float bv  = B[static_cast<size_t>(k) * N + n];
                v0 += ak[0] * bv;
                v1 += ak[1] * bv;
                v2 += ak[2] * bv;
                v3 += ak[3] * bv;
            }
            c0[n] = v0;
            c1[n] = v1;
            c2[n] = v2;
            c3[n] = v3;
        }
    }
    for (; m < M; ++m) {
        float* c_row = C + static_cast<size_t>(m) * N;
        for (int k = 0; k < K; ++k) {
            const float av     = A[static_cast<size_t>(k) * M + m];
            const float* b_row = B + static_cast<size_t>(k) * N;
            for (int n = 0; n < N; ++n) {
                c_row[n] += av * b_row[n];
            }
        }
    }
}

#endif // defined(__ARM_NEON) || defined(__aarch64__)

inline void gemm_nt_add_bias(int M, int N, int K,
                             const float* __restrict A,
                             const float* __restrict B,
                             const float* __restrict bias,
                             float* __restrict C,
                             std::vector<float>& scratch_bt) {
#if defined(__ARM_NEON) || defined(__aarch64__)
    const size_t need = static_cast<size_t>(K) * static_cast<size_t>(N);
    if (scratch_bt.size() < need) scratch_bt.resize(need);
    float* bt = scratch_bt.data();
    for (int n = 0; n < N; ++n) {
        const float* b_row = B + static_cast<size_t>(n) * K;
        for (int k = 0; k < K; ++k) {
            bt[static_cast<size_t>(k) * N + n] = b_row[k];
        }
    }
    gemm_nn_bias_neon(M, N, K, A, bt, bias, C);
#else
    (void)scratch_bt;
    gemm_nt_add_bias_scalar(M, N, K, A, B, bias, C);
#endif
}

inline void gemm_nn(int M, int N, int K,
                    const float* __restrict A,
                    const float* __restrict B,
                    float* __restrict C) noexcept {
#if defined(__ARM_NEON) || defined(__aarch64__)
    gemm_nn_bias_neon(M, N, K, A, B, nullptr, C);
#else
    gemm_nn_scalar(M, N, K, A, B, C);
#endif
}

inline void gemm_tn_accum(int M, int N, int K,
                          const float* __restrict A,
                          const float* __restrict B,
                          float* __restrict C) noexcept {
#if defined(__ARM_NEON) || defined(__aarch64__)
    gemm_tn_accum_neon(M, N, K, A, B, C);
#else
    gemm_tn_accum_scalar(M, N, K, A, B, C);
#endif
}

} // namespace mlp_gemm

// =============================================================================
// Phase E15-B: Small 26 -> H -> H -> 1 Table-Completion MLP
// =============================================================================
struct PatternCompletionMLP {
    static constexpr int   kInDim       = 26;
    static constexpr int   kBoardFeat   = 20;
    static constexpr int   kStageFeat   = 6;
    static constexpr int   kBatchSize   = 256;
    static constexpr float kLeakyAlpha  = 0.01f;
    static constexpr float kHuberDelta  = 2.0f;
    static constexpr float kClipNorm    = 5.0f;
    static constexpr float kAdamBeta1   = 0.9f;
    static constexpr float kAdamBeta2   = 0.999f;
    static constexpr float kAdamEps     = 1.0e-8f;
    static constexpr float kWeightDecay = 1.0e-4f;
    static constexpr float kLrStart     = 3.0e-3f;
    static constexpr float kLrEnd       = 1.5e-4f;

    int H = 48;

    // Weights: W1 [H x 26], b1 [H], W2 [H x H], b2 [H], W3 [H], b3 [1]
    std::vector<float> W1, b1, W2, b2, W3;
    float b3 = 0.0f;

    // Adam moments
    std::vector<float> mW1, vW1, mb1, vb1;
    std::vector<float> mW2, vW2, mb2, vb2;
    std::vector<float> mW3, vW3;
    float mb3 = 0.0f, vb3 = 0.0f;
    uint32_t step = 0u;

    // Reusable forward/backward scratch buffers (avoid per-batch allocations)
    std::vector<float> z1, h1, z2, h2, y_pred;
    std::vector<float> dz2, dh1, dz1;
    std::vector<float> gW1, gb1, gW2, gb2, gW3;
    float gb3 = 0.0f;
    std::vector<float> scratch_bt;
    std::vector<float> W1_t, W2_t;

    void init(int hidden_dim, uint64_t seed) {
        H = std::max(4, hidden_dim);
        const size_t sz1 = static_cast<size_t>(H) * kInDim;
        const size_t sz2 = static_cast<size_t>(H) * static_cast<size_t>(H);
        const size_t szH = static_cast<size_t>(H);

        W1.assign(sz1, 0.0f); b1.assign(szH, 0.0f);
        W2.assign(sz2, 0.0f); b2.assign(szH, 0.0f);
        W3.assign(szH, 0.0f); b3 = 0.0f;

        mW1.assign(sz1, 0.0f); vW1.assign(sz1, 0.0f);
        mb1.assign(szH, 0.0f); vb1.assign(szH, 0.0f);
        mW2.assign(sz2, 0.0f); vW2.assign(sz2, 0.0f);
        mb2.assign(szH, 0.0f); vb2.assign(szH, 0.0f);
        mW3.assign(szH, 0.0f); vW3.assign(szH, 0.0f);
        mb3 = 0.0f; vb3 = 0.0f;
        step = 0u;

        gW1.assign(sz1, 0.0f); gb1.assign(szH, 0.0f);
        gW2.assign(sz2, 0.0f); gb2.assign(szH, 0.0f);
        gW3.assign(szH, 0.0f); gb3 = 0.0f;

        std::mt19937_64 rng(seed);
        std::normal_distribution<float> d1(0.0f, std::sqrt(2.0f / static_cast<float>(kInDim)));
        std::normal_distribution<float> d2(0.0f, std::sqrt(2.0f / static_cast<float>(H)));
        std::normal_distribution<float> d3(0.0f, std::sqrt(1.0f / static_cast<float>(H)) * 0.5f);
        for (float& v : W1) v = d1(rng);
        for (float& v : W2) v = d2(rng);
        for (float& v : W3) v = d3(rng);
    }

    static inline void encode_board_state(uint32_t raw_state, int num_cells, float out20[kBoardFeat]) noexcept {
        std::memset(out20, 0, sizeof(float) * kBoardFeat);
        uint32_t tmp = raw_state;
        for (int i = 0; i < num_cells; ++i) {
            const uint32_t t = tmp % 3u;
            tmp /= 3u;
            if (t == 0u)      out20[2 * i]     = 1.0f; // self
            else if (t == 2u) out20[2 * i + 1] = 1.0f; // opp (empty -> 0,0)
        }
    }

    static inline void encode_stage(int st, int n_stages, float out6[kStageFeat]) noexcept {
        constexpr float kPi = 3.14159265358979323846f;
        const float p = static_cast<float>(st) / static_cast<float>(std::max(1, n_stages - 1));
        out6[0] = p;
        out6[1] = p * p;
        out6[2] = std::sin(kPi * p);
        out6[3] = std::cos(kPi * p);
        out6[4] = ((st & 1) == 0) ? 1.0f : 0.0f;
        out6[5] = ((st & 1) != 0) ? 1.0f : 0.0f;
    }

    void ensure_batch_buffers(int B) {
        const size_t bH = static_cast<size_t>(B) * static_cast<size_t>(H);
        if (z1.size() < bH) {
            z1.resize(bH);
            h1.resize(bH);
            z2.resize(bH);
            h2.resize(bH);
            dz2.resize(bH);
            dh1.resize(bH);
            dz1.resize(bH);
        }
        if (y_pred.size() < static_cast<size_t>(B)) {
            y_pred.resize(static_cast<size_t>(B));
        }
    }

    // Pre-transpose W1 [H x kInDim] -> W1_t [kInDim x H] and W2 [H x H] -> W2_t [H x H]
    // once before the baking loop so ARM64 NEON avoids per-batch transposes.
    void prepare_baked_weights() {
        const size_t sz1 = static_cast<size_t>(kInDim) * static_cast<size_t>(H);
        const size_t sz2 = static_cast<size_t>(H) * static_cast<size_t>(H);
        W1_t.resize(sz1);
        W2_t.resize(sz2);
        for (int n = 0; n < H; ++n) {
            const float* w1_row = W1.data() + static_cast<size_t>(n) * kInDim;
            for (int k = 0; k < kInDim; ++k) {
                W1_t[static_cast<size_t>(k) * H + n] = w1_row[k];
            }
            const float* w2_row = W2.data() + static_cast<size_t>(n) * H;
            for (int k = 0; k < H; ++k) {
                W2_t[static_cast<size_t>(k) * H + n] = w2_row[k];
            }
        }
    }

    void forward_batch_pretransposed(const float* X, int B) {
#if defined(__ARM_NEON) || defined(__aarch64__)
        ensure_batch_buffers(B);
        const size_t bH = static_cast<size_t>(B) * static_cast<size_t>(H);

        mlp_gemm::gemm_nn_bias_neon(B, H, kInDim, X, W1_t.data(), b1.data(), z1.data());
        for (size_t i = 0u; i < bH; ++i) {
            const float v = z1[i];
            h1[i] = (v > 0.0f) ? v : (kLeakyAlpha * v);
        }

        mlp_gemm::gemm_nn_bias_neon(B, H, H, h1.data(), W2_t.data(), b2.data(), z2.data());
        for (size_t i = 0u; i < bH; ++i) {
            const float v = z2[i];
            h2[i] = (v > 0.0f) ? v : (kLeakyAlpha * v);
        }

        for (int b = 0; b < B; ++b) {
            const float* hr = h2.data() + static_cast<size_t>(b) * static_cast<size_t>(H);
            float acc = b3;
            for (int j = 0; j < H; ++j) {
                acc += hr[j] * W3[static_cast<size_t>(j)];
            }
            y_pred[static_cast<size_t>(b)] = acc;
        }
#else
        forward_batch(X, B);
#endif
    }

    // Forward pass on X [B x 26] -> y_pred [B]
    void forward_batch(const float* X, int B) {
        ensure_batch_buffers(B);
        const size_t bH = static_cast<size_t>(B) * static_cast<size_t>(H);

        // Layer 1: z1 = X * W1^T + b1, h1 = LeakyReLU(z1)
        mlp_gemm::gemm_nt_add_bias(B, H, kInDim, X, W1.data(), b1.data(), z1.data(), scratch_bt);
        for (size_t i = 0u; i < bH; ++i) {
            const float v = z1[i];
            h1[i] = (v > 0.0f) ? v : (kLeakyAlpha * v);
        }

        // Layer 2: z2 = h1 * W2^T + b2, h2 = LeakyReLU(z2)
        mlp_gemm::gemm_nt_add_bias(B, H, H, h1.data(), W2.data(), b2.data(), z2.data(), scratch_bt);
        for (size_t i = 0u; i < bH; ++i) {
            const float v = z2[i];
            h2[i] = (v > 0.0f) ? v : (kLeakyAlpha * v);
        }

        // Output layer: y = h2 * W3 + b3
        for (int b = 0; b < B; ++b) {
            const float* hr = h2.data() + static_cast<size_t>(b) * static_cast<size_t>(H);
            float acc = b3;
            for (int j = 0; j < H; ++j) {
                acc += hr[j] * W3[static_cast<size_t>(j)];
            }
            y_pred[static_cast<size_t>(b)] = acc;
        }
    }

    // Compute weighted Huber loss and parameter gradients for batch X [B x 26], targets [B], weights [B].
    // Returns mean weighted Huber loss over the batch.
    float forward_backward_batch(const float* X, const float* targets, const float* weights, int B) {
        forward_batch(X, B);

        std::fill(gW1.begin(), gW1.end(), 0.0f);
        std::fill(gb1.begin(), gb1.end(), 0.0f);
        std::fill(gW2.begin(), gW2.end(), 0.0f);
        std::fill(gb2.begin(), gb2.end(), 0.0f);
        std::fill(gW3.begin(), gW3.end(), 0.0f);
        gb3 = 0.0f;

        const float inv_B = 1.0f / static_cast<float>(std::max(1, B));
        float total_loss = 0.0f;

        // Output layer gradient -> dz2
        for (int b = 0; b < B; ++b) {
            const float e  = y_pred[static_cast<size_t>(b)] - targets[b];
            const float ae = std::abs(e);
            const float w  = weights[b];
            const float l  = (ae <= kHuberDelta) ? (0.5f * e * e) : (kHuberDelta * (ae - 0.5f * kHuberDelta));
            total_loss += w * l;

            const float dy = w * inv_B * std::clamp(e, -kHuberDelta, kHuberDelta);
            gb3 += dy;

            const float* h2r = h2.data() + static_cast<size_t>(b) * static_cast<size_t>(H);
            const float* z2r = z2.data() + static_cast<size_t>(b) * static_cast<size_t>(H);
            float* dz2r      = dz2.data() + static_cast<size_t>(b) * static_cast<size_t>(H);
            for (int j = 0; j < H; ++j) {
                gW3[static_cast<size_t>(j)] += dy * h2r[j];
                const float dh2 = dy * W3[static_cast<size_t>(j)];
                const float d2  = (z2r[j] > 0.0f) ? dh2 : (kLeakyAlpha * dh2);
                dz2r[j] = d2;
                gb2[static_cast<size_t>(j)] += d2;
            }
        }

        // Layer 2 backward: gW2 += dz2^T * h1, dh1 = dz2 * W2
        mlp_gemm::gemm_tn_accum(H, H, B, dz2.data(), h1.data(), gW2.data());
        mlp_gemm::gemm_nn(B, H, H, dz2.data(), W2.data(), dh1.data());

        // LeakyReLU backward for layer 1 -> dz1, gb1
        for (int b = 0; b < B; ++b) {
            const float* z1r  = z1.data()  + static_cast<size_t>(b) * static_cast<size_t>(H);
            const float* dh1r = dh1.data() + static_cast<size_t>(b) * static_cast<size_t>(H);
            float* dz1r       = dz1.data() + static_cast<size_t>(b) * static_cast<size_t>(H);
            for (int j = 0; j < H; ++j) {
                const float d1 = (z1r[j] > 0.0f) ? dh1r[j] : (kLeakyAlpha * dh1r[j]);
                dz1r[j] = d1;
                gb1[static_cast<size_t>(j)] += d1;
            }
        }

        // Layer 1 backward: gW1 += dz1^T * X
        mlp_gemm::gemm_tn_accum(H, kInDim, B, dz1.data(), X, gW1.data());

        return total_loss * inv_B;
    }

    void adam_step(float lr) noexcept {
        // Global L2 gradient norm clipping at kClipNorm
        double sq_norm = static_cast<double>(gb3) * static_cast<double>(gb3);
        for (float g : gW1) sq_norm += static_cast<double>(g) * static_cast<double>(g);
        for (float g : gb1) sq_norm += static_cast<double>(g) * static_cast<double>(g);
        for (float g : gW2) sq_norm += static_cast<double>(g) * static_cast<double>(g);
        for (float g : gb2) sq_norm += static_cast<double>(g) * static_cast<double>(g);
        for (float g : gW3) sq_norm += static_cast<double>(g) * static_cast<double>(g);

        const float norm = static_cast<float>(std::sqrt(sq_norm));
        const float g_scale = (norm > kClipNorm) ? (kClipNorm / norm) : 1.0f;

        ++step;
        const float bc1 = 1.0f - std::pow(kAdamBeta1, static_cast<float>(std::min<uint32_t>(step, 1000u)));
        const float bc2 = 1.0f - std::pow(kAdamBeta2, static_cast<float>(std::min<uint32_t>(step, 10000u)));
        const float inv_bc1 = 1.0f / bc1;
        const float inv_bc2 = 1.0f / bc2;

        auto upd = [&](float& p, float& m, float& v, float g_raw, float wd) noexcept {
            const float g = g_raw * g_scale;
            m = kAdamBeta1 * m + (1.0f - kAdamBeta1) * g;
            v = kAdamBeta2 * v + (1.0f - kAdamBeta2) * g * g;
            const float mhat = m * inv_bc1;
            const float vhat = v * inv_bc2;
            p = p * (1.0f - lr * wd) - lr * mhat / (std::sqrt(vhat) + kAdamEps);
        };

        for (size_t i = 0u; i < W1.size(); ++i) upd(W1[i], mW1[i], vW1[i], gW1[i], kWeightDecay);
        for (size_t i = 0u; i < b1.size(); ++i) upd(b1[i], mb1[i], vb1[i], gb1[i], 0.0f);
        for (size_t i = 0u; i < W2.size(); ++i) upd(W2[i], mW2[i], vW2[i], gW2[i], kWeightDecay);
        for (size_t i = 0u; i < b2.size(); ++i) upd(b2[i], mb2[i], vb2[i], gb2[i], 0.0f);
        for (size_t i = 0u; i < W3.size(); ++i) upd(W3[i], mW3[i], vW3[i], gW3[i], kWeightDecay);
        upd(b3, mb3, vb3, gb3, 0.0f);
    }
};

// =============================================================================
// Per-pattern-type training & baking orchestrator (thread-pool work queue)
// =============================================================================
struct MlpCompleteResult {
    std::vector<float> w_mlp;       // [n_stages * C_c] baked predictions (filled for large types with n <= taper_hi)
    size_t             train_rows = 0u;
    size_t             baked_rows = 0u;
};

template <typename EvalT, typename HierMapT>
inline MlpCompleteResult train_and_bake_table_mlps(
    const HierMapT& hmap,
    const std::vector<float>& w_folded,       // [n_stages * C_c]
    const std::vector<uint32_t>& child_obs,   // [n_stages * C_c]
    int n_stages,
    int hidden_dim,
    int epochs,
    int min_obs,
    uint32_t taper_hi,
    int n_threads,
    uint64_t seed)
{
    const auto& tbl = EvalT::tables();
    const size_t C_c = static_cast<size_t>(hmap.C_c);

    MlpCompleteResult res{};
    res.w_mlp = w_folded; // default fallback = w_folded for small types & n > taper_hi

    // Collect large pattern types (num_cells >= 9) and sort by canonical state count descending
    struct TypeJob {
        int      tid;
        uint32_t canon_off;
        uint32_t local_cnt;
    };
    std::vector<TypeJob> jobs;
    for (int tid = 0; tid < EvalT::kNumTypes; ++tid) {
        const auto& ts = tbl.types[static_cast<size_t>(tid)];
        if (ts.num_cells < 9) continue;
        const uint32_t off = hmap.type_canon_off[static_cast<size_t>(tid)];
        const uint32_t next_off = (tid + 1 < EvalT::kNumTypes)
            ? hmap.type_canon_off[static_cast<size_t>(tid + 1)]
            : hmap.C_c;
        jobs.push_back(TypeJob{tid, off, next_off - off});
    }
    std::sort(jobs.begin(), jobs.end(), [](const TypeJob& a, const TypeJob& b) {
        return a.local_cnt > b.local_cnt;
    });
    if (jobs.empty()) return res;

    // Precompute stage embeddings [n_stages x 6]
    std::vector<std::array<float, PatternCompletionMLP::kStageFeat>> stage_emb(static_cast<size_t>(n_stages));
    for (int st = 0; st < n_stages; ++st) {
        PatternCompletionMLP::encode_stage(st, n_stages, stage_emb[static_cast<size_t>(st)].data());
    }

    std::array<uint32_t, 11> pow3{};
    pow3[0] = 1u;
    for (int i = 1; i <= 10; ++i) pow3[static_cast<size_t>(i)] = pow3[static_cast<size_t>(i - 1)] * 3u;

    std::atomic<size_t> next_job{0u};
    std::atomic<size_t> total_train_rows{0u};
    std::atomic<size_t> total_baked_rows{0u};

    const int n_workers = std::max(1, std::min<int>(n_threads, static_cast<int>(jobs.size())));

    auto worker = [&]() {
        constexpr int kIn = PatternCompletionMLP::kInDim;
        constexpr int kBF = PatternCompletionMLP::kBoardFeat;
        constexpr int kSF = PatternCompletionMLP::kStageFeat;
        constexpr int kBS = PatternCompletionMLP::kBatchSize;

        std::vector<float> X_batch(static_cast<size_t>(kBS) * kIn, 0.0f);
        std::vector<float> X_mir_batch(static_cast<size_t>(kBS) * kIn, 0.0f);
        std::vector<float> y_batch(static_cast<size_t>(kBS), 0.0f);
        std::vector<float> w_batch(static_cast<size_t>(kBS), 0.0f);

        for (;;) {
            const size_t ji = next_job.fetch_add(1u, std::memory_order_relaxed);
            if (ji >= jobs.size()) break;

            const TypeJob job = jobs[ji];
            const auto& ts = tbl.types[static_cast<size_t>(job.tid)];
            const int num_cells = ts.num_cells;
            const bool has_mirror = (ts.num_stab >= 2);
            const uint32_t lcnt = job.local_cnt;

            // 1. Representative raw state per local canonical ID + board feature tables
            std::vector<uint32_t> rep_raw(lcnt, 0xFFFFFFFFu);
            for (uint32_t s = 0u; s < ts.state_count; ++s) {
                const uint16_t lid = hmap.raw_to_local_canon[ts.w_offset + s];
                if (rep_raw[lid] == 0xFFFFFFFFu) rep_raw[lid] = s;
            }

            std::vector<float> feat_orig(static_cast<size_t>(lcnt) * kBF, 0.0f);
            std::vector<float> feat_mir(has_mirror ? (static_cast<size_t>(lcnt) * kBF) : 0u, 0.0f);
            uint8_t digs[10]{};
            for (uint32_t lid = 0u; lid < lcnt; ++lid) {
                const uint32_t rs = rep_raw[lid];
                PatternCompletionMLP::encode_board_state(rs, num_cells, feat_orig.data() + static_cast<size_t>(lid) * kBF);
                if (has_mirror) {
                    uint32_t tmp = rs;
                    for (int i = 0; i < num_cells; ++i) {
                        digs[i] = static_cast<uint8_t>(tmp % 3u);
                        tmp /= 3u;
                    }
                    uint32_t ms = 0u;
                    for (int i = 0; i < num_cells; ++i) {
                        ms += static_cast<uint32_t>(digs[ts.stab_perms[1][i]]) * pow3[static_cast<size_t>(i)];
                    }
                    PatternCompletionMLP::encode_board_state(ms, num_cells, feat_mir.data() + static_cast<size_t>(lid) * kBF);
                }
            }

            // 2. Collect training entries (n >= min_obs)
            struct TrainEntry {
                uint32_t lid;
                uint16_t st;
                float    target;
                float    weight;
            };
            std::vector<TrainEntry> tr_data;
            const uint32_t min_n = static_cast<uint32_t>(std::max(1, min_obs));
            for (int st = 0; st < n_stages; ++st) {
                const size_t base = static_cast<size_t>(st) * C_c + job.canon_off;
                for (uint32_t lid = 0u; lid < lcnt; ++lid) {
                    const uint32_t n = child_obs[base + lid];
                    if (n >= min_n) {
                        const float nf = static_cast<float>(n);
                        tr_data.push_back(TrainEntry{
                            lid,
                            static_cast<uint16_t>(st),
                            w_folded[base + lid],
                            nf / (nf + 10.0f)
                        });
                    }
                }
            }
            if (tr_data.size() < 16u) continue;
            total_train_rows.fetch_add(tr_data.size(), std::memory_order_relaxed);

            // 3. Train per-type MLP with cosine LR + 50% D4 mirror augmentation
            const uint64_t type_seed = seed ^ (0x9E3779B97F4A7C15ULL * static_cast<uint64_t>(job.tid + 1));
            PatternCompletionMLP mlp{};
            mlp.init(hidden_dim, type_seed);
            std::mt19937_64 rng(type_seed ^ 0xBF58476D1CE4E5B9ULL);

            std::vector<size_t> perm(tr_data.size());
            for (size_t i = 0u; i < perm.size(); ++i) perm[i] = i;

            const int n_ep = std::max(1, epochs);
            const size_t batches_per_ep = (tr_data.size() + static_cast<size_t>(kBS) - 1u) / static_cast<size_t>(kBS);
            const size_t total_steps = static_cast<size_t>(n_ep) * batches_per_ep;
            size_t cur_step = 0u;

            for (int ep = 0; ep < n_ep; ++ep) {
                std::shuffle(perm.begin(), perm.end(), rng);
                for (size_t b0 = 0u; b0 < perm.size(); b0 += static_cast<size_t>(kBS)) {
                    const size_t b1 = std::min(perm.size(), b0 + static_cast<size_t>(kBS));
                    const int B = static_cast<int>(b1 - b0);
                    for (int b = 0; b < B; ++b) {
                        const TrainEntry& te = tr_data[perm[b0 + static_cast<size_t>(b)]];
                        const bool use_mir = has_mirror && ((rng() & 1ULL) != 0ULL);
                        const float* bf = (use_mir ? feat_mir.data() : feat_orig.data())
                                        + static_cast<size_t>(te.lid) * kBF;
                        float* xr = X_batch.data() + static_cast<size_t>(b) * kIn;
                        std::memcpy(xr, bf, sizeof(float) * kBF);
                        std::memcpy(xr + kBF, stage_emb[te.st].data(), sizeof(float) * kSF);
                        y_batch[static_cast<size_t>(b)] = te.target;
                        w_batch[static_cast<size_t>(b)] = te.weight;
                    }
                    const double prog = static_cast<double>(cur_step) /
                                        static_cast<double>(std::max<size_t>(1u, total_steps - 1u));
                    const float lr = PatternCompletionMLP::kLrEnd +
                                     (PatternCompletionMLP::kLrStart - PatternCompletionMLP::kLrEnd) *
                                     static_cast<float>(0.5 * (1.0 + std::cos(3.14159265358979323846 * prog)));
                    ++cur_step;
                    (void)mlp.forward_backward_batch(X_batch.data(), y_batch.data(), w_batch.data(), B);
                    mlp.adam_step(lr);
                }
            }

            // 4. Bake predictions for all (st, lid) with n <= taper_hi (exact D4 mirror average)
            mlp.prepare_baked_weights();
            std::vector<uint32_t> bake_lids;
            bake_lids.reserve(lcnt);
            size_t local_baked = 0u;
            for (int st = 0; st < n_stages; ++st) {
                const size_t base = static_cast<size_t>(st) * C_c + job.canon_off;
                bake_lids.clear();
                for (uint32_t lid = 0u; lid < lcnt; ++lid) {
                    if (child_obs[base + lid] <= taper_hi) {
                        bake_lids.push_back(lid);
                    }
                }
                const float* semb = stage_emb[static_cast<size_t>(st)].data();
                for (size_t i0 = 0u; i0 < bake_lids.size(); i0 += static_cast<size_t>(kBS)) {
                    const size_t i1 = std::min(bake_lids.size(), i0 + static_cast<size_t>(kBS));
                    const int B = static_cast<int>(i1 - i0);
                    for (int b = 0; b < B; ++b) {
                        const uint32_t lid = bake_lids[i0 + static_cast<size_t>(b)];
                        float* xr = X_batch.data() + static_cast<size_t>(b) * kIn;
                        std::memcpy(xr, feat_orig.data() + static_cast<size_t>(lid) * kBF, sizeof(float) * kBF);
                        std::memcpy(xr + kBF, semb, sizeof(float) * kSF);
                        if (has_mirror) {
                            float* xm = X_mir_batch.data() + static_cast<size_t>(b) * kIn;
                            std::memcpy(xm, feat_mir.data() + static_cast<size_t>(lid) * kBF, sizeof(float) * kBF);
                            std::memcpy(xm + kBF, semb, sizeof(float) * kSF);
                        }
                    }
                    mlp.forward_batch_pretransposed(X_batch.data(), B);
                    for (int b = 0; b < B; ++b) {
                        y_batch[static_cast<size_t>(b)] = mlp.y_pred[static_cast<size_t>(b)];
                    }
                    if (has_mirror) {
                        mlp.forward_batch_pretransposed(X_mir_batch.data(), B);
                        for (int b = 0; b < B; ++b) {
                            const float avg = 0.5f * (y_batch[static_cast<size_t>(b)] + mlp.y_pred[static_cast<size_t>(b)]);
                            const uint32_t lid = bake_lids[i0 + static_cast<size_t>(b)];
                            res.w_mlp[base + lid] = std::clamp(avg, -31.5f, 31.5f);
                        }
                    } else {
                        for (int b = 0; b < B; ++b) {
                            const uint32_t lid = bake_lids[i0 + static_cast<size_t>(b)];
                            res.w_mlp[base + lid] = std::clamp(y_batch[static_cast<size_t>(b)], -31.5f, 31.5f);
                        }
                    }
                    local_baked += static_cast<size_t>(B);
                }
            }
            total_baked_rows.fetch_add(local_baked, std::memory_order_relaxed);
        }
    };

    if (n_workers == 1) {
        worker();
    } else {
        std::vector<std::thread> ths;
        ths.reserve(static_cast<size_t>(n_workers));
        for (int t = 0; t < n_workers; ++t) ths.emplace_back(worker);
        for (auto& th : ths) th.join();
    }

    res.train_rows = total_train_rows.load(std::memory_order_relaxed);
    res.baked_rows = total_baked_rows.load(std::memory_order_relaxed);
    return res;
}

} // namespace p2c::train
