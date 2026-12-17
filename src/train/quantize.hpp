#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <memory>
#include <string>
#include <vector>

#include "core/types.hpp"
#include "eval/eval_common.hpp"
#include "eval/eval_l2_hybrid.hpp"
#include "eval/eval_ntuple.hpp"
#include "train/trainer.hpp"

namespace p2c::train {

struct alignas(8) P2zFpHeader {
    char     magic[8];        // "P2CFP32\0"
    uint32_t version;         // 1
    uint32_t model_type;      // 1 = Cand A, 2 = Cand B
    uint32_t sub_config;      // Cand A: 0/1; Cand B: PatchProjDim (8/16)
    uint32_t reserved0;
    uint64_t step_count;
    uint64_t payload_bytes;
    uint64_t checksum_fnv1a64;
    uint8_t  reserved[16];
};
static_assert(sizeof(P2zFpHeader) == 64, "P2zFpHeader must be 64 bytes");

struct QuantGateReport {
    size_t num_positions  = 0;
    double rms_err_discs  = 0.0; // Continuous FP32 (qat=false) vs INT8 SDOT
    double max_err_discs  = 0.0;
    double mae_discs      = 0.0;
    double qat_rms_discs  = 0.0; // QAT-simulated FP32 (qat=true) vs INT8 SDOT
    double qat_max_discs  = 0.0;
    bool   passed         = false;
};

namespace detail {

inline int16_t round_clip_s16(float v, float mag) noexcept {
    if (std::isnan(v)) return 0;
    if (std::isinf(v)) return static_cast<int16_t>((v > 0.0f) ? static_cast<long>(mag) : -static_cast<long>(mag));
    const long r = std::lround(static_cast<double>(std::clamp(v, -mag, mag)));
    return static_cast<int16_t>(std::clamp<long>(r, -static_cast<long>(mag), static_cast<long>(mag)));
}

inline int8_t round_clip_s8(float v, float mag = 127.0f) noexcept {
    if (std::isnan(v)) return 0;
    if (std::isinf(v)) return static_cast<int8_t>((v > 0.0f) ? static_cast<long>(mag) : -static_cast<long>(mag));
    const long r = std::lround(static_cast<double>(std::clamp(v, -mag, mag)));
    return static_cast<int8_t>(std::clamp<long>(r, -static_cast<long>(mag), static_cast<long>(mag)));
}

inline int32_t round_clip_s32(float v, float mag = 8192.0f) noexcept {
    if (std::isnan(v)) return 0;
    if (std::isinf(v)) return static_cast<int32_t>((v > 0.0f) ? static_cast<long>(mag) : -static_cast<long>(mag));
    const long r = std::lround(static_cast<double>(std::clamp(v, -mag, mag)));
    return static_cast<int32_t>(std::clamp<long>(r, -static_cast<long>(mag), static_cast<long>(mag)));
}

inline uint64_t fnv_mix(uint64_t h, const void* ptr, size_t len) noexcept {
    const auto* p = static_cast<const uint8_t*>(ptr);
    for (size_t i = 0; i < len; ++i) {
        h ^= static_cast<uint64_t>(p[i]);
        h *= 0x100000001B3ULL;
    }
    return h;
}

} // namespace detail

// =============================================================================
// Candidate A Checkpoints & .p2z Export / Gate
// =============================================================================
inline bool save_checkpoint_cand_a(const FusedNTupleTrainer& tr, const std::string& path) {
    const uint64_t fw_bytes = tr.fused_w().size() * sizeof(float);
    const uint64_t fh_bytes = tr.fused_h().size() * sizeof(float);
    const uint64_t rw_bytes = tr.rest_w().size()  * sizeof(float);
    const uint64_t d_bytes  = tr.dense().size()   * sizeof(float);
    uint64_t payload = fw_bytes + fh_bytes + rw_bytes + d_bytes;

    uint64_t ck = 0xCBF29CE484222325ULL;
    ck = detail::fnv_mix(ck, tr.fused_w().data(), fw_bytes);
    ck = detail::fnv_mix(ck, tr.fused_h().data(), fh_bytes);
    ck = detail::fnv_mix(ck, tr.rest_w().data(),  rw_bytes);
    ck = detail::fnv_mix(ck, tr.dense().data(),   d_bytes);

    const bool hpf = tr.p2_hpf_enabled();
    const bool sub = tr.spatial_sub_enabled();
    bool any_theta = false;
    for (float th : tr.theta_rank()) {
        if (th != 0.0f) {
            any_theta = true;
            break;
        }
    }
    const bool write_v3 = hpf || sub || any_theta;

    const uint64_t fwg_bytes = hpf ? (tr.fw_glob().size()  * sizeof(float)) : 0ULL;
    const uint64_t fws_bytes = hpf ? (tr.fw_stage().size() * sizeof(float)) : 0ULL;
    const uint64_t rwg_bytes = hpf ? (tr.rw_glob().size()  * sizeof(float)) : 0ULL;
    const uint64_t rws_bytes = hpf ? (tr.rw_stage().size() * sizeof(float)) : 0ULL;
    if (hpf) {
        payload += fwg_bytes + fws_bytes + rwg_bytes + rws_bytes;
        ck = detail::fnv_mix(ck, tr.fw_glob().data(),  fwg_bytes);
        ck = detail::fnv_mix(ck, tr.fw_stage().data(), fws_bytes);
        ck = detail::fnv_mix(ck, tr.rw_glob().data(),  rwg_bytes);
        ck = detail::fnv_mix(ck, tr.rw_stage().data(), rws_bytes);
    }

    std::vector<uint16_t> eff_t_fw, eff_t_rw, eff_t_fws, eff_t_rws;
    const uint64_t th_bytes  = write_v3 ? (tr.theta_rank().size() * sizeof(float)) : 0ULL;
    const uint64_t sub_bytes = (write_v3 && sub) ? (tr.sub_w().size() * sizeof(float)) : 0ULL;
    const uint64_t tfw_bytes = write_v3 ? (tr.fused_w().size() * sizeof(uint16_t)) : 0ULL;
    const uint64_t trw_bytes = write_v3 ? (tr.rest_w().size()  * sizeof(uint16_t)) : 0ULL;
    const uint64_t tfws_bytes = (write_v3 && hpf) ? (tr.fw_stage().size() * sizeof(uint16_t)) : 0ULL;
    const uint64_t trws_bytes = (write_v3 && hpf) ? (tr.rw_stage().size() * sizeof(uint16_t)) : 0ULL;
    if (write_v3) {
        eff_t_fw.resize(tr.fused_w().size());
        for (size_t i = 0; i < eff_t_fw.size(); ++i) eff_t_fw[i] = tr.eb_count_fw(i);
        eff_t_rw.resize(tr.rest_w().size());
        for (size_t i = 0; i < eff_t_rw.size(); ++i) eff_t_rw[i] = tr.eb_count_rw(i);

        payload += th_bytes + sub_bytes + tfw_bytes + trw_bytes;
        ck = detail::fnv_mix(ck, tr.theta_rank().data(), th_bytes);
        if (sub) {
            ck = detail::fnv_mix(ck, tr.sub_w().data(), sub_bytes);
        }
        ck = detail::fnv_mix(ck, eff_t_fw.data(), tfw_bytes);
        ck = detail::fnv_mix(ck, eff_t_rw.data(), trw_bytes);

        if (hpf) {
            eff_t_fws.resize(tr.fw_stage().size());
            for (size_t i = 0; i < eff_t_fws.size(); ++i) eff_t_fws[i] = tr.eb_count_fw_stage(i);
            eff_t_rws.resize(tr.rw_stage().size());
            for (size_t i = 0; i < eff_t_rws.size(); ++i) eff_t_rws[i] = tr.eb_count_rw_stage(i);

            payload += tfws_bytes + trws_bytes;
            ck = detail::fnv_mix(ck, eff_t_fws.data(), tfws_bytes);
            ck = detail::fnv_mix(ck, eff_t_rws.data(), trws_bytes);
        }
    }

    P2zFpHeader hdr{};
    std::memcpy(hdr.magic, "P2CFP32\0", 8);
    hdr.version          = write_v3 ? 3u : 1u;
    hdr.model_type       = 1u;
    hdr.sub_config       = tr.use_nonlinear() ? 1u : 0u;
    hdr.reserved0        = write_v3 ? ((hpf ? 1u : 0u) | (sub ? 2u : 0u)) : 0u;
    hdr.step_count       = tr.step_count();
    hdr.payload_bytes    = payload;
    hdr.checksum_fnv1a64 = ck;

    std::ofstream ofs(path, std::ios::binary);
    if (!ofs) return false;
    ofs.write(reinterpret_cast<const char*>(&hdr), sizeof(hdr));
    ofs.write(reinterpret_cast<const char*>(tr.fused_w().data()), static_cast<std::streamsize>(fw_bytes));
    ofs.write(reinterpret_cast<const char*>(tr.fused_h().data()), static_cast<std::streamsize>(fh_bytes));
    ofs.write(reinterpret_cast<const char*>(tr.rest_w().data()),  static_cast<std::streamsize>(rw_bytes));
    ofs.write(reinterpret_cast<const char*>(tr.dense().data()),   static_cast<std::streamsize>(d_bytes));
    if (hpf) {
        ofs.write(reinterpret_cast<const char*>(tr.fw_glob().data()),  static_cast<std::streamsize>(fwg_bytes));
        ofs.write(reinterpret_cast<const char*>(tr.fw_stage().data()), static_cast<std::streamsize>(fws_bytes));
        ofs.write(reinterpret_cast<const char*>(tr.rw_glob().data()),  static_cast<std::streamsize>(rwg_bytes));
        ofs.write(reinterpret_cast<const char*>(tr.rw_stage().data()), static_cast<std::streamsize>(rws_bytes));
    }
    if (write_v3) {
        ofs.write(reinterpret_cast<const char*>(tr.theta_rank().data()), static_cast<std::streamsize>(th_bytes));
        if (sub) {
            ofs.write(reinterpret_cast<const char*>(tr.sub_w().data()), static_cast<std::streamsize>(sub_bytes));
        }
        ofs.write(reinterpret_cast<const char*>(eff_t_fw.data()), static_cast<std::streamsize>(tfw_bytes));
        ofs.write(reinterpret_cast<const char*>(eff_t_rw.data()), static_cast<std::streamsize>(trw_bytes));
        if (hpf) {
            ofs.write(reinterpret_cast<const char*>(eff_t_fws.data()), static_cast<std::streamsize>(tfws_bytes));
            ofs.write(reinterpret_cast<const char*>(eff_t_rws.data()), static_cast<std::streamsize>(trws_bytes));
        }
    }
    return static_cast<bool>(ofs);
}

inline bool load_checkpoint_cand_a(FusedNTupleTrainer& tr, const std::string& path) {
    std::ifstream ifs(path, std::ios::binary);
    if (!ifs) return false;
    P2zFpHeader hdr{};
    ifs.read(reinterpret_cast<char*>(&hdr), sizeof(hdr));
    if (!ifs) return false;
    if (std::memcmp(hdr.magic, "P2CFP32\0", 8) != 0 ||
        (hdr.version != 1u && hdr.version != 2u && hdr.version != 3u) || hdr.model_type != 1u) {
        return false;
    }

    const bool want_hpf = tr.p2_hpf_enabled();
    const bool want_sub = tr.spatial_sub_enabled();

    const uint64_t fw_bytes = tr.fused_w().size() * sizeof(float);
    const uint64_t fh_bytes = tr.fused_h().size() * sizeof(float);
    const uint64_t rw_bytes = tr.rest_w().size()  * sizeof(float);
    const uint64_t d_bytes  = tr.dense().size()   * sizeof(float);

    if (hdr.version == 1u) {
        if (hdr.payload_bytes != fw_bytes + fh_bytes + rw_bytes + d_bytes) return false;
        std::vector<float> fw(tr.fused_w().size());
        std::vector<float> fh(tr.fused_h().size());
        std::vector<float> rw(tr.rest_w().size());
        std::vector<float> dn(tr.dense().size());
        ifs.read(reinterpret_cast<char*>(fw.data()), static_cast<std::streamsize>(fw_bytes));
        ifs.read(reinterpret_cast<char*>(fh.data()), static_cast<std::streamsize>(fh_bytes));
        ifs.read(reinterpret_cast<char*>(rw.data()), static_cast<std::streamsize>(rw_bytes));
        ifs.read(reinterpret_cast<char*>(dn.data()), static_cast<std::streamsize>(d_bytes));
        if (!ifs) return false;

        uint64_t ck = 0xCBF29CE484222325ULL;
        ck = detail::fnv_mix(ck, fw.data(), fw_bytes);
        ck = detail::fnv_mix(ck, fh.data(), fh_bytes);
        ck = detail::fnv_mix(ck, rw.data(), rw_bytes);
        ck = detail::fnv_mix(ck, dn.data(), d_bytes);
        if (ck != hdr.checksum_fnv1a64) return false;

        tr.set_use_nonlinear(hdr.sub_config != 0u);
        tr.mut_fused_w() = std::move(fw);
        tr.mut_fused_h() = std::move(fh);
        tr.mut_rest_w()  = std::move(rw);
        tr.mut_dense()   = std::move(dn);
        tr.mut_theta_rank().fill(0.0f);
        tr.clear_eb_base_counts();
        if (want_sub) {
            tr.set_spatial_sub_enabled(true);
            std::fill(tr.mut_sub_w().begin(), tr.mut_sub_w().end(), 0.0f);
        }
        if (want_hpf) {
            tr.decompose_to_p2hpf();
        } else {
            tr.reset_optimizer();
        }
        tr.set_step_count(hdr.step_count);
        return true;
    }

    if (hdr.version == 2u) {
        const uint64_t fwg_bytes = 2ULL * FusedNTupleTrainer::kFusedStates * sizeof(float);
        const uint64_t fws_bytes = static_cast<uint64_t>(FusedNTupleTrainer::kNumEo16Blocks) * FusedNTupleTrainer::kFusedStates * sizeof(float);
        const uint64_t rwg_bytes = 2ULL * FusedNTupleTrainer::kRest40States * sizeof(float);
        const uint64_t rws_bytes = static_cast<uint64_t>(FusedNTupleTrainer::kNumEo16Blocks) * FusedNTupleTrainer::kRest40States * sizeof(float);
        if (hdr.payload_bytes != fw_bytes + fh_bytes + rw_bytes + d_bytes + fwg_bytes + fws_bytes + rwg_bytes + rws_bytes) {
            return false;
        }

        std::vector<float> fw(tr.fused_w().size());
        std::vector<float> fh(tr.fused_h().size());
        std::vector<float> rw(tr.rest_w().size());
        std::vector<float> dn(tr.dense().size());
        std::vector<float> fwg(2u * FusedNTupleTrainer::kFusedStates);
        std::vector<float> fws(static_cast<size_t>(FusedNTupleTrainer::kNumEo16Blocks) * FusedNTupleTrainer::kFusedStates);
        std::vector<float> rwg(2u * FusedNTupleTrainer::kRest40States);
        std::vector<float> rws(static_cast<size_t>(FusedNTupleTrainer::kNumEo16Blocks) * FusedNTupleTrainer::kRest40States);
        ifs.read(reinterpret_cast<char*>(fw.data()),  static_cast<std::streamsize>(fw_bytes));
        ifs.read(reinterpret_cast<char*>(fh.data()),  static_cast<std::streamsize>(fh_bytes));
        ifs.read(reinterpret_cast<char*>(rw.data()),  static_cast<std::streamsize>(rw_bytes));
        ifs.read(reinterpret_cast<char*>(dn.data()),  static_cast<std::streamsize>(d_bytes));
        ifs.read(reinterpret_cast<char*>(fwg.data()), static_cast<std::streamsize>(fwg_bytes));
        ifs.read(reinterpret_cast<char*>(fws.data()), static_cast<std::streamsize>(fws_bytes));
        ifs.read(reinterpret_cast<char*>(rwg.data()), static_cast<std::streamsize>(rwg_bytes));
        ifs.read(reinterpret_cast<char*>(rws.data()), static_cast<std::streamsize>(rws_bytes));
        if (!ifs) return false;

        uint64_t ck = 0xCBF29CE484222325ULL;
        ck = detail::fnv_mix(ck, fw.data(),  fw_bytes);
        ck = detail::fnv_mix(ck, fh.data(),  fh_bytes);
        ck = detail::fnv_mix(ck, rw.data(),  rw_bytes);
        ck = detail::fnv_mix(ck, dn.data(),  d_bytes);
        ck = detail::fnv_mix(ck, fwg.data(), fwg_bytes);
        ck = detail::fnv_mix(ck, fws.data(), fws_bytes);
        ck = detail::fnv_mix(ck, rwg.data(), rwg_bytes);
        ck = detail::fnv_mix(ck, rws.data(), rws_bytes);
        if (ck != hdr.checksum_fnv1a64) return false;

        tr.set_p2_hpf_enabled(true);
        tr.set_use_nonlinear(hdr.sub_config != 0u);
        tr.mut_fused_w()  = std::move(fw);
        tr.mut_fused_h()  = std::move(fh);
        tr.mut_rest_w()   = std::move(rw);
        tr.mut_dense()    = std::move(dn);
        tr.mut_fw_glob()  = std::move(fwg);
        tr.mut_fw_stage() = std::move(fws);
        tr.mut_rw_glob()  = std::move(rwg);
        tr.mut_rw_stage() = std::move(rws);
        tr.mut_theta_rank().fill(0.0f);
        tr.clear_eb_base_counts();
        if (want_sub) {
            tr.set_spatial_sub_enabled(true);
            std::fill(tr.mut_sub_w().begin(), tr.mut_sub_w().end(), 0.0f);
        }
        tr.reset_optimizer();
        tr.set_step_count(hdr.step_count);
        return true;
    }

    // hdr.version == 3u
    const bool file_hpf = ((hdr.reserved0 & 1u) != 0u);
    const bool file_sub = ((hdr.reserved0 & 2u) != 0u);

    const uint64_t fwg_bytes  = file_hpf ? (2ULL * FusedNTupleTrainer::kFusedStates * sizeof(float)) : 0ULL;
    const uint64_t fws_bytes  = file_hpf ? (static_cast<uint64_t>(FusedNTupleTrainer::kNumEo16Blocks) * FusedNTupleTrainer::kFusedStates * sizeof(float)) : 0ULL;
    const uint64_t rwg_bytes  = file_hpf ? (2ULL * FusedNTupleTrainer::kRest40States * sizeof(float)) : 0ULL;
    const uint64_t rws_bytes  = file_hpf ? (static_cast<uint64_t>(FusedNTupleTrainer::kNumEo16Blocks) * FusedNTupleTrainer::kRest40States * sizeof(float)) : 0ULL;
    const uint64_t th_bytes   = static_cast<uint64_t>(FusedNTupleTrainer::kNumEo16Blocks) * sizeof(float);
    const uint64_t sub_bytes  = file_sub ? (static_cast<uint64_t>(FusedNTupleTrainer::kSubTotal) * sizeof(float)) : 0ULL;
    const uint64_t tfw_bytes  = tr.fused_w().size() * sizeof(uint16_t);
    const uint64_t trw_bytes  = tr.rest_w().size()  * sizeof(uint16_t);
    const uint64_t tfws_bytes = file_hpf ? (static_cast<uint64_t>(FusedNTupleTrainer::kNumEo16Blocks) * FusedNTupleTrainer::kFusedStates * sizeof(uint16_t)) : 0ULL;
    const uint64_t trws_bytes = file_hpf ? (static_cast<uint64_t>(FusedNTupleTrainer::kNumEo16Blocks) * FusedNTupleTrainer::kRest40States * sizeof(uint16_t)) : 0ULL;
    const uint64_t expected   = fw_bytes + fh_bytes + rw_bytes + d_bytes
                              + fwg_bytes + fws_bytes + rwg_bytes + rws_bytes
                              + th_bytes + sub_bytes + tfw_bytes + trw_bytes + tfws_bytes + trws_bytes;
    if (hdr.payload_bytes != expected) return false;

    std::vector<float> fw(tr.fused_w().size());
    std::vector<float> fh(tr.fused_h().size());
    std::vector<float> rw(tr.rest_w().size());
    std::vector<float> dn(tr.dense().size());
    std::vector<float> fwg, fws, rwg, rws;
    std::array<float, FusedNTupleTrainer::kNumEo16Blocks> th_arr{};
    std::vector<float> subw;
    std::vector<uint16_t> tfw(tr.fused_w().size());
    std::vector<uint16_t> trw(tr.rest_w().size());
    std::vector<uint16_t> tfws, trws;

    ifs.read(reinterpret_cast<char*>(fw.data()), static_cast<std::streamsize>(fw_bytes));
    ifs.read(reinterpret_cast<char*>(fh.data()), static_cast<std::streamsize>(fh_bytes));
    ifs.read(reinterpret_cast<char*>(rw.data()), static_cast<std::streamsize>(rw_bytes));
    ifs.read(reinterpret_cast<char*>(dn.data()), static_cast<std::streamsize>(d_bytes));
    if (file_hpf) {
        fwg.resize(2u * FusedNTupleTrainer::kFusedStates);
        fws.resize(static_cast<size_t>(FusedNTupleTrainer::kNumEo16Blocks) * FusedNTupleTrainer::kFusedStates);
        rwg.resize(2u * FusedNTupleTrainer::kRest40States);
        rws.resize(static_cast<size_t>(FusedNTupleTrainer::kNumEo16Blocks) * FusedNTupleTrainer::kRest40States);
        ifs.read(reinterpret_cast<char*>(fwg.data()), static_cast<std::streamsize>(fwg_bytes));
        ifs.read(reinterpret_cast<char*>(fws.data()), static_cast<std::streamsize>(fws_bytes));
        ifs.read(reinterpret_cast<char*>(rwg.data()), static_cast<std::streamsize>(rwg_bytes));
        ifs.read(reinterpret_cast<char*>(rws.data()), static_cast<std::streamsize>(rws_bytes));
    }
    ifs.read(reinterpret_cast<char*>(th_arr.data()), static_cast<std::streamsize>(th_bytes));
    if (file_sub) {
        subw.resize(FusedNTupleTrainer::kSubTotal);
        ifs.read(reinterpret_cast<char*>(subw.data()), static_cast<std::streamsize>(sub_bytes));
    }
    ifs.read(reinterpret_cast<char*>(tfw.data()), static_cast<std::streamsize>(tfw_bytes));
    ifs.read(reinterpret_cast<char*>(trw.data()), static_cast<std::streamsize>(trw_bytes));
    if (file_hpf) {
        tfws.resize(fws.size());
        trws.resize(rws.size());
        ifs.read(reinterpret_cast<char*>(tfws.data()), static_cast<std::streamsize>(tfws_bytes));
        ifs.read(reinterpret_cast<char*>(trws.data()), static_cast<std::streamsize>(trws_bytes));
    }
    if (!ifs) return false;

    uint64_t ck = 0xCBF29CE484222325ULL;
    ck = detail::fnv_mix(ck, fw.data(), fw_bytes);
    ck = detail::fnv_mix(ck, fh.data(), fh_bytes);
    ck = detail::fnv_mix(ck, rw.data(), rw_bytes);
    ck = detail::fnv_mix(ck, dn.data(), d_bytes);
    if (file_hpf) {
        ck = detail::fnv_mix(ck, fwg.data(), fwg_bytes);
        ck = detail::fnv_mix(ck, fws.data(), fws_bytes);
        ck = detail::fnv_mix(ck, rwg.data(), rwg_bytes);
        ck = detail::fnv_mix(ck, rws.data(), rws_bytes);
    }
    ck = detail::fnv_mix(ck, th_arr.data(), th_bytes);
    if (file_sub) {
        ck = detail::fnv_mix(ck, subw.data(), sub_bytes);
    }
    ck = detail::fnv_mix(ck, tfw.data(), tfw_bytes);
    ck = detail::fnv_mix(ck, trw.data(), trw_bytes);
    if (file_hpf) {
        ck = detail::fnv_mix(ck, tfws.data(), tfws_bytes);
        ck = detail::fnv_mix(ck, trws.data(), trws_bytes);
    }
    if (ck != hdr.checksum_fnv1a64) return false;

    if (file_hpf) tr.set_p2_hpf_enabled(true);
    if (file_sub || want_sub) tr.set_spatial_sub_enabled(true);
    tr.set_use_nonlinear(hdr.sub_config != 0u);
    tr.mut_fused_w()    = std::move(fw);
    tr.mut_fused_h()    = std::move(fh);
    tr.mut_rest_w()     = std::move(rw);
    tr.mut_dense()      = std::move(dn);
    tr.mut_theta_rank() = th_arr;
    if (file_hpf) {
        tr.mut_fw_glob()  = std::move(fwg);
        tr.mut_fw_stage() = std::move(fws);
        tr.mut_rw_glob()  = std::move(rwg);
        tr.mut_rw_stage() = std::move(rws);
    }
    if (file_sub) {
        tr.mut_sub_w() = std::move(subw);
    } else if (want_sub) {
        std::fill(tr.mut_sub_w().begin(), tr.mut_sub_w().end(), 0.0f);
    }
    tr.reset_optimizer();
    if (!file_hpf && want_hpf) {
        tr.decompose_to_p2hpf();
    }
    tr.set_eb_base_counts(std::move(tfw), std::move(trw), std::move(tfws), std::move(trws));
    tr.set_step_count(hdr.step_count);
    return true;
}

inline std::shared_ptr<eval::FusedNTupleEval::Weights> export_weights_cand_a(
    const FusedNTupleTrainer& tr, bool use_ema = false,
    float eb_kf = 0.0f, float eb_ks = 0.0f) {
    using EvalW = eval::FusedNTupleEval::Weights;
    auto w = std::make_shared<EvalW>();
    const bool ema_on = use_ema && tr.ema_ready();
    const bool hpf    = tr.p2_hpf_enabled();
    const bool ssub   = tr.spatial_sub_enabled();
    const bool do_eb  = (eb_kf > 0.0f || eb_ks > 0.0f);
    const auto& cmap  = FusedNTupleTrainer::canon_map();

    const auto& fw = ema_on ? tr.ema_fw()    : tr.fused_w();
    const auto& fh = ema_on ? tr.ema_fh()    : tr.fused_h();
    const auto& rw = ema_on ? tr.ema_rw()    : tr.rest_w();
    const auto& dn = ema_on ? tr.ema_dense() : tr.dense();
    const float* fwg_p = hpf ? (ema_on ? tr.ema_fw_glob().data()  : tr.fw_glob().data())  : nullptr;
    const float* fws_p = hpf ? (ema_on ? tr.ema_fw_stage().data() : tr.fw_stage().data()) : nullptr;
    const float* rwg_p = hpf ? (ema_on ? tr.ema_rw_glob().data()  : tr.rw_glob().data())  : nullptr;
    const float* rws_p = hpf ? (ema_on ? tr.ema_rw_stage().data() : tr.rw_stage().data()) : nullptr;
    const float* sub_p = ssub ? (ema_on ? tr.ema_sub_w().data()   : tr.sub_w().data())    : nullptr;

    const size_t n_fused = w->fused.size();
    for (size_t i = 0; i < n_fused; ++i) {
        const size_t blk = i / FusedNTupleTrainer::kFusedStates;
        const size_t rel = i % FusedNTupleTrainer::kFusedStates;
        const size_t par = blk & 1u;
        const int32_t sub_local = ssub ? cmap.fused_rel_to_sub[rel] : -1;
        const double sub_val = (ssub && sub_local >= 0)
            ? static_cast<double>(sub_p[blk * FusedNTupleTrainer::kSubStates + static_cast<size_t>(sub_local)])
            : 0.0;
        double w_stage = 0.0;
        double w_glob  = 0.0;
        if (hpf) {
            w_glob  = static_cast<double>(fwg_p[par * FusedNTupleTrainer::kFusedStates + rel]);
            w_stage = static_cast<double>(fws_p[i]);
            if (do_eb && eb_ks > 0.0f) {
                const double ns = static_cast<double>(tr.eb_count_fw_stage(i));
                w_stage *= (ns / (ns + static_cast<double>(eb_ks)));
            }
        }
        for (int sub = 0; sub < 4; ++sub) {
            const size_t fw_idx = i * 4u + static_cast<size_t>(sub);
            double sum_w = static_cast<double>(fw[fw_idx]);
            if (do_eb && eb_kf > 0.0f) {
                const double nf = static_cast<double>(tr.eb_count_fw(fw_idx));
                sum_w *= (nf / (nf + static_cast<double>(eb_kf)));
            }
            if (hpf)  sum_w += w_glob + w_stage;
            if (ssub) sum_w += sub_val;
            w->fused[i].w[sub] = detail::round_clip_s16(static_cast<float>(sum_w), 2047.0f);
        }
        for (int k = 0; k < 8; ++k) {
            w->fused[i].h[k] = detail::round_clip_s8(fh[i * 8u + static_cast<size_t>(k)], 127.0f);
        }
    }

    const size_t n_rest = w->rest.size();
    for (size_t i = 0; i < n_rest; ++i) {
        const size_t ply = i / FusedNTupleTrainer::kRest40States;
        const size_t rel = i % FusedNTupleTrainer::kRest40States;
        const size_t par = ply & 1u;
        const size_t blk = (ply / 8u) * 2u + par;
        double sum_w = static_cast<double>(rw[i]);
        if (do_eb && eb_kf > 0.0f) {
            const double nf = static_cast<double>(tr.eb_count_rw(i));
            sum_w *= (nf / (nf + static_cast<double>(eb_kf)));
        }
        if (hpf) {
            const size_t s_idx = blk * FusedNTupleTrainer::kRest40States + rel;
            double w_stage = static_cast<double>(rws_p[s_idx]);
            if (do_eb && eb_ks > 0.0f) {
                const double ns = static_cast<double>(tr.eb_count_rw_stage(s_idx));
                w_stage *= (ns / (ns + static_cast<double>(eb_ks)));
            }
            sum_w += static_cast<double>(rwg_p[par * FusedNTupleTrainer::kRest40States + rel]) + w_stage;
        }
        if (ssub) {
            const int32_t sub_local = cmap.rest_rel_to_sub[rel];
            if (sub_local >= 0) {
                sum_w += static_cast<double>(sub_p[blk * FusedNTupleTrainer::kSubStates + static_cast<size_t>(sub_local)]);
            }
        }
        w->rest[i] = detail::round_clip_s16(static_cast<float>(sum_w), 2047.0f);
    }

    for (int p = 0; p < FusedNTupleTrainer::kNumPlies; ++p) {
        w->head.linear_bias[p] = detail::round_clip_s32(dn[FusedNTupleTrainer::kOffLinearBias + p], 8192.0f);
        for (int k = 0; k < 48; ++k) {
            w->head.beta[p][k] = detail::round_clip_s16(
                dn[FusedNTupleTrainer::kOffBeta + static_cast<size_t>(p) * 48u + k], 1023.0f
            );
        }
        for (size_t i = 0; i < 512; ++i) {
            w->head.w1[p][i] = detail::round_clip_s8(
                dn[FusedNTupleTrainer::kOffW1 + static_cast<size_t>(p) * 512u + i], 127.0f
            );
        }
        for (int j = 0; j < 16; ++j) {
            w->head.b1[p][j] = detail::round_clip_s32(
                dn[FusedNTupleTrainer::kOffB1 + static_cast<size_t>(p) * 16u + j], 8192.0f
            );
        }
        for (size_t i = 0; i < 64; ++i) {
            w->head.w2[p][i] = detail::round_clip_s8(
                dn[FusedNTupleTrainer::kOffW2 + static_cast<size_t>(p) * 64u + i], 127.0f
            );
        }
        for (int o = 0; o < 2; ++o) {
            w->head.b2[p][o] = detail::round_clip_s32(
                dn[FusedNTupleTrainer::kOffB2 + static_cast<size_t>(p) * 4u + o], 8192.0f
            );
        }
        w->head.b2[p][2] = 0;
        w->head.b2[p][3] = 0;
    }

    w->symmetrize();
    return w;
}

inline QuantGateReport verify_quantization_gate_cand_a(
    const FusedNTupleTrainer& tr,
    const std::vector<TrainingSample>& val_samples,
    const std::string& p2z_path,
    double max_allowed_rms_discs = 3.0,
    double max_allowed_max_discs = 12.0,
    bool use_ema = false,
    float eb_kf = 0.0f,
    float eb_ks = 0.0f) {
    QuantGateReport rep{};
    auto w_exp = export_weights_cand_a(tr, use_ema, eb_kf, eb_ks);
    if (!w_exp->save_p2z(p2z_path, tr.use_nonlinear())) return rep;

    auto w_rel = std::make_shared<eval::FusedNTupleEval::Weights>();
    bool nonlin = false;
    if (!w_rel->load_p2z(p2z_path, &nonlin)) return rep;

    eval::FusedNTupleEval ev(w_rel, nonlin);
    double sum_sq = 0.0, sum_abs = 0.0, max_e = 0.0;
    double qat_sq = 0.0, qat_max = 0.0;
    bool finite_ok = true;
    for (const auto& s : val_samples) {
        const auto fp   = tr.forward_fp32(s.P, s.O, s.ply, false, use_ema, eb_kf, eb_ks);
        const auto qfp  = tr.forward_fp32(s.P, s.O, s.ply, true, use_ema, eb_kf, eb_ks);
        if (!std::isfinite(fp.pred_discs) || !std::isfinite(qfp.pred_discs)) {
            finite_ok = false;
        }
        const double fp_d  = std::clamp(fp.pred_discs,  -64.0, 64.0);
        const double qfp_d = std::clamp(qfp.pred_discs, -64.0, 64.0);
        const auto qo = ev.evaluate_stateless(s.P, s.O, s.ply);
        const double q_d = static_cast<double>(qo.score) / static_cast<double>(SCORE_UNIT);
        const double e  = std::abs(fp_d - q_d);
        const double qe = std::abs(qfp_d - q_d);
        sum_sq  += e * e;
        sum_abs += e;
        if (e > max_e) max_e = e;
        qat_sq += qe * qe;
        if (qe > qat_max) qat_max = qe;
    }
    const size_t n = val_samples.size();
    rep.num_positions = n;
    rep.rms_err_discs = (n > 0) ? std::sqrt(sum_sq / static_cast<double>(n)) : 0.0;
    rep.max_err_discs = max_e;
    rep.mae_discs     = (n > 0) ? (sum_abs / static_cast<double>(n)) : 0.0;
    rep.qat_rms_discs = (n > 0) ? std::sqrt(qat_sq / static_cast<double>(n)) : 0.0;
    rep.qat_max_discs = qat_max;
    const bool all_finite = finite_ok && std::isfinite(rep.rms_err_discs) && std::isfinite(rep.max_err_discs)
                                      && std::isfinite(rep.qat_rms_discs) && std::isfinite(rep.qat_max_discs);
    rep.passed        = (n > 0) && all_finite
                                && (rep.qat_rms_discs <= 0.02)
                                && (rep.qat_max_discs <= 0.05)
                                && (rep.rms_err_discs <= max_allowed_rms_discs)
                                && (rep.max_err_discs <= max_allowed_max_discs);
    return rep;
}

// =============================================================================
// Candidate B Checkpoints & .p2z Export / Gate
// =============================================================================
template <int PatchProjDim>
inline bool save_checkpoint_cand_b(const L2HybridTrainer<PatchProjDim>& tr, const std::string& path) {
    const uint64_t payload = tr.params().size() * sizeof(float);
    const uint64_t ck      = eval::fnv1a64(tr.params().data(), payload);

    P2zFpHeader hdr{};
    std::memcpy(hdr.magic, "P2CFP32\0", 8);
    hdr.version          = 1u;
    hdr.model_type       = 2u;
    hdr.sub_config       = static_cast<uint32_t>(PatchProjDim);
    hdr.step_count       = tr.step_count();
    hdr.payload_bytes    = payload;
    hdr.checksum_fnv1a64 = ck;

    std::ofstream ofs(path, std::ios::binary);
    if (!ofs) return false;
    ofs.write(reinterpret_cast<const char*>(&hdr), sizeof(hdr));
    ofs.write(reinterpret_cast<const char*>(tr.params().data()), static_cast<std::streamsize>(payload));
    return static_cast<bool>(ofs);
}

template <int PatchProjDim>
inline bool load_checkpoint_cand_b(L2HybridTrainer<PatchProjDim>& tr, const std::string& path) {
    std::ifstream ifs(path, std::ios::binary);
    if (!ifs) return false;
    P2zFpHeader hdr{};
    ifs.read(reinterpret_cast<char*>(&hdr), sizeof(hdr));
    if (!ifs) return false;
    if (std::memcmp(hdr.magic, "P2CFP32\0", 8) != 0 || hdr.version != 1u ||
        hdr.model_type != 2u || hdr.sub_config != static_cast<uint32_t>(PatchProjDim)) {
        return false;
    }
    const uint64_t expected_bytes = L2HybridTrainer<PatchProjDim>::kTotalParams * sizeof(float);
    if (hdr.payload_bytes != expected_bytes) return false;

    std::vector<float> tmp(L2HybridTrainer<PatchProjDim>::kTotalParams);
    ifs.read(reinterpret_cast<char*>(tmp.data()), static_cast<std::streamsize>(expected_bytes));
    if (!ifs) return false;
    if (eval::fnv1a64(tmp.data(), expected_bytes) != hdr.checksum_fnv1a64) return false;

    tr.mut_params() = std::move(tmp);
    tr.reset_optimizer();
    tr.set_step_count(hdr.step_count);
    return true;
}

template <int PatchProjDim>
inline std::shared_ptr<typename eval::L2HybridEval<PatchProjDim>::Weights>
export_weights_cand_b(const L2HybridTrainer<PatchProjDim>& tr) {
    using Tr   = L2HybridTrainer<PatchProjDim>;
    using EvalW = typename eval::L2HybridEval<PatchProjDim>::Weights;
    auto w = std::make_shared<EvalW>();
    const auto& p = tr.params();

    auto copy_s8 = [&](int8_t* dst, size_t off, size_t cnt) {
        for (size_t i = 0; i < cnt; ++i) dst[i] = detail::round_clip_s8(p[off + i], 127.0f);
    };
    auto copy_s16 = [&](int16_t* dst, size_t off, size_t cnt, float mag) {
        for (size_t i = 0; i < cnt; ++i) dst[i] = detail::round_clip_s16(p[off + i], mag);
    };
    auto copy_s32 = [&](int32_t* dst, size_t off, size_t cnt, float mag) {
        for (size_t i = 0; i < cnt; ++i) dst[i] = detail::round_clip_s32(p[off + i], mag);
    };

    copy_s8(&w->emb_corner6[0][0],     Tr::kOffCorner6,   Tr::kSzCorner6);
    copy_s8(&w->emb_edge_outer6[0][0], Tr::kOffEdgeOut6,  Tr::kSzEdgeOut6);
    copy_s8(&w->emb_edge_mid6[0][0],   Tr::kOffEdgeMid6,  Tr::kSzEdgeMid6);
    copy_s8(&w->emb_diag5[0][0],       Tr::kOffDiag5,     Tr::kSzDiag5);
    copy_s8(&w->emb_subdiag6[0][0],    Tr::kOffSubDiag6,  Tr::kSzSubDiag6);
    copy_s8(&w->emb_center5[0][0],     Tr::kOffCenter5,   Tr::kSzCenter5);

    copy_s8(&w->film_gamma[0][0], Tr::kOffFilmGamma, Tr::kSzFilmGamma);
    copy_s8(&w->film_beta[0][0],  Tr::kOffFilmBeta,  Tr::kSzFilmBeta);

    copy_s8(&w->patch_lut[0][0][0], Tr::kOffPatchLut,   Tr::kSzPatchLut);
    copy_s16(w->patch_bias_corner,  Tr::kOffPatchBiasC, Tr::kSzPatchBiasC, 511.0f);
    copy_s16(w->patch_bias_edge,    Tr::kOffPatchBiasE, Tr::kSzPatchBiasE, 511.0f);

    copy_s8(w->w_corner_proj,  Tr::kOffWCornerP, Tr::kSzWCornerP);
    copy_s32(w->b_corner_proj, Tr::kOffBCornerP, Tr::kSzBCornerP, 8192.0f);
    copy_s8(w->w_edge_proj,    Tr::kOffWEdgeP,   Tr::kSzWEdgeP);
    copy_s32(w->b_edge_proj,   Tr::kOffBEdgeP,   Tr::kSzBEdgeP,   8192.0f);

    copy_s8(&w->w_h1[0][0], Tr::kOffWH1, Tr::kSzWH1);
    copy_s32(&w->b_h1[0][0], Tr::kOffBH1, Tr::kSzBH1, 8192.0f);
    copy_s8(&w->w_h2[0][0], Tr::kOffWH2, Tr::kSzWH2);
    copy_s32(&w->b_h2[0][0], Tr::kOffBH2, Tr::kSzBH2, 8192.0f);
    copy_s8(&w->w_h3[0][0], Tr::kOffWH3, Tr::kSzWH3);
    copy_s32(&w->b_h3[0][0], Tr::kOffBH3, Tr::kSzBH3, 8192.0f);

    w->symmetrize();
    return w;
}

template <int PatchProjDim>
inline QuantGateReport verify_quantization_gate_cand_b(
    const L2HybridTrainer<PatchProjDim>& tr,
    const std::vector<TrainingSample>& val_samples,
    const std::string& p2z_path,
    double max_allowed_rms_discs = 3.0,
    double max_allowed_max_discs = 12.0) {
    QuantGateReport rep{};
    auto w_exp = export_weights_cand_b(tr);
    if (!w_exp->save_p2z(p2z_path)) return rep;

    auto w_rel = std::make_shared<typename eval::L2HybridEval<PatchProjDim>::Weights>();
    if (!w_rel->load_p2z(p2z_path)) return rep;

    eval::L2HybridEval<PatchProjDim> ev(w_rel);
    double sum_sq = 0.0, sum_abs = 0.0, max_e = 0.0;
    double qat_sq = 0.0, qat_max = 0.0;
    bool finite_ok = true;
    for (const auto& s : val_samples) {
        const auto fp   = tr.forward_fp32(s.P, s.O, s.ply, false);
        const auto qfp  = tr.forward_fp32(s.P, s.O, s.ply, true);
        if (!std::isfinite(fp.pred_discs) || !std::isfinite(qfp.pred_discs)) {
            finite_ok = false;
        }
        const double fp_d  = std::clamp(fp.pred_discs,  -64.0, 64.0);
        const double qfp_d = std::clamp(qfp.pred_discs, -64.0, 64.0);
        const auto qo = ev.evaluate(s.P, s.O, s.ply);
        const double q_d = static_cast<double>(qo.score) / static_cast<double>(SCORE_UNIT);
        const double e  = std::abs(fp_d - q_d);
        const double qe = std::abs(qfp_d - q_d);
        sum_sq  += e * e;
        sum_abs += e;
        if (e > max_e) max_e = e;
        qat_sq += qe * qe;
        if (qe > qat_max) qat_max = qe;
    }
    const size_t n = val_samples.size();
    rep.num_positions = n;
    rep.rms_err_discs = (n > 0) ? std::sqrt(sum_sq / static_cast<double>(n)) : 0.0;
    rep.max_err_discs = max_e;
    rep.mae_discs     = (n > 0) ? (sum_abs / static_cast<double>(n)) : 0.0;
    rep.qat_rms_discs = (n > 0) ? std::sqrt(qat_sq / static_cast<double>(n)) : 0.0;
    rep.qat_max_discs = qat_max;
    const bool all_finite = finite_ok && std::isfinite(rep.rms_err_discs) && std::isfinite(rep.max_err_discs)
                                      && std::isfinite(rep.qat_rms_discs) && std::isfinite(rep.qat_max_discs);
    rep.passed        = (n > 0) && all_finite
                                && (rep.qat_rms_discs <= 0.02)
                                && (rep.qat_max_discs <= 0.05)
                                && (rep.rms_err_discs <= max_allowed_rms_discs)
                                && (rep.max_err_discs <= max_allowed_max_discs);
    return rep;
}

} // namespace p2c::train
