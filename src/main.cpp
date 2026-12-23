#include <algorithm>
#include <cerrno>
#include <chrono>
#include <climits>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <memory>
#include <sstream>
#include <string>
#include <type_traits>
#include <unordered_set>
#include <vector>

#include "arena/arena.hpp"
#include "arena/edax_driver.hpp"
#include "arena/spsa.hpp"
#include "arena/sprt.hpp"
#include "arena/xot.hpp"
#include "core/thread_pool.hpp"
#include "core/types.hpp"
#include "eval/endgame_mo.hpp"
#include "eval/eval_baseline.hpp"
#include "eval/eval_eofm.hpp"
#include "eval/eval_p2core.hpp"
#include "eval/eval_l2_hybrid.hpp"
#include "eval/eval_ntuple.hpp"
#include "search/mpc.hpp"
#include "train/fastgate_calibrator.hpp"
#include "train/mpc_calibrator.hpp"
#include "train/quantize.hpp"
#include "train/open_dag.hpp"
#include "train/ring_buffer.hpp"
#include "train/selfplay.hpp"
#include "train/trainer.hpp"
#include "train/trainer_eofm.hpp"
#include "train/trainer_p2core.hpp"
#include "train/reanalyze.hpp"

namespace fs = std::filesystem;

namespace {

static bool safe_create_directories(const fs::path& dir) noexcept {
    if (dir.empty()) return true;
    std::error_code ec;
    fs::create_directories(dir, ec);
    if (ec) {
        std::fprintf(stderr, "Error: failed to create directory '%s': %s\n",
                     dir.c_str(), ec.message().c_str());
        return false;
    }
    return true;
}

static bool safe_create_parent_dir(const std::string& file_path) noexcept {
    const fs::path p(file_path);
    if (!p.has_parent_path()) return true;
    return safe_create_directories(p.parent_path());
}

static bool safe_copy_file(const fs::path& src, const fs::path& dst) noexcept {
    std::error_code ec;
    fs::copy_file(src, dst, fs::copy_options::overwrite_existing, ec);
    if (ec) {
        std::fprintf(stderr, "Error: failed to copy '%s' -> '%s': %s\n",
                     src.c_str(), dst.c_str(), ec.message().c_str());
        return false;
    }
    return true;
}

inline bool is_existing_nonempty_file(const std::string& p) {
    std::error_code ec;
    return fs::exists(p, ec) && !ec && fs::file_size(p, ec) > 0 && !ec;
}

enum class ModelKind {
    Null,
    Mobility,
    CandALinear,
    CandAFull,
    CandAAuto,
    CandB8,
    CandB16,
    EoFm50,
    P2Core,
    P2CoreLin,
    P2CoreNl,
    P2CoreSig,
    P2CoreV2,
    P2CoreV2Lin,
    P2CoreV3,
    P2CoreV3Lin,
    P2CoreV3D4,
    P2CoreV4,
    P2CoreV4Lin
};

inline bool parse_model_kind(const std::string& s, ModelKind& out) {
    if (s == "null")            { out = ModelKind::Null; return true; }
    if (s == "mobility")        { out = ModelKind::Mobility; return true; }
    if (s == "cand_a_lin")      { out = ModelKind::CandALinear; return true; }
    if (s == "cand_a")          { out = ModelKind::CandAFull; return true; }
    if (s == "cand_a_auto")     { out = ModelKind::CandAAuto; return true; }
    if (s == "cand_b8")         { out = ModelKind::CandB8; return true; }
    if (s == "cand_b16")        { out = ModelKind::CandB16; return true; }
    if (s == "eofm_50" || s == "eofm") { out = ModelKind::EoFm50; return true; }
    if (s == "p2core")                 { out = ModelKind::P2Core; return true; }
    if (s == "p2core_lin")             { out = ModelKind::P2CoreLin; return true; }
    if (s == "p2core_nl")              { out = ModelKind::P2CoreNl; return true; }
    if (s == "p2core_sig")             { out = ModelKind::P2CoreSig; return true; }
    if (s == "p2core_v2")              { out = ModelKind::P2CoreV2; return true; }
    if (s == "p2core_v2_lin")          { out = ModelKind::P2CoreV2Lin; return true; }
    if (s == "p2core_v3")              { out = ModelKind::P2CoreV3; return true; }
    if (s == "p2core_v3_lin")          { out = ModelKind::P2CoreV3Lin; return true; }
    if (s == "p2core_v3_d4")           { out = ModelKind::P2CoreV3D4; return true; }
    if (s == "p2core_v4")              { out = ModelKind::P2CoreV4; return true; }
    if (s == "p2core_v4_lin")          { out = ModelKind::P2CoreV4Lin; return true; }
    return false;
}

inline const char* model_kind_name(ModelKind mk) noexcept {
    switch (mk) {
        case ModelKind::Null:        return "null";
        case ModelKind::Mobility:    return "mobility";
        case ModelKind::CandALinear: return "cand_a_lin";
        case ModelKind::CandAFull:   return "cand_a";
        case ModelKind::CandAAuto:   return "cand_a_auto";
        case ModelKind::CandB8:      return "cand_b8";
        case ModelKind::CandB16:     return "cand_b16";
        case ModelKind::EoFm50:      return "eofm_50";
        case ModelKind::P2Core:      return "p2core";
        case ModelKind::P2CoreLin:   return "p2core_lin";
        case ModelKind::P2CoreNl:    return "p2core_nl";
        case ModelKind::P2CoreSig:   return "p2core_sig";
        case ModelKind::P2CoreV2:    return "p2core_v2";
        case ModelKind::P2CoreV2Lin: return "p2core_v2_lin";
        case ModelKind::P2CoreV3:    return "p2core_v3";
        case ModelKind::P2CoreV3Lin: return "p2core_v3_lin";
        case ModelKind::P2CoreV3D4:  return "p2core_v3_d4";
        case ModelKind::P2CoreV4:    return "p2core_v4";
        case ModelKind::P2CoreV4Lin: return "p2core_v4_lin";
    }
    return "unknown";
}

struct ArgParser {
    int argc;
    char** argv;
    mutable std::unordered_set<std::string> consumed_flags{};

    bool has_flag(const std::string& key) const {
        consumed_flags.insert(key);
        for (int i = 2; i < argc; ++i) {
            if (key == argv[i]) return true;
        }
        return false;
    }

    std::string get_str(const std::string& key, const std::string& def = "") const {
        consumed_flags.insert(key);
        bool found = false;
        std::string val;
        for (int i = 2; i < argc; ++i) {
            if (key == argv[i]) {
                if (i + 1 >= argc || (argv[i + 1][0] == '-' && argv[i + 1][1] == '-')) {
                    std::fprintf(stderr, "Warning: option '%s' missing value before '%s'; ignoring\n",
                                 key.c_str(), (i + 1 < argc) ? argv[i + 1] : "<EOF>");
                } else {
                    found = true;
                    val = argv[i + 1];
                    ++i;
                }
            }
        }
        return found ? val : def;
    }

    int check_unknown_flags() const {
        int unk = 0;
        for (int i = 2; i < argc; ++i) {
            const char* a = argv[i];
            if (a[0] == '-' && a[1] == '-' && a[2] != '\0') {
                if (consumed_flags.find(a) == consumed_flags.end()) {
                    std::fprintf(stderr, "Warning: unrecognized option '%s'\n", a);
                    ++unk;
                }
            }
        }
        return unk;
    }

    int get_int(const std::string& key, int def) const {
        const std::string v = get_str(key);
        if (v.empty()) return def;
        errno = 0;
        char* endp = nullptr;
        const long long parsed = std::strtoll(v.c_str(), &endp, 10);
        if (errno == ERANGE || endp == v.c_str() || *endp != '\0' ||
            parsed < static_cast<long long>(INT_MIN) || parsed > static_cast<long long>(INT_MAX)) {
            std::fprintf(stderr, "Warning: invalid integer '%s' for '%s'; using default %d\n",
                         v.c_str(), key.c_str(), def);
            return def;
        }
        return static_cast<int>(parsed);
    }

    double get_double(const std::string& key, double def) const {
        const std::string v = get_str(key);
        if (v.empty()) return def;
        errno = 0;
        char* endp = nullptr;
        const double parsed = std::strtod(v.c_str(), &endp);
        if (errno == ERANGE || endp == v.c_str() || *endp != '\0' || !std::isfinite(parsed)) {
            std::fprintf(stderr, "Warning: invalid float '%s' for '%s'; using default %g\n",
                         v.c_str(), key.c_str(), def);
            return def;
        }
        return parsed;
    }

    uint64_t get_u64(const std::string& key, uint64_t def) const {
        const std::string v = get_str(key);
        if (v.empty()) return def;
        size_t pos = 0;
        while (pos < v.size() && (v[pos] == ' ' || v[pos] == '\t')) ++pos;
        if (pos >= v.size() || v[pos] == '-') {
            std::fprintf(stderr, "Warning: invalid uint64 '%s' for '%s'; using default %llu\n",
                         v.c_str(), key.c_str(), static_cast<unsigned long long>(def));
            return def;
        }
        errno = 0;
        char* endp = nullptr;
        const unsigned long long parsed = std::strtoull(v.c_str(), &endp, 10);
        if (errno == ERANGE || endp == v.c_str() || *endp != '\0') {
            std::fprintf(stderr, "Warning: invalid uint64 '%s' for '%s'; using default %llu\n",
                         v.c_str(), key.c_str(), static_cast<unsigned long long>(def));
            return def;
        }
        return static_cast<uint64_t>(parsed);
    }
};

inline bool parse_loss_mode(const std::string& s, p2c::train::LossMode& out) noexcept {
    if (s == "huber")   { out = p2c::train::LossMode::Huber; return true; }
    if (s == "calrank") { out = p2c::train::LossMode::CalRankWdl; return true; }
    return false;
}

template <typename Fn>
inline bool dispatch_eval(ModelKind mk, const std::string& weights_path, Fn&& fn,
                          const std::string& pwl_csv = "",
                          const std::string& fg_csv = "") {
    using namespace p2c::eval;
    switch (mk) {
        case ModelKind::Null: {
            fn(NullEval{});
            return true;
        }
        case ModelKind::Mobility: {
            fn(MobilityEval{});
            return true;
        }
        case ModelKind::CandALinear:
        case ModelKind::CandAFull: {
            const bool nonlin = (mk == ModelKind::CandAFull);
            auto w = std::make_shared<FusedNTupleEval::Weights>();
            if (!weights_path.empty()) {
                bool file_nonlin = nonlin;
                if (!w->load_p2z(weights_path, &file_nonlin)) {
                    std::fprintf(stderr, "Error: failed to load Cand A .p2z from '%s'\n", weights_path.c_str());
                    return false;
                }
            }
            FusedNTupleEval ev(w, nonlin);
            if (!pwl_csv.empty() && !ev.load_pwl_csv(pwl_csv)) {
                std::fprintf(stderr, "Error: failed to load PWL CSV from '%s'\n", pwl_csv.c_str());
                return false;
            }
            fn(ev);
            return true;
        }
        case ModelKind::CandAAuto: {
            bool file_nonlin = false;
            auto w = std::make_shared<FusedNTupleEval::Weights>();
            if (!weights_path.empty()) {
                if (!w->load_p2z(weights_path, &file_nonlin)) {
                    std::fprintf(stderr, "Error: failed to load Cand A .p2z from '%s'\n", weights_path.c_str());
                    return false;
                }
            }
            FusedNTupleEval ev(w, file_nonlin);
            if (!pwl_csv.empty() && !ev.load_pwl_csv(pwl_csv)) {
                std::fprintf(stderr, "Error: failed to load PWL CSV from '%s'\n", pwl_csv.c_str());
                return false;
            }
            fn(ev);
            return true;
        }
        case ModelKind::CandB8: {
            auto w = std::make_shared<L2HybridEval<8>::Weights>();
            if (!weights_path.empty() && !w->load_p2z(weights_path)) {
                std::fprintf(stderr, "Error: failed to load Cand B(32->8) .p2z from '%s'\n", weights_path.c_str());
                return false;
            }
            fn(L2HybridEval<8>(w));
            return true;
        }
        case ModelKind::CandB16: {
            auto w = std::make_shared<L2HybridEval<16>::Weights>();
            if (!weights_path.empty() && !w->load_p2z(weights_path)) {
                std::fprintf(stderr, "Error: failed to load Cand B(32->16) .p2z from '%s'\n", weights_path.c_str());
                return false;
            }
            fn(L2HybridEval<16>(w));
            return true;
        }
        case ModelKind::EoFm50: {
            auto w = std::make_shared<EoFmEval::Weights>();
            if (!weights_path.empty() && !w->load_p2z(weights_path)) {
                std::fprintf(stderr, "Error: failed to load EO-FM 50 .p2z from '%s'\n", weights_path.c_str());
                return false;
            }
            (void)pwl_csv;
            EoFmEval ev(w);
            if (!fg_csv.empty() && !ev.load_fast_gate_csv(fg_csv)) {
                std::fprintf(stderr, "Error: failed to load FastGate CSV from '%s'\n", fg_csv.c_str());
                return false;
            }
            fn(ev);
            return true;
        }
        case ModelKind::P2Core:
        case ModelKind::P2CoreLin:
        case ModelKind::P2CoreNl:
        case ModelKind::P2CoreSig: {
            auto w = std::make_shared<P2CoreEval::Weights>();
            if (!weights_path.empty() && !w->load(weights_path)) {
                std::fprintf(stderr, "Error: failed to load P2Core .p2z from '%s'\n", weights_path.c_str());
                return false;
            }
            (void)pwl_csv;
            (void)fg_csv;
            const bool use_nl  = (mk == ModelKind::P2Core || mk == ModelKind::P2CoreNl);
            const bool use_sig = (mk == ModelKind::P2Core || mk == ModelKind::P2CoreSig);
            fn(P2CoreEval(w, use_nl, use_sig));
            return true;
        }
        case ModelKind::P2CoreV2:
        case ModelKind::P2CoreV2Lin: {
            auto w = std::make_shared<P2CoreV2Eval::Weights>();
            if (!weights_path.empty() && !w->load(weights_path)) {
                std::fprintf(stderr, "Error: failed to load P2CoreV2 .p2z from '%s'\n", weights_path.c_str());
                return false;
            }
            const bool use_nl  = (mk == ModelKind::P2CoreV2);
            const bool use_sig = (mk == ModelKind::P2CoreV2);
            fn(P2CoreV2Eval(w, use_nl, use_sig));
            return true;
        }
        case ModelKind::P2CoreV3:
        case ModelKind::P2CoreV3Lin: {
            auto w = std::make_shared<P2CoreV3Eval::Weights>();
            if (!weights_path.empty() && !w->load(weights_path)) {
                std::fprintf(stderr, "Error: failed to load P2CoreV3 .p2z from '%s'\n", weights_path.c_str());
                return false;
            }
            const bool use_nl  = (mk == ModelKind::P2CoreV3);
            const bool use_sig = false;
            fn(P2CoreV3Eval(w, use_nl, use_sig));
            return true;
        }
        case ModelKind::P2CoreV3D4: {
            auto w = std::make_shared<P2CoreV3Eval::Weights>();
            if (!weights_path.empty() && !w->load(weights_path)) {
                std::fprintf(stderr, "Error: failed to load P2CoreV3D4 .p2z from '%s'\n", weights_path.c_str());
                return false;
            }
            if (!w->has_canon_v3() && !w->build_canon_v3()) {
                std::fprintf(stderr, "Error: P2CoreV3D4 weights failed D4 reflection-symmetry verification for '%s'\n", weights_path.c_str());
                return false;
            }
            fn(P2CoreV3CanonEval(w, true, false));
            return true;
        }
        case ModelKind::P2CoreV4:
        case ModelKind::P2CoreV4Lin: {
            auto w = std::make_shared<P2CoreV4Eval::Weights>();
            if (!weights_path.empty() && !w->load(weights_path)) {
                std::fprintf(stderr, "Error: failed to load P2CoreV4 .p2z from '%s'\n", weights_path.c_str());
                return false;
            }
            const bool use_nl  = (mk == ModelKind::P2CoreV4);
            const bool use_sig = false;
            fn(P2CoreV4Eval(w, use_nl, use_sig));
            return true;
        }
    }
    return false;
}

inline int cmd_selfplay(const ArgParser& ap) {
    ModelKind mk = ModelKind::Null;
    const std::string model_str = ap.get_str("--model", "cand_b8");
    if (!parse_model_kind(model_str, mk)) {
        std::fprintf(stderr, "Unknown --model '%s'\n", model_str.c_str());
        return 1;
    }

    const std::string ring_path   = ap.get_str("--ring", "replay.ring");
    const uint64_t    ring_cap    = ap.get_u64("--ring-cap", 1000000ULL);
    const std::string weights     = ap.get_str("--weights", "");
    const std::string mpc_csv     = ap.get_str("--mpc-csv", "");

    const bool        trunc       = ap.has_flag("--truncate");
    const uint64_t    open_cap    = (!trunc && is_existing_nonempty_file(ring_path)) ? 0ULL : ring_cap;
    p2c::train::MmapRingBuffer ring;
    if (!ring.open(ring_path, open_cap, trunc)) {
        std::fprintf(stderr, "Error: cannot open ring buffer '%s'\n", ring_path.c_str());
        return 1;
    }

    p2c::search::MpcTable mpc;
    const p2c::search::MpcTable* mpc_ptr = nullptr;
    if (!mpc_csv.empty()) {
        if (!p2c::train::load_calibrated_mpc(mpc_csv, mpc)) {
            std::fprintf(stderr, "Error: failed to load --mpc-csv '%s'\n", mpc_csv.c_str());
            return 1;
        }
        mpc_ptr = &mpc;
    }

    p2c::train::SelfPlayConfig cfg{};
    cfg.num_threads         = std::max(1, ap.get_int("--threads", 4));
    cfg.num_games           = ap.get_int("--games", 1000);
    cfg.tt_mb_per_thread    = static_cast<size_t>(std::max(1, ap.get_int("--tt-mb", 64)));
    cfg.gen0_bootstrap      = ap.has_flag("--gen0");
    cfg.search_depth        = ap.get_int("--depth", 4);
    cfg.endgame_empties     = ap.get_int("--endgame", 12);
    cfg.mpc_enabled              = (mpc_ptr != nullptr);
    cfg.mpc_t_base               = static_cast<float>(ap.get_double("--mpc-t-base", 1.55));
    cfg.opening_random_min_plies = ap.get_int("--opening-min", 8);
    cfg.opening_random_max_plies = ap.get_int("--opening-max", 8);
    cfg.opening_random_plies     = cfg.opening_random_min_plies;
    cfg.epsilon_greedy_prob      = static_cast<float>(ap.get_double("--eps", 0.0));
    cfg.treestrap_enabled        = ap.has_flag("--treestrap");
    cfg.treestrap_min_depth      = ap.get_int("--treestrap-min-depth", 4);
    cfg.treestrap_max_per_game   = ap.get_int("--treestrap-max-game", 50);
    cfg.gen_id                   = static_cast<uint16_t>(ap.get_int("--gen", 0));
    cfg.seed                     = ap.get_u64("--seed", 0x5E1F91A7ULL);

    bool ok = dispatch_eval(mk, weights, [&](const auto& ev) {
        const auto st = p2c::train::run_selfplay(ev, mpc_ptr, ring, cfg);
        ring.sync();
        std::printf("SelfPlay[%s%s]: games=%llu samples=%llu (exact=%llu pass=%llu offpolicy=%llu treestrap=%llu) | "
                    "%.1f games/s, %.0f samples/s (%.2fs)\n",
                    model_kind_name(mk), cfg.gen0_bootstrap ? "/Gen0" : "",
                    static_cast<unsigned long long>(st.games_completed),
                    static_cast<unsigned long long>(st.samples_written),
                    static_cast<unsigned long long>(st.exact_samples),
                    static_cast<unsigned long long>(st.pass_samples),
                    static_cast<unsigned long long>(st.offpolicy_samples),
                    static_cast<unsigned long long>(st.treestrap_samples),
                    st.games_per_sec(), st.samples_per_sec(), st.elapsed_sec);
    });
    return ok ? 0 : 1;
}

inline std::shared_ptr<const p2c::eval::EndgameMoEval> load_eg_mo_file(const std::string& path, bool& ok);
inline std::shared_ptr<const p2c::eval::MidMoEval> load_mid_mo_file(const std::string& path, bool& ok);

template <typename EvalType>
inline bool append_pool_eval_same_type(ModelKind mk, const std::string& path,
                                       const std::string& pwl_csv,
                                       const std::string& fg_csv,
                                       std::vector<EvalType>& out_pool) {
    using namespace p2c::eval;
    (void)mk; (void)pwl_csv; (void)fg_csv;
    if constexpr (std::is_same_v<EvalType, NullEval>) {
        (void)path;
        out_pool.emplace_back();
        return true;
    } else if constexpr (std::is_same_v<EvalType, MobilityEval>) {
        (void)path;
        out_pool.emplace_back();
        return true;
    } else if constexpr (std::is_same_v<EvalType, FusedNTupleEval>) {
        bool file_nonlin = (mk == ModelKind::CandAFull);
        auto w = std::make_shared<FusedNTupleEval::Weights>();
        if (!w->load_p2z(path, &file_nonlin)) {
            std::fprintf(stderr, "Error: failed to load pool Cand A .p2z from '%s'\n", path.c_str());
            return false;
        }
        const bool nonlin = (mk == ModelKind::CandAAuto) ? file_nonlin : (mk == ModelKind::CandAFull);
        FusedNTupleEval ev(w, nonlin);
        if (!pwl_csv.empty() && !ev.load_pwl_csv(pwl_csv)) {
            std::fprintf(stderr, "Error: failed to load pool PWL CSV from '%s'\n", pwl_csv.c_str());
            return false;
        }
        out_pool.push_back(std::move(ev));
        return true;
    } else if constexpr (std::is_same_v<EvalType, L2HybridEval<8>>) {
        auto w = std::make_shared<L2HybridEval<8>::Weights>();
        if (!w->load_p2z(path)) {
            std::fprintf(stderr, "Error: failed to load pool Cand B(32->8) .p2z from '%s'\n", path.c_str());
            return false;
        }
        out_pool.emplace_back(w);
        return true;
    } else if constexpr (std::is_same_v<EvalType, L2HybridEval<16>>) {
        auto w = std::make_shared<L2HybridEval<16>::Weights>();
        if (!w->load_p2z(path)) {
            std::fprintf(stderr, "Error: failed to load pool Cand B(32->16) .p2z from '%s'\n", path.c_str());
            return false;
        }
        out_pool.emplace_back(w);
        return true;
    } else if constexpr (std::is_same_v<EvalType, EoFmEval>) {
        auto w = std::make_shared<EoFmEval::Weights>();
        if (!w->load_p2z(path)) {
            std::fprintf(stderr, "Error: failed to load pool EO-FM 50 .p2z from '%s'\n", path.c_str());
            return false;
        }
        EoFmEval ev(w);
        if (!fg_csv.empty() && !ev.load_fast_gate_csv(fg_csv)) {
            std::fprintf(stderr, "Error: failed to load pool FastGate CSV from '%s'\n", fg_csv.c_str());
            return false;
        }
        out_pool.push_back(std::move(ev));
        return true;
    } else if constexpr (std::is_same_v<EvalType, P2CoreEval>) {
        auto w = std::make_shared<P2CoreEval::Weights>();
        if (!w->load(path)) {
            std::fprintf(stderr, "Error: failed to load pool P2Core .p2z from '%s'\n", path.c_str());
            return false;
        }
        const bool use_nl  = (mk == ModelKind::P2Core || mk == ModelKind::P2CoreNl);
        const bool use_sig = (mk == ModelKind::P2Core || mk == ModelKind::P2CoreSig);
        out_pool.emplace_back(w, use_nl, use_sig);
        return true;
    } else if constexpr (std::is_same_v<EvalType, P2CoreV2Eval>) {
        auto w = std::make_shared<P2CoreV2Eval::Weights>();
        if (!w->load(path)) {
            std::fprintf(stderr, "Error: failed to load pool P2CoreV2 .p2z from '%s'\n", path.c_str());
            return false;
        }
        const bool use_nl  = (mk == ModelKind::P2CoreV2);
        const bool use_sig = (mk == ModelKind::P2CoreV2);
        out_pool.emplace_back(w, use_nl, use_sig);
        return true;
    } else if constexpr (std::is_same_v<EvalType, P2CoreV3Eval>) {
        auto w = std::make_shared<P2CoreV3Eval::Weights>();
        if (!w->load(path)) {
            std::fprintf(stderr, "Error: failed to load pool P2CoreV3 .p2z from '%s'\n", path.c_str());
            return false;
        }
        const bool use_nl  = (mk == ModelKind::P2CoreV3);
        const bool use_sig = false;
        out_pool.emplace_back(w, use_nl, use_sig);
        return true;
    } else if constexpr (std::is_same_v<EvalType, P2CoreV3CanonEval>) {
        auto w = std::make_shared<P2CoreV3Eval::Weights>();
        if (!w->load(path)) {
            std::fprintf(stderr, "Error: failed to load pool P2CoreV3D4 .p2z from '%s'\n", path.c_str());
            return false;
        }
        if (!w->has_canon_v3() && !w->build_canon_v3()) {
            std::fprintf(stderr, "Error: pool P2CoreV3D4 weights failed D4 verification for '%s'\n", path.c_str());
            return false;
        }
        out_pool.emplace_back(w, true, false);
        return true;
    } else if constexpr (std::is_same_v<EvalType, P2CoreV4Eval>) {
        auto w = std::make_shared<P2CoreV4Eval::Weights>();
        if (!w->load(path)) {
            std::fprintf(stderr, "Error: failed to load pool P2CoreV4 .p2z from '%s'\n", path.c_str());
            return false;
        }
        const bool use_nl  = (mk == ModelKind::P2CoreV4);
        const bool use_sig = false;
        out_pool.emplace_back(w, use_nl, use_sig);
        return true;
    } else {
        (void)path;
        return false;
    }
}

inline int cmd_selfplay_dcr(const ArgParser& ap) {
    ModelKind mk = ModelKind::EoFm50;
    const std::string model_str = ap.get_str("--model", "eofm_50");
    if (!parse_model_kind(model_str, mk)) {
        std::fprintf(stderr, "Unknown --model '%s'\n", model_str.c_str());
        return 1;
    }

    const std::string ring_v2_path = ap.get_str("--ring-v2", "replay_v2.ring");
    const uint64_t    ring_cap     = ap.get_u64("--ring-cap", 50000000ULL);
    const bool        truncate         = ap.has_flag("--truncate");
    const bool        record_ownership = ap.has_flag("--record-ownership");
    const std::string weights          = ap.get_str("--weights", "");
    const std::string pool_weights = ap.get_str("--pool-weights", "");
    const std::string mpc_csv      = ap.get_str("--mpc-csv", "");
    const std::string pwl_csv      = ap.get_str("--pwl-csv", "");
    const std::string fg_csv       = ap.get_str("--fg-csv", "");
    const std::string mo_p         = ap.get_str("--eg-mo", "");
    const std::string mid_mo_p     = ap.get_str("--mid-mo", "");

    bool mo_ok = true, mid_mo_ok = true;
    auto mo_eval = load_eg_mo_file(mo_p, mo_ok);
    auto mid_mo_eval = load_mid_mo_file(mid_mo_p, mid_mo_ok);
    if (!mo_ok || !mid_mo_ok) return 1;

    if (!safe_create_parent_dir(ring_v2_path)) return 1;
    const uint64_t open_cap = (is_existing_nonempty_file(ring_v2_path) && !truncate) ? 0ULL : ring_cap;
    p2c::train::MmapRingBufferV2 ring_v2;
    if (!ring_v2.open(ring_v2_path, open_cap, truncate, false, record_ownership)) {
        std::fprintf(stderr, "Error: cannot open v2 ring buffer '%s'\n", ring_v2_path.c_str());
        return 1;
    }

    p2c::search::MpcTable mpc;
    const p2c::search::MpcTable* mpc_ptr = nullptr;
    if (!mpc_csv.empty()) {
        if (!p2c::train::load_calibrated_mpc(mpc_csv, mpc)) {
            std::fprintf(stderr, "Error: failed to load --mpc-csv '%s'\n", mpc_csv.c_str());
            return 1;
        }
        mpc_ptr = &mpc;
    }

    p2c::train::DcrSelfPlayConfig dcfg{};
    dcfg.num_threads       = std::max(1, ap.get_int("--threads", 4));
    dcfg.num_games         = ap.get_int("--games", 1000);
    dcfg.tt_mb_per_thread  = static_cast<size_t>(std::max(1, ap.get_int("--tt-mb", 64)));
    dcfg.d_fast            = ap.get_int("--d-fast", 5);
    dcfg.d_mid             = ap.get_int("--d-mid", 10);
    dcfg.p_mid             = static_cast<float>(ap.get_double("--p-mid", 0.0));
    dcfg.d_mid_mpc_t       = static_cast<float>(ap.get_double("--d-mid-mpc-t", 1.65));
    dcfg.d_deep            = ap.get_int("--d-deep", 12);
    dcfg.d_deep_mpc        = ap.has_flag("--d-deep-mpc");
    dcfg.d_deep_mpc_t      = static_cast<float>(ap.get_double("--d-deep-mpc-t", 2.2));
    dcfg.mpc_t_base        = static_cast<float>(ap.get_double("--mpc-t-base", 1.55));
    dcfg.mpc_dyn_t         = !ap.has_flag("--no-dyn-t");
    dcfg.p_deep            = static_cast<float>(ap.get_double("--p-deep", 0.25));
    dcfg.eg_anchor_empties = ap.get_int("--eg-anchor", 20);
    dcfg.td_lambda         = static_cast<float>(ap.get_double("--td-lambda", 0.75));
    dcfg.clean_v3             = ap.has_flag("--clean-v3");
    dcfg.clean_v4             = ap.has_flag("--clean-v4");
    dcfg.clean_v5             = ap.has_flag("--clean-v5");
    dcfg.clean_v6             = ap.has_flag("--clean-v6");
    dcfg.fork_prob            = static_cast<float>(ap.get_double("--fork-prob", dcfg.clean_v6 ? 0.20 : 0.25));
    dcfg.pool_prob            = static_cast<float>(ap.get_double("--pool-prob", dcfg.clean_v6 ? 0.40 : 0.20));
    dcfg.fast_gate            = ap.has_flag("--fast-gate");
    dcfg.fast_gate_mult       = static_cast<float>(std::clamp(ap.get_double("--fast-gate-mult", 2.5), 0.1, 10.0));
    const bool enable_lmr     = ap.has_flag("--enable-lmr") || ap.has_flag("--mid-lmr");
    dcfg.disable_lmr          = ap.has_flag("--no-lmr") ? true : !enable_lmr;
    dcfg.ood_leaves_per_game  = ap.get_int("--ood-leaves", dcfg.clean_v6 ? 2 : 0);
    dcfg.mid_ood_depth        = ap.get_int("--mid-ood-depth", 8);
    dcfg.mid_ood_mpc_t        = static_cast<float>(ap.get_double("--mid-ood-mpc-t", 1.80));
    dcfg.pv_leaves_per_game   = ap.get_int("--pv-leaves", 2);
    dcfg.pv_leaf_depth        = ap.get_int("--pv-leaf-depth", 6);
    dcfg.early_abort_diff     = ap.get_int("--early-abort-diff", (dcfg.clean_v4 || dcfg.clean_v5 || dcfg.clean_v6) ? 36 : 28);
    dcfg.deviate_prob         = static_cast<float>(ap.get_double("--deviate-prob", dcfg.clean_v6 ? 0.30 : (dcfg.clean_v5 ? 0.35 : 0.30)));
    dcfg.deviate_max_gap_disc = ap.get_int("--deviate-max-gap", dcfg.clean_v6 ? 2 : (dcfg.clean_v5 ? 3 : 2));
    dcfg.pair_prob            = static_cast<float>(ap.get_double("--pair-prob", (dcfg.clean_v5 || dcfg.clean_v6) ? 0.30 : 0.25));
    dcfg.min_record_ply       = ap.get_int("--min-record-ply", (dcfg.clean_v5 || dcfg.clean_v6) ? 9 : 0);
    const bool no_eg_ood      = ap.has_flag("--no-eg-ood");
    dcfg.eg_ood_probe         = (!no_eg_ood) && (dcfg.clean_v5 || dcfg.clean_v6);
    dcfg.eg_ood_prob          = no_eg_ood ? 0.0f : static_cast<float>(ap.get_double("--eg-ood-prob", 0.35));
    dcfg.reuse_eg_tt          = ap.has_flag("--reuse-eg-tt");
    dcfg.raw_td_target        = ap.has_flag("--raw-td-target");
    dcfg.gen_id            = static_cast<uint16_t>(ap.get_int("--gen", 0));
    dcfg.seed              = ap.get_u64("--seed", 0xD0C20001ULL);
    dcfg.mid_mpc_d3        = !ap.has_flag("--no-mid-mpc-d3");
    dcfg.mo_1ply_top_k     = ap.get_int("--mo-1ply-top-k", 5);
    dcfg.etc_min_depth     = ap.get_int("--etc-min-depth", 6);
    dcfg.use_rgsc          = ap.has_flag("--rgsc");
    dcfg.rgsc_tau          = static_cast<float>(ap.get_double("--rgsc-tau", 2.0));
    dcfg.rgsc_min_regret   = static_cast<float>(ap.get_double("--rgsc-min-regret", 3.0));
    dcfg.rgsc_ema_alpha    = static_cast<float>(ap.get_double("--rgsc-ema", 0.35));
    dcfg.use_pfsp          = ap.has_flag("--pfsp");
    dcfg.pfsp_power        = static_cast<float>(ap.get_double("--pfsp-power", 2.0));
    dcfg.ts_per_move       = ap.get_int("--ts-per-move", 0);
    dcfg.ts_min_depth      = ap.get_int("--ts-min-depth", 4);
    dcfg.ts_max_per_game   = ap.get_int("--ts-max-per-game", 24);
    dcfg.record_ownership  = record_ownership;
    dcfg.mo_eval           = mo_eval;
    dcfg.mid_mo_eval       = mid_mo_eval;

    std::vector<std::string> pool_paths;
    if (!pool_weights.empty()) {
        size_t pos = 0;
        while (pos <= pool_weights.size()) {
            const size_t comma = pool_weights.find(',', pos);
            std::string tok = (comma == std::string::npos)
                ? pool_weights.substr(pos)
                : pool_weights.substr(pos, comma - pos);
            const size_t b = tok.find_first_not_of(" \t\r\n");
            if (b != std::string::npos) {
                const size_t e = tok.find_last_not_of(" \t\r\n");
                pool_paths.push_back(tok.substr(b, e - b + 1));
            }
            if (comma == std::string::npos) break;
            pos = comma + 1;
        }
    }

    p2c::train::ForkQueue fork_q;
    bool pool_ok = true;
    bool ok = dispatch_eval(mk, weights, [&](const auto& ev) {
        using EvalType = std::decay_t<decltype(ev)>;
        std::vector<EvalType> pool_evals;
        pool_evals.reserve(pool_paths.size());
        for (const auto& pp : pool_paths) {
            if (!append_pool_eval_same_type<EvalType>(mk, pp, pwl_csv, fg_csv, pool_evals)) {
                pool_ok = false;
                return;
            }
        }
        const auto st = p2c::train::run_selfplay_dcr(ev, pool_evals, mpc_ptr, ring_v2, &fork_q, dcfg);
        ring_v2.sync();
        const double mnps = (st.elapsed_sec > 0.0)
            ? (static_cast<double>(st.total_nodes) / (st.elapsed_sec * 1.0e6)) : 0.0;
        std::printf("SelfPlayDCR[%s]: games=%llu samples=%llu (deep_root=%llu leaf=%llu ood=%llu eg_ood=%llu pairs=%llu exact=%llu fork=%llu pool=%llu ts=%llu rgsc=%llu own=%llu) | ring_size=%llu | %.2f games/s, %.0f samples/s, %.2f MNPS (%.2fs)\n",
                    model_kind_name(mk),
                    static_cast<unsigned long long>(st.games_completed),
                    static_cast<unsigned long long>(st.samples_written),
                    static_cast<unsigned long long>(st.deep_root_samples),
                    static_cast<unsigned long long>(st.leaf_samples),
                    static_cast<unsigned long long>(st.ood_leaf_samples),
                    static_cast<unsigned long long>(st.eg_ood_samples),
                    static_cast<unsigned long long>(st.pair_count),
                    static_cast<unsigned long long>(st.exact_samples),
                    static_cast<unsigned long long>(st.fork_starts),
                    static_cast<unsigned long long>(st.pool_games),
                    static_cast<unsigned long long>(st.ts_samples),
                    static_cast<unsigned long long>(st.rgsc_inserts),
                    static_cast<unsigned long long>(st.own_samples),
                    static_cast<unsigned long long>(ring_v2.size()),
                    st.games_per_sec(), st.samples_per_sec(), mnps, st.elapsed_sec);
        if (dcfg.use_pfsp && !st.pfsp_snapshot.empty()) {
            std::printf("  PFSP pool:");
            for (size_t j = 0; j < st.pfsp_snapshot.size(); ++j) {
                const auto& e = st.pfsp_snapshot[j];
                const double g_w = std::max(0.0, e.wins - 2.0);
                const double g_d = std::max(0.0, e.draws);
                const double g_l = std::max(0.0, e.losses - 2.0);
                const double tot = g_w + g_d + g_l;
                const double wr  = (tot > 0.0) ? ((g_w + 0.5 * g_d) / tot * 100.0) : 50.0;
                std::printf(" opp%zu=%.0f/%.0f/%.0f(%.1f%%)", j, g_w, g_d, g_l, wr);
            }
            std::printf("\n");
        }
    }, pwl_csv, fg_csv);
    ring_v2.close();
    return (ok && pool_ok) ? 0 : 1;
}

inline int cmd_gen_open_dag(const ArgParser& ap) {
    ModelKind mk = ModelKind::P2CoreV2;
    const std::string model_str = ap.get_str("--model", "p2core_v2");
    if (!parse_model_kind(model_str, mk)) {
        std::fprintf(stderr, "Unknown --model '%s'\n", model_str.c_str());
        return 1;
    }

    const std::string out_alias    = ap.get_str("--out", "open_dag.ring");
    const std::string ring_v2_path = ap.get_str("--ring-v2", out_alias);
    const uint64_t    ring_cap     = ap.get_u64("--ring-cap", 500000ULL);
    const bool        truncate     = !ap.has_flag("--no-truncate");
    const std::string weights      = ap.get_str("--weights", "");
    const std::string mpc_csv      = ap.get_str("--mpc-csv", "");
    const std::string pwl_csv      = ap.get_str("--pwl-csv", "");
    const std::string fg_csv       = ap.get_str("--fg-csv", "");

    if (!safe_create_parent_dir(ring_v2_path)) return 1;
    const uint64_t open_cap = (is_existing_nonempty_file(ring_v2_path) && !truncate) ? 0ULL : ring_cap;
    p2c::train::MmapRingBufferV2 ring_v2;
    if (!ring_v2.open(ring_v2_path, open_cap, truncate, false)) {
        std::fprintf(stderr, "Error: cannot open v2 ring buffer '%s'\n", ring_v2_path.c_str());
        return 1;
    }

    p2c::search::MpcTable mpc;
    const p2c::search::MpcTable* mpc_ptr = nullptr;
    if (!mpc_csv.empty()) {
        if (!p2c::train::load_calibrated_mpc(mpc_csv, mpc)) {
            std::fprintf(stderr, "Error: failed to load --mpc-csv '%s'\n", mpc_csv.c_str());
            return 1;
        }
        mpc_ptr = &mpc;
    }

    p2c::train::OpenDagConfig dcfg{};
    dcfg.max_ply          = ap.get_int("--max-ply", 8);
    dcfg.leaf_depth       = ap.get_int("--depth", 12);
    dcfg.mpc_t            = static_cast<float>(ap.get_double("--mpc-t", 2.0));
    dcfg.disable_lmr      = !ap.has_flag("--enable-lmr");
    dcfg.num_threads      = std::max(1, ap.get_int("--threads", 4));
    dcfg.tt_mb_per_thread = static_cast<size_t>(std::max(1, ap.get_int("--tt-mb", 64)));
    dcfg.gen_id           = static_cast<uint16_t>(ap.get_int("--gen", 9));

    bool ok = dispatch_eval(mk, weights, [&](const auto& ev) {
        const auto st = p2c::train::generate_open_dag_ring(ev, mpc_ptr, ring_v2, dcfg);
        ring_v2.sync();
        const double mnps = (st.elapsed_sec > 0.0)
            ? (static_cast<double>(st.total_nodes_searched) / (st.elapsed_sec * 1.0e6)) : 0.0;
        std::printf("OpenDAG[%s]: max_ply=%d nodes=%llu (internal=%llu leaves=%llu) pairs=%llu | d=%d mpc_t=%.2f | %.2f MNPS (%.2fs)\n",
                    model_kind_name(mk),
                    st.max_ply,
                    static_cast<unsigned long long>(st.total_nodes),
                    static_cast<unsigned long long>(st.internal_nodes),
                    static_cast<unsigned long long>(st.leaf_nodes),
                    static_cast<unsigned long long>(st.pair_count),
                    dcfg.leaf_depth,
                    static_cast<double>(dcfg.mpc_t),
                    mnps,
                    st.elapsed_sec);
    }, pwl_csv, fg_csv);
    ring_v2.close();
    return ok ? 0 : 1;
}

template <typename TrainerT, typename SaveFn, typename LoadFn, typename GateFn>
inline int run_train_impl(TrainerT& tr, const ArgParser& ap,
                          SaveFn&& save_fp, LoadFn&& load_fp, GateFn&& gate_fn) {
    const std::string ring_path   = ap.get_str("--ring", "replay.ring");
    const std::string ring_v2_p   = ap.get_str("--ring-v2", "");
    const uint64_t    ring_cap    = ap.get_u64("--ring-cap", 1000000ULL);
    const std::string load_fp_p   = ap.get_str("--load-fp", "");
    const std::string save_fp_p   = ap.get_str("--save-fp", "weights.p2zfp");
    const std::string out_p2z     = ap.get_str("--export-p2z", "weights.p2z");
    const bool        use_v2      = !ring_v2_p.empty();

    p2c::train::MmapRingBuffer ring;
    p2c::train::MmapRingBufferV2 ring_v2;
    if (use_v2) {
        if constexpr (!std::is_same_v<TrainerT, p2c::train::FusedNTupleTrainer>) {
            std::fprintf(stderr, "Error: --ring-v2 requires cand_a / cand_a_auto\n");
            return 1;
        }
        const uint64_t v2_cap = ap.has_flag("--ring-cap") ? ring_cap : 0ULL;
        if (!ring_v2.open(ring_v2_p, v2_cap, false, true) || ring_v2.size() == 0) {
            std::fprintf(stderr, "Error: v2 ring buffer '%s' missing or empty\n", ring_v2_p.c_str());
            return 1;
        }
    } else {
        const uint64_t v1_cap = ap.has_flag("--ring-cap") ? ring_cap : 0ULL;
        if (!ring.open(ring_path, v1_cap, false) || ring.size() == 0) {
            std::fprintf(stderr, "Error: ring buffer '%s' missing or empty\n", ring_path.c_str());
            return 1;
        }
    }

    if (!load_fp_p.empty() && !load_fp(tr, load_fp_p)) {
        std::fprintf(stderr, "Error: failed to load FP32 checkpoint '%s'\n", load_fp_p.c_str());
        return 1;
    }

    p2c::train::TrainConfig tcfg{};
    tcfg.batch_size           = std::max(1, ap.get_int("--batch", 1024));
    tcfg.num_threads          = std::max(1, ap.get_int("--threads", 4));
    tcfg.lr                   = static_cast<float>(ap.get_double("--lr", 0.5));
    tcfg.lambda               = static_cast<float>(ap.get_double("--lambda", 0.5));
    tcfg.bellman_weight       = static_cast<float>(ap.get_double("--bellman", 0.05));
    tcfg.ply_smooth_lambda    = static_cast<float>(ap.get_double("--smooth", 0.0));
    tcfg.treestrap_weight     = static_cast<float>(ap.get_double("--treestrap-weight", 0.25));
    tcfg.leaf_research_weight = static_cast<float>(ap.get_double("--leaf-weight", 0.75));
    const std::string loss_str = ap.get_str("--loss", "huber");
    if (!parse_loss_mode(loss_str, tcfg.loss_mode)) {
        std::fprintf(stderr, "Error: unknown --loss '%s' (expected 'huber' or 'calrank')\n", loss_str.c_str());
        return 1;
    }
    tcfg.wdl_weight        = static_cast<float>(ap.get_double("--wdl-weight", 0.50));
    tcfg.huber_cal_weight  = static_cast<float>(ap.get_double("--huber-cal-weight", 0.20));
    tcfg.wdl_tau           = static_cast<float>(ap.get_double("--wdl-tau", 8.0));
    tcfg.use_sigma_weight  = ap.has_flag("--sigma-weight");
    tcfg.count_damp_n0     = static_cast<float>(ap.get_double("--count-damp-n0", 0.0));
    tcfg.ema_decay         = static_cast<float>(ap.get_double("--ema-decay", 0.0));
    tcfg.pair_rank_enabled = ap.has_flag("--pair-rank");
    const int pair_batch_sz = std::max(0, ap.get_int("--pair-batch", 256));
    tcfg.pair_loss_weight  = static_cast<float>(ap.get_double("--pair-weight", 1.0));
    tcfg.pair_huber_coeff  = static_cast<float>(ap.get_double("--pair-huber", 0.35));
    tcfg.pair_rank_coeff   = static_cast<float>(ap.get_double("--pair-rank-coeff", 0.25));
    tcfg.pair_margin_kappa = static_cast<float>(ap.get_double("--pair-kappa", 0.50));
    tcfg.pair_rank_tau     = static_cast<float>(ap.get_double("--pair-tau", 2.0));
    tcfg.learn_rank_alpha  = ap.has_flag("--learn-alpha");
    tcfg.cal_huber_delta   = static_cast<float>(ap.get_double("--cal-huber-delta", 8.0));
    tcfg.slope_reg_lambda  = static_cast<float>(ap.get_double("--slope-reg", 0.0));
    tcfg.slope_reg_eps     = static_cast<float>(ap.get_double("--slope-reg-eps", 1.0));
    tcfg.eb_kf             = static_cast<float>(ap.get_double("--eb-kf", 0.0));
    tcfg.eb_ks             = static_cast<float>(ap.get_double("--eb-ks", 0.0));
    tcfg.fast_loss_weight  = static_cast<float>(ap.get_double("--fast-loss-weight", 0.0));
    const bool use_cosine_lr  = ap.has_flag("--cosine-lr");
    const double lr_min_ratio = std::clamp(ap.get_double("--lr-min-ratio", 0.10), 0.0, 1.0);
    const int steps        = ap.get_int("--steps", 200);
    const double qat_frac  = ap.get_double("--qat-frac", 0.25);
    const uint64_t seed    = ap.get_u64("--seed", 0x7A411123ULL);
    const int val_n        = std::max(1, ap.get_int("--val-samples", 10000));
    const uint64_t win_sz  = ap.get_u64("--train-window", 0ULL);
    const double recent_ratio = std::clamp(ap.get_double("--recent-ratio", 0.50), 0.0, 1.0);

    const double base_lr   = static_cast<double>(tcfg.lr);
    const int qat_start    = static_cast<int>(static_cast<double>(steps) * (1.0 - std::clamp(qat_frac, 0.0, 1.0)));
    p2c::train::BatchMetrics last_m{};
    std::vector<p2c::train::Sample32Pair> pair_batch;
    uint64_t pair_rng = seed ^ 0x9A1B2C3D4E5F6789ULL;
    const auto t0 = std::chrono::steady_clock::now();

    for (int s = 0; s < steps; ++s) {
        tcfg.qat_enabled = (s >= qat_start);
        if (use_cosine_lr) {
            const double t = (steps > 1) ? (static_cast<double>(s) / static_cast<double>(steps - 1)) : 1.0;
            const double mult = lr_min_ratio + 0.5 * (1.0 - lr_min_ratio) * (1.0 + std::cos(3.14159265358979323846 * t));
            tcfg.lr = static_cast<float>(base_lr * mult);
        } else {
            tcfg.lr = static_cast<float>(tcfg.qat_enabled ? (base_lr * 0.5) : base_lr);
        }
        if (use_v2) {
            if constexpr (std::is_same_v<TrainerT, p2c::train::FusedNTupleTrainer>) {
                auto batch_v2 = p2c::train::detail::sample_batch_v2_from_ring(
                    ring_v2, static_cast<size_t>(tcfg.batch_size),
                    seed + static_cast<uint64_t>(s) * 977ULL, win_sz, recent_ratio
                );
                const std::vector<p2c::train::Sample32Pair>* pair_ptr = nullptr;
                if (tcfg.pair_rank_enabled && pair_batch_sz > 0) {
                    ring_v2.sample_pairs_v2(
                        pair_batch, static_cast<size_t>(pair_batch_sz), win_sz, recent_ratio,
                        static_cast<double>(tcfg.pair_min_diff), static_cast<double>(tcfg.pair_max_diff),
                        pair_rng
                    );
                    if (!pair_batch.empty()) pair_ptr = &pair_batch;
                }
                last_m = tr.train_step_v2(batch_v2, tcfg, pair_ptr);
            }
        } else {
            auto batch = p2c::train::detail::sample_batch_from_ring(ring, static_cast<size_t>(tcfg.batch_size),
                                                                    seed + static_cast<uint64_t>(s) * 977ULL,
                                                                    win_sz, recent_ratio);
            last_m = tr.train_step(batch, tcfg);
        }
    }
    const auto t1 = std::chrono::steady_clock::now();
    const double sec = std::chrono::duration<double>(t1 - t0).count();

    if constexpr (std::is_same_v<TrainerT, p2c::train::FusedNTupleTrainer>) {
        if (tcfg.ema_decay > 0.0f && steps > 0) {
            tr.sync_ema_all(tcfg.ema_decay);
        }
    }

    if (steps > 0 || ap.has_flag("--save-fp")) {
        if (!save_fp(tr, save_fp_p)) {
            std::fprintf(stderr, "Error: failed to save checkpoint '%s'\n", save_fp_p.c_str());
            return 1;
        }
    }

    std::vector<p2c::train::TrainingSample> vals;
    if (use_v2) {
        const auto val_v2 = ring_v2.sample_batch_v2(static_cast<size_t>(val_n), seed ^ 0xBEEFULL, win_sz, recent_ratio);
        vals.reserve(val_v2.size());
        for (const auto& s : val_v2) {
            p2c::train::TrainingSample ts{};
            ts.P = s.P; ts.O = s.O; ts.ply = s.ply; ts.search_depth = s.depth_eff; ts.gen_id = s.gen_id;
            vals.push_back(ts);
        }
    } else {
        auto val_items = p2c::train::detail::sample_batch_from_ring(ring, static_cast<size_t>(val_n), seed ^ 0xBEEFULL, win_sz, recent_ratio);
        vals.reserve(val_items.size());
        for (const auto& it : val_items) vals.push_back(it.sample);
    }

    bool ema_has_state = (steps > 0);
    if constexpr (std::is_same_v<TrainerT, p2c::train::FusedNTupleTrainer>) {
        ema_has_state = ema_has_state || tr.ema_ready();
    }
    const bool use_ema = (tcfg.ema_decay > 0.0f && ema_has_state);
    const auto rep = gate_fn(tr, vals, out_p2z, use_ema, tcfg.eb_kf, tcfg.eb_ks);

    double val_mae = 0.0;
    double mpc_slope = 1.0;
    {
        double mae_sum = 0.0;
        size_t root_cnt = 0;
        double sx = 0.0, sy = 0.0, sxx = 0.0, sxy = 0.0;
        size_t sl_cnt = 0;

        if (use_v2) {
            if constexpr (std::is_same_v<TrainerT, p2c::train::FusedNTupleTrainer>) {
                const uint64_t recent_win = std::min<uint64_t>(ring_v2.size(), 500000ULL);
                const auto diag_v2 = ring_v2.sample_batch_v2(16000, seed ^ 0xD1A600ULL, recent_win, 1.0);
                for (const auto& s : diag_v2) {
                    if ((s.flags & p2c::S32_IS_LEAF_RESEARCH) != 0u) continue;
                    const double pred_d = std::clamp(
                        tr.forward_fp32(s.P, s.O, s.ply, true, use_ema, tcfg.eb_kf, tcfg.eb_ks).pred_discs, -64.0, 64.0
                    );
                    if (root_cnt < 2000u) {
                        mae_sum += std::abs(pred_d - p2c::q8_to_discs(s.td_anchor_q8));
                        ++root_cnt;
                    }
                    if ((s.flags & p2c::S32_ENDGAME_EXACT) == 0u && s.depth_eff > 0 && sl_cnt < 2000u) {
                        const double y_search = p2c::q8_to_discs(s.leaf_val_q8);
                        sx  += pred_d;
                        sy  += y_search;
                        sxx += pred_d * pred_d;
                        sxy += pred_d * y_search;
                        ++sl_cnt;
                    }
                    if (root_cnt >= 2000u && sl_cnt >= 2000u) break;
                }
            }
        } else {
            const uint64_t recent_win = std::min<uint64_t>(ring.size(), 500000ULL);
            auto diag_items = p2c::train::detail::sample_batch_from_ring(
                ring, 16000, seed ^ 0xD1A600ULL, recent_win, 1.0
            );
            for (const auto& it : diag_items) {
                if ((it.sample.flags & p2c::FLAG_TREESTRAP_NODE) != 0u) continue;
                double pred_d = 0.0;
                if constexpr (std::is_same_v<TrainerT, p2c::train::FusedNTupleTrainer>) {
                    pred_d = std::clamp(tr.forward_fp32(it.sample.P, it.sample.O, it.sample.ply, true, use_ema).pred_discs, -64.0, 64.0);
                } else {
                    pred_d = std::clamp(tr.forward_fp32(it.sample.P, it.sample.O, it.sample.ply, true).pred_discs, -64.0, 64.0);
                }
                if (root_cnt < 2000u) {
                    mae_sum += std::abs(pred_d - static_cast<double>(it.sample.final_diff));
                    ++root_cnt;
                }
                if ((it.sample.flags & p2c::FLAG_ENDGAME_EXACT) == 0u && it.sample.search_depth > 0 && sl_cnt < 2000u) {
                    const double y_search = static_cast<double>(it.sample.search_score) / static_cast<double>(p2c::SCORE_UNIT);
                    sx  += pred_d;
                    sy  += y_search;
                    sxx += pred_d * pred_d;
                    sxy += pred_d * y_search;
                    ++sl_cnt;
                }
                if (root_cnt >= 2000u && sl_cnt >= 2000u) break;
            }
        }
        if (root_cnt > 0) val_mae = mae_sum / static_cast<double>(root_cnt);
        if (sl_cnt >= 2) {
            const double n_sl  = static_cast<double>(sl_cnt);
            const double var_x = sxx - (sx * sx) / n_sl;
            const double cov   = sxy - (sx * sy) / n_sl;
            if (var_x > 1e-9) mpc_slope = cov / var_x;
        }
    }

    const double rep_rmse = (last_m.root_count > 0) ? last_m.root_rmse_discs : last_m.rmse_discs;
    if (use_v2) {
        std::string pair_disp;
        auto append_fmt = [&](const char* fmt, auto... vals) {
            char tmp[96];
            const int n = std::snprintf(tmp, sizeof(tmp), fmt, vals...);
            if (n > 0) {
                pair_disp.append(tmp, std::min<size_t>(static_cast<size_t>(n), sizeof(tmp) - 1u));
            }
        };
        if (tcfg.pair_rank_enabled) {
            append_fmt(" PairLoss=%.3f PairAcc=%.1f%%", last_m.pair_loss, last_m.pair_rank_acc * 100.0);
        }
        if (tcfg.fast_loss_weight > 0.0f) {
            append_fmt(" FastLoss=%.3f", last_m.fast_loss);
        }
        if (tcfg.slope_reg_lambda > 0.0f) {
            append_fmt(" SlopeLoss=%.4f", last_m.slope_loss);
        }
        if constexpr (std::is_same_v<TrainerT, p2c::train::FusedNTupleTrainer>) {
            if (tcfg.learn_rank_alpha) {
                double amin = 1.0, amean = 1.0, amax = 1.0;
                tr.alpha_rank_stats(amin, amean, amax);
                append_fmt(" AlphaRank=[%.3f/%.3f/%.3f]", amin, amean, amax);
            }
        }
        std::printf("Train[V2]: steps=%d (%d samples/s) | RootRMSE=%.3f LeafRMSE=%.3f MAE=%.3f Loss=%.3f ValMAE=%.2f MPC_Slope=%.3f%s | "
                    "QuantGate[%s] FP32_RMS=%.4f FP32_Max=%.4f QAT_RMS=%.4f QAT_Max=%.4f\n",
                    steps,
                    static_cast<int>((static_cast<double>(steps) * tcfg.batch_size) / std::max(sec, 1e-6)),
                    rep_rmse, last_m.leaf_rmse_discs, last_m.mae_discs, last_m.total_loss, val_mae, mpc_slope,
                    pair_disp.c_str(),
                    rep.passed ? "PASS" : "FAIL",
                    rep.rms_err_discs, rep.max_err_discs, rep.qat_rms_discs, rep.qat_max_discs);
    } else {
        std::printf("Train: steps=%d (%d samples/s) | RootRMSE=%.3f MAE=%.3f Loss=%.3f ValMAE=%.2f MPC_Slope=%.3f | "
                    "QuantGate[%s] FP32_RMS=%.4f FP32_Max=%.4f QAT_RMS=%.4f QAT_Max=%.4f\n",
                    steps,
                    static_cast<int>((static_cast<double>(steps) * tcfg.batch_size) / std::max(sec, 1e-6)),
                    rep_rmse, last_m.mae_discs, last_m.total_loss, val_mae, mpc_slope,
                    rep.passed ? "PASS" : "FAIL",
                    rep.rms_err_discs, rep.max_err_discs, rep.qat_rms_discs, rep.qat_max_discs);
    }
    return rep.passed ? 0 : 2;
}

inline int cmd_train(const ArgParser& ap) {
    ModelKind mk = ModelKind::CandB8;
    const std::string model_str = ap.get_str("--model", "cand_b8");
    if (!parse_model_kind(model_str, mk)) {
        std::fprintf(stderr, "Unknown --model '%s'\n", model_str.c_str());
        return 1;
    }

    const uint64_t init_seed = ap.get_u64("--seed", 0xB2026001ULL);
    if (mk == ModelKind::CandALinear || mk == ModelKind::CandAFull || mk == ModelKind::CandAAuto) {
        const bool nonlin = (mk == ModelKind::CandAFull);
        p2c::train::FusedNTupleTrainer tr(nonlin);
        if (nonlin) tr.init_phase2_nonlinear(init_seed, true);
        else        tr.init_phase0_zero();
        if (ap.has_flag("--p2-hpf")) {
            tr.set_p2_hpf_enabled(true);
        }
        if (ap.has_flag("--spatial-sub")) {
            tr.set_spatial_sub_enabled(true);
        }
        return run_train_impl(
            tr, ap,
            [](const p2c::train::FusedNTupleTrainer& t, const std::string& p) {
                return p2c::train::save_checkpoint_cand_a(t, p);
            },
            [](p2c::train::FusedNTupleTrainer& t, const std::string& p) {
                return p2c::train::load_checkpoint_cand_a(t, p);
            },
            [](const p2c::train::FusedNTupleTrainer& t, const auto& vals, const std::string& p2z,
               bool use_ema, float eb_kf, float eb_ks) {
                return p2c::train::verify_quantization_gate_cand_a(t, vals, p2z, 3.0, 12.0, use_ema, eb_kf, eb_ks);
            }
        );
    }
    if (mk == ModelKind::CandB8) {
        p2c::train::L2HybridTrainer<8> tr(init_seed);
        return run_train_impl(
            tr, ap,
            [](const p2c::train::L2HybridTrainer<8>& t, const std::string& p) {
                return p2c::train::save_checkpoint_cand_b(t, p);
            },
            [](p2c::train::L2HybridTrainer<8>& t, const std::string& p) {
                return p2c::train::load_checkpoint_cand_b(t, p);
            },
            [](const p2c::train::L2HybridTrainer<8>& t, const auto& vals, const std::string& p2z,
               bool use_ema, float eb_kf, float eb_ks) {
                (void)use_ema; (void)eb_kf; (void)eb_ks;
                return p2c::train::verify_quantization_gate_cand_b(t, vals, p2z, 3.0, 12.0);
            }
        );
    }
    if (mk == ModelKind::CandB16) {
        p2c::train::L2HybridTrainer<16> tr(init_seed);
        return run_train_impl(
            tr, ap,
            [](const p2c::train::L2HybridTrainer<16>& t, const std::string& p) {
                return p2c::train::save_checkpoint_cand_b(t, p);
            },
            [](p2c::train::L2HybridTrainer<16>& t, const std::string& p) {
                return p2c::train::load_checkpoint_cand_b(t, p);
            },
            [](const p2c::train::L2HybridTrainer<16>& t, const auto& vals, const std::string& p2z,
               bool use_ema, float eb_kf, float eb_ks) {
                (void)use_ema; (void)eb_kf; (void)eb_ks;
                return p2c::train::verify_quantization_gate_cand_b(t, vals, p2z, 3.0, 12.0);
            }
        );
    }
    if (mk == ModelKind::EoFm50) {
        std::fprintf(stderr, "Use 'train-eofm' subcommand for eofm_50 training.\n");
        return 1;
    }
    std::fprintf(stderr, "Model '%s' is not trainable.\n", model_str.c_str());
    return 1;
}

inline int cmd_calibrate_mpc(const ArgParser& ap) {
    ModelKind mk = ModelKind::CandB8;
    const std::string model_str = ap.get_str("--model", "cand_b8");
    if (!parse_model_kind(model_str, mk)) return 1;

    const std::string weights   = ap.get_str("--weights", "");
    const std::string pwl_csv   = ap.get_str("--pwl-csv", "");
    const std::string fg_csv    = ap.get_str("--fg-csv", "");
    const std::string ring_path = ap.get_str("--ring", "replay.ring");
    const std::string ring_v2_p = ap.get_str("--ring-v2", "");
    const uint64_t    ring_cap  = ap.get_u64("--ring-cap", 1000000ULL);
    const std::string out_csv   = ap.get_str("--out", "mpc_cal.csv");

    std::vector<p2c::train::TrainingSample> pool;
    p2c::train::MmapRingBuffer ring;
    p2c::train::MmapRingBufferV2 ring_v2;
    if (!ring_v2_p.empty()) {
        const uint64_t v2_cap = ap.has_flag("--ring-cap") ? ring_cap : 0ULL;
        if (!ring_v2.open(ring_v2_p, v2_cap, false, true) || ring_v2.size() == 0) {
            std::fprintf(stderr, "Error: v2 ring buffer '%s' missing or empty\n", ring_v2_p.c_str());
            return 1;
        }
        pool = p2c::train::collect_calib_pool_v2(ring_v2, 120000);
    } else {
        const uint64_t v1_cap = ap.has_flag("--ring-cap") ? ring_cap : 0ULL;
        if (ring.open(ring_path, v1_cap, false) && ring.size() > 0) {
            pool = p2c::train::collect_calib_pool(ring, 100000);
        }
    }
    if (pool.empty()) {
        // Fallback: generate XOT midgame rollouts for calibration
        auto ops = p2c::arena::generate_xot_openings(256, 0xC411B00ULL);
        for (const auto& op : ops) {
            p2c::Board b = op.board;
            int ply = op.ply;
            for (int step = 0; step < 36; ++step) {
                uint64_t m = p2c::bb::get_moves(b.P, b.O);
                if (!m) {
                    if (!p2c::bb::get_moves(b.O, b.P)) break;
                    b = p2c::apply_pass(b);
                    continue;
                }
                pool.push_back(p2c::train::TrainingSample{
                    b.P, b.O, 0, 0, static_cast<uint8_t>(ply), 0, 0, 0
                });
                const int sq = p2c::bb::ctz(m);
                b = p2c::apply_move(b, sq, p2c::bb::calc_flip(b.P, b.O, sq));
                ++ply;
            }
        }
    }

    p2c::train::MpcCalibConfig mcfg{};
    const int def_mpc_d       = (mk == ModelKind::EoFm50 || mk == ModelKind::P2Core || mk == ModelKind::P2CoreLin || mk == ModelKind::P2CoreNl || mk == ModelKind::P2CoreSig || mk == ModelKind::P2CoreV2 || mk == ModelKind::P2CoreV2Lin || mk == ModelKind::P2CoreV3 || mk == ModelKind::P2CoreV3Lin || mk == ModelKind::P2CoreV3D4 || mk == ModelKind::P2CoreV4 || mk == ModelKind::P2CoreV4Lin) ? 16 : 8;
    mcfg.max_depth            = ap.get_int("--max-depth", def_mpc_d);
    mcfg.samples_per_bucket   = ap.get_int("--samples-per-bucket", 384);
    mcfg.high_depth_samples   = ap.get_int("--high-depth-samples", 0);
    mcfg.num_threads          = ap.get_int("--threads", 4);
    mcfg.calibrate_endgame    = !ap.has_flag("--no-eg-calib");
    mcfg.eg_max_empties       = ap.get_int("--eg-max", 22);
    mcfg.eg_samples_per_empty = ap.get_int("--eg-samples", 192);
    mcfg.eg_k_scale           = static_cast<float>(ap.get_double("--eg-k-scale", 0.78));
    mcfg.eg_use_pava          = ap.has_flag("--eg-pava");

    bool saved_ok = false;
    bool ok = dispatch_eval(mk, weights, [&](const auto& ev) {
        const auto cr = p2c::train::calibrate_mpc(ev, pool, out_csv, mcfg);
        saved_ok = cr.saved;
        std::printf("CalibrateMPC[%s]: saved=%d pairs_fitted=%d eg_pairs_fitted=%d nodes=%llu (%.2fs) -> %s\n",
                    model_kind_name(mk), cr.saved ? 1 : 0, cr.pairs_fitted, cr.eg_pairs_fitted,
                    static_cast<unsigned long long>(cr.nodes), cr.elapsed_sec, out_csv.c_str());
        if constexpr (std::decay_t<decltype(ev)>::kHasFastGate) {
            std::printf("FastGateSigma(discs)=[%.2f, %.2f, %.2f, %.2f, %.2f, %.2f]\n",
                        cr.fast_gate_sigma[0] / 128.0f, cr.fast_gate_sigma[1] / 128.0f,
                        cr.fast_gate_sigma[2] / 128.0f, cr.fast_gate_sigma[3] / 128.0f,
                        cr.fast_gate_sigma[4] / 128.0f, cr.fast_gate_sigma[5] / 128.0f);
        }
    }, pwl_csv, fg_csv);
    return (ok && saved_ok) ? 0 : 1;
}

inline int cmd_calibrate_pwl(const ArgParser& ap) {
    ModelKind mk = ModelKind::CandAAuto;
    const std::string model_str = ap.get_str("--model", "cand_a_auto");
    if (!parse_model_kind(model_str, mk)) return 1;
    if (mk != ModelKind::CandALinear && mk != ModelKind::CandAFull && mk != ModelKind::CandAAuto) {
        std::fprintf(stderr, "Error: calibrate-pwl supports Cand A models only (got '%s')\n", model_str.c_str());
        return 1;
    }

    const std::string weights     = ap.get_str("--weights", "");
    const std::string ring_v2_p   = ap.get_str("--ring-v2", "");
    const uint64_t    ring_cap    = ap.get_u64("--ring-cap", 50000000ULL);
    const std::string out_csv     = ap.get_str("--out", "pwl_cal.csv");
    const size_t      max_samples = static_cast<size_t>(std::max(100, ap.get_int("--samples", 120000)));

    if (ring_v2_p.empty()) {
        std::fprintf(stderr, "Error: calibrate-pwl requires --ring-v2 <path>\n");
        return 1;
    }
    p2c::train::MmapRingBufferV2 ring_v2;
    const uint64_t v2_cap = ap.has_flag("--ring-cap") ? ring_cap : 0ULL;
    if (!ring_v2.open(ring_v2_p, v2_cap, false, true) || ring_v2.size() == 0) {
        std::fprintf(stderr, "Error: v2 ring buffer '%s' missing or empty\n", ring_v2_p.c_str());
        return 1;
    }

    // Collect clean non-leaf samples with weight_q8 > 0 and |y| <= 36 discs
    struct PwlObs {
        int     ply_c = 0;
        int32_t v_raw_sc = 0;
        double  y = 0.0;
        bool    is_mpc_subset = false;
    };

    bool saved_ok = false;
    bool ok = dispatch_eval(mk, weights, [&](const auto& ev) {
        using EvalT = std::decay_t<decltype(ev)>;
        if constexpr (!std::is_same_v<EvalT, p2c::eval::FusedNTupleEval>) {
            (void)max_samples;
            return;
        } else {
            std::vector<PwlObs> obs;
            obs.reserve(max_samples);

            double s11[60]{}, s12[60]{}, s22[60]{}, b1[60]{}, b2[60]{};
            int cnt[60]{};

            const size_t chunk = 16384u;
            const size_t max_draws = max_samples * 6u;
            size_t drawn = 0;
            uint64_t chunk_idx = 0;
            while (obs.size() < max_samples && drawn < max_draws) {
                const auto batch = ring_v2.sample_batch_v2(
                    chunk, 0x901C4100ULL + chunk_idx * 977ULL, 0ULL, 0.50
                );
                if (batch.empty()) break;
                ++chunk_idx;
                drawn += batch.size();

                for (const auto& s : batch) {
                    if ((s.flags & p2c::S32_IS_LEAF_RESEARCH) != 0u || s.weight_q8 == 0u) continue;
                    const int ts_bk = p2c::train::sample_ts_bound_kind(s);
                    if (ts_bk == 1 || ts_bk == -1) continue;
                    const bool is_exact = ((s.flags & p2c::S32_ENDGAME_EXACT) != 0u);
                    const double y = p2c::q8_to_discs(is_exact ? s.td_anchor_q8 : s.leaf_val_q8);
                    if (std::abs(y) > 36.0) continue;

                    const int ply_c = std::clamp<int>(s.ply, 0, 59);
                    const int32_t raw_sc = static_cast<int32_t>(ev.evaluate_stateless(s.P, s.O, s.ply).score);
                    const double v_d = static_cast<double>(raw_sc) / static_cast<double>(p2c::SCORE_UNIT);
                    const double v_in  = std::clamp(v_d, -10.0, 10.0);
                    const double v_out = v_d - v_in;

                    s11[ply_c] += v_in * v_in;
                    s12[ply_c] += v_in * v_out;
                    s22[ply_c] += v_out * v_out;
                    b1[ply_c]  += v_in * y;
                    b2[ply_c]  += v_out * y;
                    ++cnt[ply_c];

                    const bool is_mpc = (!is_exact && s.depth_eff > 0);
                    obs.push_back(PwlObs{ply_c, raw_sc, y, is_mpc});
                    if (obs.size() >= max_samples) break;
                }
            }

            double a1_raw[60]{}, a2_raw[60]{};
            bool solved[60]{};
            for (int p = 0; p < 60; ++p) {
                a1_raw[p] = 1.0;
                a2_raw[p] = 1.0;
                if (cnt[p] >= 32 && s11[p] > 1.0) {
                    const double det = s11[p] * s22[p] - s12[p] * s12[p];
                    if (s22[p] > 10.0 && det > 1e-6 * s11[p] * s22[p]) {
                        a1_raw[p] = (s22[p] * b1[p] - s12[p] * b2[p]) / det;
                        a2_raw[p] = (-s12[p] * b1[p] + s11[p] * b2[p]) / det;
                    } else {
                        a1_raw[p] = b1[p] / s11[p];
                        a2_raw[p] = a1_raw[p];
                    }
                    solved[p] = true;
                }
            }

            // Fallback unsolved plies to nearest solved ply of same parity
            for (int p = 0; p < 60; ++p) {
                if (solved[p]) continue;
                int best_q = -1;
                int best_d = 999;
                for (int q = 0; q < 60; ++q) {
                    if (((q & 1) == (p & 1)) && solved[q]) {
                        const int d = std::abs(q - p);
                        if (d < best_d) {
                            best_d = d;
                            best_q = q;
                        }
                    }
                }
                if (best_q >= 0) {
                    a1_raw[p] = a1_raw[best_q];
                    a2_raw[p] = a2_raw[best_q];
                }
            }

            // Same-parity 3-point smoothing (0.25*[p-2] + 0.50*[p] + 0.25*[p+2]) & clamp [0.85, 1.25]
            p2c::eval::PwlCalTable cal;
            cal.enabled = true;
            double a1_min = 99.0, a1_max = 0.0, a1_sum = 0.0;
            double a2_min = 99.0, a2_max = 0.0, a2_sum = 0.0;
            for (int p = 0; p < 60; ++p) {
                double s1 = 0.0, s2 = 0.0;
                if (p >= 2 && p + 2 < 60) {
                    s1 = 0.25 * a1_raw[p - 2] + 0.50 * a1_raw[p] + 0.25 * a1_raw[p + 2];
                    s2 = 0.25 * a2_raw[p - 2] + 0.50 * a2_raw[p] + 0.25 * a2_raw[p + 2];
                } else if (p < 2) {
                    s1 = 0.75 * a1_raw[p] + 0.25 * a1_raw[p + 2];
                    s2 = 0.75 * a2_raw[p] + 0.25 * a2_raw[p + 2];
                } else {
                    s1 = 0.25 * a1_raw[p - 2] + 0.75 * a1_raw[p];
                    s2 = 0.25 * a2_raw[p - 2] + 0.75 * a2_raw[p];
                }
                s1 = std::clamp(s1, 0.85, 1.25);
                s2 = std::clamp(s2, 0.85, 1.25);
                cal.m1[static_cast<size_t>(p)] = static_cast<int32_t>(std::lround(s1 * 65536.0));
                cal.m2[static_cast<size_t>(p)] = static_cast<int32_t>(std::lround(s2 * 65536.0));
                a1_min = std::min(a1_min, s1); a1_max = std::max(a1_max, s1); a1_sum += s1;
                a2_min = std::min(a2_min, s2); a2_max = std::max(a2_max, s2); a2_sum += s2;
            }

            if (!cal.save_csv(out_csv)) {
                std::fprintf(stderr, "Error: failed to write PWL CSV '%s'\n", out_csv.c_str());
                return;
            }
            saved_ok = true;

            auto compute_slope = [&](bool mpc_only, bool apply_cal) -> double {
                double sx = 0.0, sy = 0.0, sxx = 0.0, sxy = 0.0;
                size_t n = 0;
                for (const auto& o : obs) {
                    if (mpc_only && !o.is_mpc_subset) continue;
                    const int32_t sc = apply_cal ? p2c::eval::apply_pwl_exact(o.v_raw_sc, o.ply_c, cal) : o.v_raw_sc;
                    const double x = static_cast<double>(sc) / static_cast<double>(p2c::SCORE_UNIT);
                    sx  += x;
                    sy  += o.y;
                    sxx += x * x;
                    sxy += x * o.y;
                    ++n;
                }
                if (n < 2u) return 1.0;
                const double nd = static_cast<double>(n);
                const double vx = sxx - (sx * sx) / nd;
                const double cv = sxy - (sx * sy) / nd;
                return (vx > 1e-9) ? (cv / vx) : 1.0;
            };

            const double mpc_before = compute_slope(true,  false);
            const double mpc_after  = compute_slope(true,  true);
            const double all_before = compute_slope(false, false);
            const double all_after  = compute_slope(false, true);

            std::printf("CalibratePWL[%s]: n_clean=%zu | MPC_Slope: %.4f -> %.4f | CleanSlope: %.4f -> %.4f | "
                        "a1=[%.3f/%.3f/%.3f] a2=[%.3f/%.3f/%.3f] -> %s\n",
                        model_kind_name(mk), obs.size(),
                        mpc_before, mpc_after, all_before, all_after,
                        a1_min, a1_sum / 60.0, a1_max,
                        a2_min, a2_sum / 60.0, a2_max,
                        out_csv.c_str());
        }
    });
    return (ok && saved_ok) ? 0 : 1;
}

inline int cmd_train_eg_mo_v1(const ArgParser& ap) {
    const std::string ring_v2_p = ap.get_str("--ring-v2", "");
    const uint64_t    ring_cap  = ap.get_u64("--ring-cap", 50000000ULL);
    const std::string out_path  = ap.get_str("--out", "eg_mo.egmo");
    const int         steps     = std::max(100, ap.get_int("--steps", 6000));
    const int         batch_sz  = std::clamp(ap.get_int("--batch", 1024), 64, 8192);
    const double      base_lr   = std::clamp(ap.get_double("--lr", 0.05), 1e-4, 1.0);
    const int         nthreads  = std::max(1, ap.get_int("--threads", 4));

    if (ring_v2_p.empty()) {
        std::fprintf(stderr, "Error: train-eg-mo requires --ring-v2 <path>\n");
        return 1;
    }
    p2c::train::MmapRingBufferV2 ring_v2;
    const uint64_t v2_cap = ap.has_flag("--ring-cap") ? ring_cap : 0ULL;
    if (!ring_v2.open(ring_v2_p, v2_cap, false, true) || ring_v2.size() == 0) {
        std::fprintf(stderr, "Error: v2 ring buffer '%s' missing or empty\n", ring_v2_p.c_str());
        return 1;
    }

    struct MoSample {
        uint64_t P;
        uint64_t O;
        float    y;
        uint8_t  empties;
        uint8_t  par;
    };

    const size_t target_pool = 360000u;
    const size_t val_target  = 10000u;
    std::vector<MoSample> pool;
    std::vector<MoSample> val;
    pool.reserve(target_pool);
    val.reserve(val_target);
    std::unordered_set<uint64_t> seen_keys;
    seen_keys.reserve(target_pool + val_target);

    const size_t max_draws = (target_pool + val_target) * 10u;
    size_t drawn = 0u;
    uint64_t chunk_idx = 0u;
    while ((pool.size() < target_pool || val.size() < val_target) && drawn < max_draws) {
        const auto batch = ring_v2.sample_batch_v2(
            16384u, 0xE6300001ULL + chunk_idx * 1013ULL, 0ULL, 0.50
        );
        if (batch.empty()) break;
        ++chunk_idx;
        drawn += batch.size();
        for (const auto& s : batch) {
            if ((s.flags & p2c::S32_IS_LEAF_RESEARCH) != 0u || s.weight_q8 == 0u) continue;
            const int ts_bk = p2c::train::sample_ts_bound_kind(s);
            if (ts_bk == 1 || ts_bk == -1) continue;
            const int emp = 64 - p2c::bb::popcount(s.P | s.O);
            if (emp < 6 || emp > 26) continue;
            const uint64_t key = p2c::hash_board_d4_canonical(s.P, s.O);
            const bool is_val = ((key % 20ULL) == 0ULL);
            if (is_val) {
                if (val.size() >= val_target) continue;
            } else {
                if (pool.size() >= target_pool) continue;
            }
            if (!seen_keys.insert(key).second) continue;
            const int16_t raw_q8 = (s.flags & p2c::S32_ENDGAME_EXACT)
                ? s.td_anchor_q8
                : ((s.td_anchor_q8 != 0) ? s.td_anchor_q8 : s.leaf_val_q8);
            const float y = static_cast<float>(std::clamp(p2c::q8_to_discs(raw_q8), -64.0, 64.0));
            const MoSample ms{s.P, s.O, y, static_cast<uint8_t>(emp), static_cast<uint8_t>(emp & 1)};
            if (is_val) val.push_back(ms);
            else        pool.push_back(ms);
            if (pool.size() >= target_pool && val.size() >= val_target) break;
        }
    }
    if (pool.size() < 256u) {
        std::fprintf(stderr, "Error: insufficient endgame [6..26] samples in '%s' (got %zu)\n",
                     ring_v2_p.c_str(), pool.size());
        return 1;
    }

    constexpr int kStates = p2c::eval::EndgameMoEval::kNumStates;
    constexpr int kPats   = p2c::eval::EndgameMoEval::kNumPatterns;
    constexpr int kTotalW = p2c::eval::EndgameMoEval::kNumParities * kStates;
    const auto& cmap = p2c::eval::EndgameMoEval::tables().canon_map;

    std::vector<float> w_fp(static_cast<size_t>(kTotalW), 0.0f);
    std::vector<float> m_w(static_cast<size_t>(kTotalW), 0.0f);
    std::vector<float> v_w(static_cast<size_t>(kTotalW), 0.0f);
    std::vector<uint16_t> t_w(static_cast<size_t>(kTotalW), 0u);
    std::vector<float> grad_acc(static_cast<size_t>(kTotalW), 0.0f);
    std::vector<int>   seen_step(static_cast<size_t>(kTotalW), 0);
    std::vector<int>   touched;
    touched.reserve(static_cast<size_t>(batch_sz) * static_cast<size_t>(kPats));

    float b_fp[2]{0.0f, 0.0f};
    float m_b[2]{0.0f, 0.0f};
    float v_b[2]{0.0f, 0.0f};
    uint16_t t_b[2]{0u, 0u};

    auto eval_fp_val = [&](double& out_mae, double& out_rmse) {
        if (val.empty()) { out_mae = 0.0; out_rmse = 0.0; return; }
        double abs_s = 0.0, sq_s = 0.0;
        for (const auto& s : val) {
            uint32_t off[kPats];
            p2c::eval::EndgameMoEval::compute_offsets(s.P, s.O, off);
            const size_t base = static_cast<size_t>(s.par) * kStates;
            float pred = b_fp[s.par];
            for (int p = 0; p < kPats; ++p) {
                pred += w_fp[base + cmap[off[p]]];
            }
            const double d = static_cast<double>(pred - s.y);
            abs_s += std::abs(d);
            sq_s  += d * d;
        }
        const double inv = 1.0 / static_cast<double>(val.size());
        out_mae  = abs_s * inv;
        out_rmse = std::sqrt(sq_s * inv);
    };

    double mae0 = 0.0, rmse0 = 0.0;
    eval_fp_val(mae0, rmse0);

    struct ThreadGradBuf {
        std::vector<uint32_t> idx;
        std::vector<float>    val;
    };
    const int n_work = std::min(nthreads, batch_sz / 16);
    std::vector<ThreadGradBuf> tbufs(static_cast<size_t>(std::max(1, n_work)));
    for (auto& tb : tbufs) {
        tb.idx.reserve(static_cast<size_t>(batch_sz) * static_cast<size_t>(kPats) / static_cast<size_t>(tbufs.size()) + 64u);
        tb.val.reserve(tb.idx.capacity());
    }

    const auto t0 = std::chrono::steady_clock::now();
    uint64_t rng = 0x51A7E630ULL;
    auto next_u64 = [&]() noexcept -> uint64_t {
        uint64_t z = (rng += 0x9E3779B97F4A7C15ULL);
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
        return z ^ (z >> 31);
    };

    constexpr float kBeta1 = 0.9f;
    constexpr float kBeta2 = 0.999f;
    constexpr float kEps   = 1e-8f;
    constexpr float kWd    = 1e-4f;
    constexpr float kHuber = 6.0f;
    constexpr double kPi   = 3.14159265358979323846;

    std::vector<uint32_t> batch_idx(static_cast<size_t>(batch_sz));
    std::array<float, 256> inv_bc1_lut{};
    std::array<float, 4096> inv_bc2_lut{};
    inv_bc1_lut[0] = 1.0f;
    inv_bc2_lut[0] = 1.0f;
    {
        double p1 = 1.0, p2 = 1.0;
        for (size_t i = 1; i < 256; ++i) {
            p1 *= static_cast<double>(kBeta1);
            inv_bc1_lut[i] = static_cast<float>(1.0 / (1.0 - p1));
        }
        for (size_t i = 1; i < 4096; ++i) {
            p2 *= static_cast<double>(kBeta2);
            inv_bc2_lut[i] = static_cast<float>(1.0 / (1.0 - p2));
        }
    }

    p2c::train::detail::LocalTrainerPool pool_v1(std::max(1, static_cast<int>(tbufs.size())));

    for (int st = 1; st <= steps; ++st) {
        for (int i = 0; i < batch_sz; ++i) {
            batch_idx[static_cast<size_t>(i)] = static_cast<uint32_t>(next_u64() % pool.size());
        }

        const int tw = static_cast<int>(tbufs.size());
        std::vector<float> bgrad_t(static_cast<size_t>(tw) * 2u, 0.0f);
        auto run_slice = [&](int tid) {
            auto& tb = tbufs[static_cast<size_t>(tid)];
            tb.idx.clear();
            tb.val.clear();
            float gb0 = 0.0f, gb1 = 0.0f;
            const int i0 = (batch_sz * tid) / tw;
            const int i1 = (batch_sz * (tid + 1)) / tw;
            const float inv_b = 1.0f / static_cast<float>(batch_sz);

            for (int i = i0; i < i1; ++i) {
                const auto& s = pool[batch_idx[static_cast<size_t>(i)]];
                uint32_t off[kPats];
                p2c::eval::EndgameMoEval::compute_offsets(s.P, s.O, off);
                const size_t base = static_cast<size_t>(s.par) * kStates;
                float pred = b_fp[s.par];
                uint32_t coff[kPats];
                for (int p = 0; p < kPats; ++p) {
                    const uint32_t ci = static_cast<uint32_t>(base) + cmap[off[p]];
                    coff[p] = ci;
                    pred += w_fp[ci];
                }
                const float err = pred - s.y;
                const float g   = std::clamp(err, -kHuber, kHuber) * inv_b;
                if (s.par == 0) gb0 += g;
                else            gb1 += g;
                for (int p = 0; p < kPats; ++p) {
                    tb.idx.push_back(coff[p]);
                    tb.val.push_back(g);
                }
            }
            bgrad_t[static_cast<size_t>(tid) * 2u + 0u] = gb0;
            bgrad_t[static_cast<size_t>(tid) * 2u + 1u] = gb1;
        };

        pool_v1.run(run_slice);

        float bg[2]{0.0f, 0.0f};
        for (int t = 0; t < tw; ++t) {
            bg[0] += bgrad_t[static_cast<size_t>(t) * 2u + 0u];
            bg[1] += bgrad_t[static_cast<size_t>(t) * 2u + 1u];
        }

        touched.clear();
        for (const auto& tb : tbufs) {
            const size_t m = tb.idx.size();
            for (size_t k = 0; k < m; ++k) {
                const uint32_t idx = tb.idx[k];
                if (seen_step[idx] != st) {
                    seen_step[idx] = st;
                    grad_acc[idx]  = tb.val[k];
                    touched.push_back(static_cast<int>(idx));
                } else {
                    grad_acc[idx] += tb.val[k];
                }
            }
        }

        const double warmup = (st <= 200) ? (0.1 + 0.9 * static_cast<double>(st) / 200.0) : 1.0;
        const double prog = static_cast<double>(st) / static_cast<double>(steps);
        const double cos_d = 0.05 + 0.95 * 0.5 * (1.0 + std::cos(kPi * prog));
        const float lr = static_cast<float>(base_lr * warmup * cos_d);

        for (int par = 0; par < 2; ++par) {
            if (bg[par] == 0.0f) continue;
            if (t_b[par] < 65535u) ++t_b[par];
            const uint16_t tc = t_b[par];
            const float inv_bc1 = (tc < 256u)  ? inv_bc1_lut[tc]  : 1.0f;
            const float inv_bc2 = (tc < 4096u) ? inv_bc2_lut[tc] : 1.0f;
            m_b[par] = kBeta1 * m_b[par] + (1.0f - kBeta1) * bg[par];
            v_b[par] = kBeta2 * v_b[par] + (1.0f - kBeta2) * (bg[par] * bg[par]);
            const float mh = m_b[par] * inv_bc1;
            const float vh = v_b[par] * inv_bc2;
            b_fp[par] -= lr * mh / (std::sqrt(vh) + kEps);
        }

        for (int idx : touched) {
            const size_t u = static_cast<size_t>(idx);
            if (t_w[u] < 65535u) ++t_w[u];
            const uint16_t tc = t_w[u];
            const float inv_bc1 = (tc < 256u)  ? inv_bc1_lut[tc]  : 1.0f;
            const float inv_bc2 = (tc < 4096u) ? inv_bc2_lut[tc] : 1.0f;
            const float g = grad_acc[u];
            const float m = kBeta1 * m_w[u] + (1.0f - kBeta1) * g;
            const float v = kBeta2 * v_w[u] + (1.0f - kBeta2) * (g * g);
            m_w[u] = m;
            v_w[u] = v;
            const float mh = m * inv_bc1;
            const float vh = v * inv_bc2;
            const float wi = w_fp[u];
            w_fp[u] = wi * (1.0f - lr * kWd) - lr * mh / (std::sqrt(vh) + kEps);
        }
    }

    double mae1 = 0.0, rmse1 = 0.0;
    eval_fp_val(mae1, rmse1);

    auto mo = std::make_shared<p2c::eval::EndgameMoEval>();
    for (int par = 0; par < 2; ++par) {
        const long bq = std::lround(static_cast<double>(b_fp[par]) * 512.0);
        mo->bias[par] = static_cast<int32_t>(std::clamp<long>(bq, -2000000L, 2000000L));
        const size_t base = static_cast<size_t>(par) * kStates;
        for (int s = 0; s < kStates; ++s) {
            const float wf = w_fp[base + cmap[static_cast<size_t>(s)]];
            const long wq = std::lround(static_cast<double>(wf) * 512.0);
            mo->weights[par][s] = static_cast<int16_t>(std::clamp<long>(wq, -32767L, 32767L));
        }
    }
    mo->symmetrize();
    mo->loaded = true;

    double q_abs = 0.0;
    for (const auto& s : val) {
        const double pred = static_cast<double>(mo->evaluate(s.P, s.O, s.empties))
                          / static_cast<double>(p2c::SCORE_UNIT);
        q_abs += std::abs(pred - static_cast<double>(s.y));
    }
    const double q_mae = val.empty() ? 0.0 : (q_abs / static_cast<double>(val.size()));

    if (!safe_create_parent_dir(out_path)) return 1;
    if (!mo->save(out_path)) {
        std::fprintf(stderr, "Error: failed to save EndgameMoEval to '%s'\n", out_path.c_str());
        return 1;
    }

    const double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    std::printf("TrainEgMo: pool=%zu val=%zu steps=%d | ValMAE: %.3f -> %.3f (RMSE %.3f, QuantMAE=%.3f) | %.2fs -> %s\n",
                pool.size(), val.size(), steps, mae0, mae1, rmse1, q_mae, sec, out_path.c_str());
    return 0;
}

inline int cmd_train_eg_mo_v3(const ArgParser& ap) {
    const std::string ring_v2_p       = ap.get_str("--ring-v2", "");
    const std::string ring_v2_extra_p = ap.get_str("--ring-v2-extra", "");
    const uint64_t    ring_cap        = ap.get_u64("--ring-cap", 50000000ULL);
    const std::string out_path        = ap.get_str("--out", "eg_mo_v3.egmo");
    const int         num_stages      = (ap.get_int("--v3-stages", 1) == 2) ? 2 : 1;
    const uint64_t    max_samples     = std::max<uint64_t>(256ULL, ap.get_u64("--max-samples", 2500000ULL));
    const int         epochs          = std::clamp(ap.get_int("--epochs", 30), 1, 500);
    const double      base_lr         = std::clamp(ap.get_double("--lr", 0.08), 1e-4, 2.0);
    const double      huber_delta     = std::clamp(ap.get_double("--huber-delta", 4.0), 0.5, 32.0);
    const int         nthreads        = std::max(1, ap.get_int("--threads", 4));

    if (ring_v2_p.empty()) {
        std::fprintf(stderr, "Error: train-eg-mo --v3 requires --ring-v2 <path>\n");
        return 1;
    }
    if (!safe_create_parent_dir(out_path)) return 1;

    const uint64_t v2_cap = ap.has_flag("--ring-cap") ? ring_cap : 0ULL;
    std::vector<std::string> ring_paths;
    ring_paths.push_back(ring_v2_p);
    if (!ring_v2_extra_p.empty()) {
        ring_paths.push_back(ring_v2_extra_p);
    }

    constexpr int kStates = p2c::eval::EndgameMoEval::kV3NumStates;
    constexpr int kPats   = p2c::eval::EndgameMoEval::kV3NumPatterns;
    const auto& tbl  = p2c::eval::EndgameMoEval::tables_v3();
    const auto& cmap = tbl.canon_map;
    const auto& po   = tbl.pat_offset;

    struct alignas(32) CompactSampleV3 {
        uint16_t local_c[kPats];
        int8_t   y_q2;
        uint8_t  empties;
        uint8_t  weight_q6;
        uint8_t  pad;
    };
    static_assert(sizeof(CompactSampleV3) == 32, "CompactSampleV3 must be 32 bytes");

    constexpr size_t kMaxVal = 100000u;
    std::vector<CompactSampleV3> train_samples;
    std::vector<CompactSampleV3> val_samples;
    train_samples.reserve(static_cast<size_t>(std::min<uint64_t>(max_samples, 2500000ULL)));
    val_samples.reserve(std::min<size_t>(kMaxVal, 100000u));

    std::unordered_set<uint64_t> seen_keys;
    seen_keys.reserve(static_cast<size_t>(std::min<uint64_t>(max_samples + kMaxVal, 2600000ULL)));

    const auto t0 = std::chrono::steady_clock::now();
    uint64_t scanned_total = 0;
    uint64_t outliers_skipped = 0;

    for (size_t ri = 0; ri < ring_paths.size(); ++ri) {
        const auto& rpath = ring_paths[ri];
        if (train_samples.size() >= max_samples && val_samples.size() >= kMaxVal) break;

        const uint64_t rcap = (ri == 0) ? v2_cap : 0ULL;
        p2c::train::MmapRingBufferV2 ring;
        if (!ring.open(rpath, rcap, false, true) || ring.size() == 0) {
            std::fprintf(stderr, "Error: v2 ring buffer '%s' missing or empty\n", rpath.c_str());
            return 1;
        }
        const uint64_t rsz = ring.size();
        for (uint64_t k = rsz; k > 0ULL; --k) {
            if (train_samples.size() >= max_samples && val_samples.size() >= kMaxVal) break;
            ++scanned_total;
            const auto& s = ring.at_logical(k - 1ULL);
            if (s.weight_q8 == 0u || (s.flags & p2c::S32_IS_LEAF_RESEARCH) != 0u) continue;
            const int ts_bk = p2c::train::sample_ts_bound_kind(s);
            if (ts_bk == 1 || ts_bk == -1) continue;
            const int emp = 64 - p2c::bb::popcount(s.P | s.O);
            if (emp < 10 || emp > 28) continue;

            const uint64_t key = p2c::hash_board_d4_canonical(s.P, s.O);
            const bool is_val = ((key % 20ULL) == 0ULL);
            if (is_val) {
                if (val_samples.size() >= kMaxVal) continue;
            } else {
                if (train_samples.size() >= max_samples) continue;
            }

            const bool is_exact = ((s.flags & p2c::S32_ENDGAME_EXACT) != 0u) || (s.depth_eff >= 64u);
            double y = 0.0;
            if (is_exact || emp <= 20) {
                y = std::clamp(p2c::q8_to_discs(s.td_anchor_q8), -64.0, 64.0);
            } else {
                const double leaf_d = std::clamp(p2c::q8_to_discs(s.leaf_val_q8), -64.0, 64.0);
                const double td_d   = std::clamp(p2c::q8_to_discs(s.td_anchor_q8), -64.0, 64.0);
                const bool is_offpol = (s.flags & p2c::S32_OFFPOLICY_TRUNC) != 0u;
                if (!is_offpol && std::abs(leaf_d - td_d) > 14.0) {
                    ++outliers_skipped;
                    continue;
                }
                y = is_offpol ? leaf_d : (0.7 * leaf_d + 0.3 * td_d);
            }

            if (!seen_keys.insert(key).second) continue;

            uint32_t off[kPats];
            p2c::eval::EndgameMoEval::compute_offsets_v3(s.P, s.O, off);
            CompactSampleV3 cs{};
            for (int p = 0; p < kPats; ++p) {
                cs.local_c[p] = static_cast<uint16_t>(cmap[off[p]] - po[static_cast<size_t>(p)]);
            }
            cs.y_q2 = static_cast<int8_t>(std::clamp<long>(std::lround(y * 2.0), -127L, 127L));
            cs.empties = static_cast<uint8_t>(emp);
            const double w_band = (emp >= 12 && emp <= 24) ? 1.0 : 0.5;
            const double close_w = 1.0 / (1.0 + (y / 16.0) * (y / 16.0));
            cs.weight_q6 = static_cast<uint8_t>(std::clamp<long>(std::lround(w_band * close_w * 64.0), 1L, 255L));
            cs.pad = 0u;

            if (is_val) {
                val_samples.push_back(cs);
            } else {
                train_samples.push_back(cs);
            }
        }
    }

    if (train_samples.size() < 64u) {
        std::fprintf(stderr, "Error: insufficient endgame [10..28] samples (train=%zu, val=%zu)\n",
                     train_samples.size(), val_samples.size());
        return 1;
    }

    const double extract_sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    std::printf("TrainEgMo v3 (stages=%d): train=%zu val=%zu (scanned=%llu, outliers=%llu, %.2fs)\n",
                num_stages, train_samples.size(), val_samples.size(),
                static_cast<unsigned long long>(scanned_total),
                static_cast<unsigned long long>(outliers_skipped),
                extract_sec);

    const size_t total_w = static_cast<size_t>(num_stages) * static_cast<size_t>(kStates);
    std::vector<float> w_fp(total_w, 0.0f);
    std::vector<float> g2_fp(total_w, 0.0f);
    struct alignas(64) ParityBias {
        float b  = 0.0f;
        float g2 = 0.0f;
    };
    ParityBias pb[2]{};

    const float lr_f    = static_cast<float>(base_lr);
    const float delta_f = static_cast<float>(huber_delta);
    constexpr float kL2 = 1e-5f;

    auto eval_val_fp = [&](double& out_mae, double& out_rmse) {
        if (val_samples.empty()) { out_mae = 0.0; out_rmse = 0.0; return; }
        double abs_s = 0.0, sq_s = 0.0;
        for (const auto& s : val_samples) {
            const int par   = s.empties & 1;
            const int stage = (num_stages == 2) ? par : 0;
            const float* w  = w_fp.data() + static_cast<size_t>(stage) * static_cast<size_t>(kStates);
            float pred = pb[par].b;
            for (int p = 0; p < kPats; ++p) {
                pred += w[po[static_cast<size_t>(p)] + s.local_c[p]];
            }
            const double d = static_cast<double>(pred) - static_cast<double>(s.y_q2) * 0.5;
            abs_s += std::abs(d);
            sq_s  += d * d;
        }
        const double inv = 1.0 / static_cast<double>(val_samples.size());
        out_mae  = abs_s * inv;
        out_rmse = std::sqrt(sq_s * inv);
    };

    const bool parallel_parity = (num_stages == 2 && nthreads >= 2);
    const bool use_minibatch   = (num_stages == 1);
    const int  mb_threads      = std::max(1, nthreads);
    std::vector<uint32_t> order;
    std::vector<uint32_t> order_par[2];
    if (parallel_parity) {
        for (size_t i = 0; i < train_samples.size(); ++i) {
            order_par[train_samples[i].empties & 1].push_back(static_cast<uint32_t>(i));
        }
    } else {
        order.resize(train_samples.size());
        for (size_t i = 0; i < order.size(); ++i) order[i] = static_cast<uint32_t>(i);
    }

    struct MbGradBuf {
        std::vector<uint32_t> idx;
        std::vector<float>    val;
        std::vector<uint8_t>  par;
    };
    std::unique_ptr<p2c::train::detail::LocalTrainerPool> mb_pool;
    std::vector<MbGradBuf> mb_bufs;
    std::vector<uint32_t>  mb_stamps;
    std::vector<double>    mb_acc;
    std::vector<uint32_t>  mb_cnt;
    std::vector<uint32_t>  mb_touched;
    uint32_t               mb_gen = 0u;
    if (use_minibatch) {
        if (mb_threads >= 2) {
            mb_pool = std::make_unique<p2c::train::detail::LocalTrainerPool>(mb_threads);
        }
        mb_bufs.resize(static_cast<size_t>(mb_threads));
        mb_stamps.assign(static_cast<size_t>(kStates), 0u);
        mb_acc.assign(static_cast<size_t>(kStates), 0.0);
        mb_cnt.assign(static_cast<size_t>(kStates), 0u);
        mb_touched.reserve(4096u);
    }

    auto run_order = [&](const std::vector<uint32_t>& ord_vec) {
        for (uint32_t sidx : ord_vec) {
            const auto& s = train_samples[sidx];
            const int par   = s.empties & 1;
            const int stage = (num_stages == 2) ? par : 0;
            float* w  = w_fp.data() + static_cast<size_t>(stage) * static_cast<size_t>(kStates);
            float* g2 = g2_fp.data() + static_cast<size_t>(stage) * static_cast<size_t>(kStates);

            float pred = pb[par].b;
            for (int p = 0; p < kPats; ++p) {
                pred += w[po[static_cast<size_t>(p)] + s.local_c[p]];
            }
            const float y     = static_cast<float>(s.y_q2) * 0.5f;
            const float w_s   = static_cast<float>(s.weight_q6) * (1.0f / 64.0f);
            const float diff  = pred - y;
            const float adiff = std::abs(diff);
            const float h_g   = (adiff <= delta_f) ? diff : (diff > 0.0f ? delta_f : -delta_f);
            const float g_b   = w_s * h_g;

            const float gb2 = pb[par].g2 + g_b * g_b;
            pb[par].g2 = gb2;
            pb[par].b -= lr_f * g_b / std::sqrt(gb2 + 1e-6f);

            for (int p = 0; p < kPats; ++p) {
                const uint32_t idx = po[static_cast<size_t>(p)] + s.local_c[p];
                const float wi  = w[idx];
                const float gi  = g_b + kL2 * wi;
                const float acc = g2[idx] + gi * gi;
                g2[idx] = acc;
                w[idx]  = wi - lr_f * gi / std::sqrt(acc + 1e-6f);
            }
        }
    };

    const auto t_train0 = std::chrono::steady_clock::now();
    for (int ep = 1; ep <= epochs; ++ep) {
        const uint64_t seed = 0xE6300300ULL + static_cast<uint64_t>(ep) * 0x9E3779B97F4A7C15ULL;
        if (parallel_parity) {
            std::mt19937_64 rng0(seed);
            std::mt19937_64 rng1(seed ^ 0xD1B54A32D192ED03ULL);
            std::shuffle(order_par[0].begin(), order_par[0].end(), rng0);
            std::shuffle(order_par[1].begin(), order_par[1].end(), rng1);
            std::thread th1([&]() { run_order(order_par[1]); });
            run_order(order_par[0]);
            th1.join();
        } else if (use_minibatch) {
            std::mt19937_64 rng(seed);
            std::shuffle(order.begin(), order.end(), rng);
            constexpr size_t kMbSize = 2048u;
            const size_t N_ord = order.size();
            float* const w  = w_fp.data();
            float* const g2 = g2_fp.data();
            for (size_t b0 = 0; b0 < N_ord; b0 += kMbSize) {
                const size_t bs = std::min(kMbSize, N_ord - b0);
                auto eval_mb_chunk = [&](int tid) {
                    auto& tb = mb_bufs[static_cast<size_t>(tid)];
                    tb.idx.clear();
                    tb.val.clear();
                    tb.par.clear();
                    const size_t i0 = (bs * static_cast<size_t>(tid)) / static_cast<size_t>(mb_threads);
                    const size_t i1 = (bs * static_cast<size_t>(tid + 1)) / static_cast<size_t>(mb_threads);
                    for (size_t i = i0; i < i1; ++i) {
                        const auto& s = train_samples[order[b0 + i]];
                        const int par = s.empties & 1;
                        float pred = pb[par].b;
                        uint32_t offs[kPats];
                        for (int p = 0; p < kPats; ++p) {
                            const uint32_t idx = po[static_cast<size_t>(p)] + s.local_c[p];
                            offs[p] = idx;
                            pred += w[idx];
                        }
                        const float y     = static_cast<float>(s.y_q2) * 0.5f;
                        const float w_s   = static_cast<float>(s.weight_q6) * (1.0f / 64.0f);
                        const float diff  = pred - y;
                        const float adiff = std::abs(diff);
                        const float h_g   = (adiff <= delta_f) ? diff : (diff > 0.0f ? delta_f : -delta_f);
                        const float g_b   = w_s * h_g;
                        tb.par.push_back(static_cast<uint8_t>(par));
                        for (int p = 0; p < kPats; ++p) {
                            tb.idx.push_back(offs[p]);
                            tb.val.push_back(g_b);
                        }
                    }
                };
                if (mb_threads >= 2) mb_pool->run(eval_mb_chunk);
                else eval_mb_chunk(0);

                double gbs[2]{0.0, 0.0};
                uint32_t bcnts[2]{0u, 0u};
                for (int t = 0; t < mb_threads; ++t) {
                    const auto& tb = mb_bufs[static_cast<size_t>(t)];
                    for (size_t j = 0; j < tb.par.size(); ++j) {
                        const int par = static_cast<int>(tb.par[j]);
                        gbs[par] += static_cast<double>(tb.val[j * static_cast<size_t>(kPats)]);
                        ++bcnts[par];
                    }
                }
                for (int par = 0; par < 2; ++par) {
                    if (bcnts[par] == 0u) continue;
                    const float g_mean = static_cast<float>(gbs[par] / static_cast<double>(bcnts[par]));
                    const float gb2 = pb[par].g2 + g_mean * g_mean;
                    pb[par].g2 = gb2;
                    pb[par].b -= lr_f * g_mean / std::sqrt(gb2 + 1e-6f);
                }

                if (++mb_gen == 0u) {
                    std::fill(mb_stamps.begin(), mb_stamps.end(), 0u);
                    mb_gen = 1u;
                }
                mb_touched.clear();
                for (int t = 0; t < mb_threads; ++t) {
                    const auto& tb = mb_bufs[static_cast<size_t>(t)];
                    const size_t m = tb.idx.size();
                    for (size_t k = 0; k < m; ++k) {
                        const uint32_t idx = tb.idx[k];
                        if (mb_stamps[idx] != mb_gen) {
                            mb_stamps[idx] = mb_gen;
                            mb_acc[idx]    = static_cast<double>(tb.val[k]);
                            mb_cnt[idx]    = 1u;
                            mb_touched.push_back(idx);
                        } else {
                            mb_acc[idx] += static_cast<double>(tb.val[k]);
                            ++mb_cnt[idx];
                        }
                    }
                }
                for (uint32_t idx : mb_touched) {
                    const float wi  = w[idx];
                    const float gi  = static_cast<float>(mb_acc[idx] / static_cast<double>(mb_cnt[idx])) + kL2 * wi;
                    const float acc = g2[idx] + gi * gi;
                    g2[idx] = acc;
                    w[idx]  = wi - lr_f * gi / std::sqrt(acc + 1e-6f);
                }
            }
        } else {
            std::mt19937_64 rng(seed);
            std::shuffle(order.begin(), order.end(), rng);
            run_order(order);
        }

        if (ep == 1 || ep == epochs || (ep % 5) == 0) {
            double mae = 0.0, rmse = 0.0;
            eval_val_fp(mae, rmse);
            std::printf("  [ep %2d/%2d] val_MAE=%.3f val_RMSE=%.3f bias=[%.3f, %.3f]\n",
                        ep, epochs, mae, rmse, pb[0].b, pb[1].b);
        }
    }

    p2c::eval::EndgameMoEval mo;
    mo.init_v3(num_stages);
    mo.bias_v3[0] = static_cast<int32_t>(std::lround(static_cast<double>(pb[0].b) * 8.0));
    mo.bias_v3[1] = static_cast<int32_t>(std::lround(static_cast<double>(pb[1].b) * 8.0));
    for (int st = 0; st < num_stages; ++st) {
        const float* src_w = w_fp.data() + static_cast<size_t>(st) * static_cast<size_t>(kStates);
        int8_t* dst_w = mo.weights_v3.data() + static_cast<size_t>(st) * static_cast<size_t>(kStates);
        for (int s = 0; s < kStates; ++s) {
            if (cmap[static_cast<size_t>(s)] == static_cast<uint32_t>(s)) {
                const long q = std::lround(static_cast<double>(src_w[s]) * 8.0);
                dst_w[s] = static_cast<int8_t>(std::clamp<long>(q, -127L, 127L));
            }
        }
    }
    mo.symmetrize();
    mo.loaded = true;

    double q_mae = 0.0, q_rmse = 0.0, qg_rms = 0.0;
    if (!val_samples.empty()) {
        double abs_s = 0.0, sq_s = 0.0, qdiff_sq = 0.0;
        for (const auto& s : val_samples) {
            const int par   = s.empties & 1;
            const int stage = (num_stages == 2) ? par : 0;
            const float* wf = w_fp.data() + static_cast<size_t>(stage) * static_cast<size_t>(kStates);
            const int8_t* wq = mo.weights_v3.data() + static_cast<size_t>(stage) * static_cast<size_t>(kStates);
            float pred_fp = pb[par].b;
            int32_t sum_q = mo.bias_v3[par];
            for (int p = 0; p < kPats; ++p) {
                const uint32_t idx = po[static_cast<size_t>(p)] + s.local_c[p];
                pred_fp += wf[idx];
                sum_q   += static_cast<int32_t>(wq[idx]);
            }
            const double pred_q = static_cast<double>(std::clamp<int32_t>(sum_q * 16, -p2c::SCORE_MAX, p2c::SCORE_MAX))
                                / static_cast<double>(p2c::SCORE_UNIT);
            const double y = static_cast<double>(s.y_q2) * 0.5;
            const double err = pred_q - y;
            const double qd  = pred_q - static_cast<double>(pred_fp);
            abs_s    += std::abs(err);
            sq_s     += err * err;
            qdiff_sq += qd * qd;
        }
        const double inv = 1.0 / static_cast<double>(val_samples.size());
        q_mae  = abs_s * inv;
        q_rmse = std::sqrt(sq_s * inv);
        qg_rms = std::sqrt(qdiff_sq * inv);
    }

    if (!safe_create_parent_dir(out_path)) return 1;
    if (!mo.save(out_path)) {
        std::fprintf(stderr, "Error: failed to save EGMO3 to '%s'\n", out_path.c_str());
        return 1;
    }

    const double train_sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_train0).count();
    std::printf("Saved EGMO3 (%d-stage, %.2f KiB) to '%s' | quant_val_MAE=%.3f quant_val_RMSE=%.3f QuantGate_RMS=%.4f discs (%.2fs)\n",
                num_stages, static_cast<double>(mo.weights_v3.byte_size()) / 1024.0,
                out_path.c_str(), q_mae, q_rmse, qg_rms, train_sec);
    return 0;
}


inline int cmd_train_mid_mo(const ArgParser& ap) {
    const std::string ring_v2_p       = ap.get_str("--ring-v2", "");
    const std::string ring_v2_extra_p = ap.get_str("--ring-v2-extra", "");
    const std::string ring_v2_dag_p   = ap.get_str("--ring-v2-dag", "");
    const uint64_t    ring_cap        = ap.get_u64("--ring-cap", 50000000ULL);
    const std::string out_path        = ap.get_str("--out", "mid_mo_v1.midmo");
    const uint64_t    max_per_stage   = std::max<uint64_t>(64ULL, ap.get_u64("--max-per-stage", 1000000ULL));
    const int         epochs          = std::clamp(ap.get_int("--epochs", 25), 1, 500);
    const double      base_lr         = std::clamp(ap.get_double("--lr", 0.08), 1e-4, 2.0);
    const double      huber_delta     = std::clamp(ap.get_double("--huber-delta", 4.0), 0.5, 32.0);
    const int         nthreads        = std::max(1, ap.get_int("--threads", 4));

    if (ring_v2_p.empty()) {
        std::fprintf(stderr, "Error: train-mid-mo requires --ring-v2 <path>\n");
        return 1;
    }
    if (!safe_create_parent_dir(out_path)) return 1;

    const uint64_t v2_cap = ap.has_flag("--ring-cap") ? ring_cap : 0ULL;
    struct RingSource {
        std::string path;
        bool        is_dag;
    };
    std::vector<RingSource> ring_sources;
    if (!ring_v2_dag_p.empty()) {
        ring_sources.push_back(RingSource{ring_v2_dag_p, true});
    }
    ring_sources.push_back(RingSource{ring_v2_p, false});
    if (!ring_v2_extra_p.empty()) {
        ring_sources.push_back(RingSource{ring_v2_extra_p, false});
    }

    constexpr int kStages = p2c::eval::MidMoEval::kNumStages;
    constexpr int kStates = p2c::eval::MidMoEval::kNumStates;
    constexpr int kPats   = p2c::eval::MidMoEval::kNumPatterns;
    constexpr size_t kMaxValPerStage = 50000u;

    const auto& tbl  = p2c::eval::EndgameMoEval::tables_v3();
    const auto& cmap = tbl.canon_map;
    const auto& po   = tbl.pat_offset;

    struct alignas(32) CompactSampleMid {
        uint16_t local_c[kPats];
        int8_t   y_q2;
        uint8_t  ply;
        uint8_t  weight_q6;
        uint8_t  pad;
    };
    static_assert(sizeof(CompactSampleMid) == 32, "CompactSampleMid must be 32 bytes");

    std::array<std::vector<CompactSampleMid>, kStages> train_samples;
    std::array<std::vector<CompactSampleMid>, kStages> val_samples;
    for (int st = 0; st < kStages; ++st) {
        train_samples[static_cast<size_t>(st)].reserve(
            static_cast<size_t>(std::min<uint64_t>(max_per_stage, 1000000ULL)));
        val_samples[static_cast<size_t>(st)].reserve(kMaxValPerStage);
    }

    std::unordered_set<uint64_t> seen_keys;
    seen_keys.reserve(static_cast<size_t>(
        std::min<uint64_t>(static_cast<uint64_t>(kStages) * (max_per_stage + kMaxValPerStage), 6300000ULL)));

    auto all_stages_full = [&]() -> bool {
        for (int st = 0; st < kStages; ++st) {
            if (train_samples[static_cast<size_t>(st)].size() < max_per_stage ||
                val_samples[static_cast<size_t>(st)].size() < kMaxValPerStage) {
                return false;
            }
        }
        return true;
    };

    const auto t0 = std::chrono::steady_clock::now();
    uint64_t scanned_total = 0;
    uint64_t outliers_skipped = 0;

    for (size_t ri = 0; ri < ring_sources.size(); ++ri) {
        const auto& rsrc = ring_sources[ri];
        if (all_stages_full()) break;

        const uint64_t rcap = (!rsrc.is_dag && rsrc.path == ring_v2_p) ? v2_cap : 0ULL;
        p2c::train::MmapRingBufferV2 ring;
        if (!ring.open(rsrc.path, rcap, false, true) || ring.size() == 0) {
            std::fprintf(stderr, "Error: v2 ring buffer '%s' missing or empty\n", rsrc.path.c_str());
            return 1;
        }
        const uint64_t rsz = ring.size();
        for (uint64_t k = rsz; k > 0ULL; --k) {
            if (all_stages_full()) break;
            ++scanned_total;
            const auto& s = ring.at_logical(k - 1ULL);
            if (s.weight_q8 == 0u || (s.flags & p2c::S32_IS_LEAF_RESEARCH) != 0u) continue;
            const int ts_bk = p2c::train::sample_ts_bound_kind(s);
            if (ts_bk == 1 || ts_bk == -1) continue;
            const int emp = 64 - p2c::bb::popcount(s.P | s.O);
            const int ply = 60 - emp;
            if (ply < 0 || ply > 59) continue;

            const int st = p2c::eval::MidMoEval::stage_of_ply(ply);
            const uint64_t key = p2c::hash_board_d4_canonical(s.P, s.O);
            const bool is_val = (!rsrc.is_dag) && ((key % 20ULL) == 0ULL);
            if (is_val) {
                if (val_samples[static_cast<size_t>(st)].size() >= kMaxValPerStage) continue;
            } else {
                if (train_samples[static_cast<size_t>(st)].size() >= max_per_stage) continue;
            }

            const bool is_exact = ((s.flags & p2c::S32_ENDGAME_EXACT) != 0u) || (s.depth_eff >= 64u);
            double y = 0.0;
            if (is_exact || ply >= 40) {
                y = std::clamp(p2c::q8_to_discs(s.td_anchor_q8), -64.0, 64.0);
            } else {
                const double leaf_d = std::clamp(p2c::q8_to_discs(s.leaf_val_q8), -64.0, 64.0);
                const double td_d   = std::clamp(p2c::q8_to_discs(s.td_anchor_q8), -64.0, 64.0);
                const bool is_offpol = (s.flags & p2c::S32_OFFPOLICY_TRUNC) != 0u;
                if (!is_offpol && std::abs(leaf_d - td_d) > 14.0) {
                    ++outliers_skipped;
                    continue;
                }
                y = is_offpol ? leaf_d : (0.7 * leaf_d + 0.3 * td_d);
            }

            if (!seen_keys.insert(key).second) continue;

            uint32_t off[kPats];
            p2c::eval::EndgameMoEval::compute_offsets_v3(s.P, s.O, off);
            CompactSampleMid cs{};
            for (int p = 0; p < kPats; ++p) {
                cs.local_c[p] = static_cast<uint16_t>(cmap[off[p]] - po[static_cast<size_t>(p)]);
            }
            cs.y_q2 = static_cast<int8_t>(std::clamp<long>(std::lround(y * 2.0), -127L, 127L));
            cs.ply = static_cast<uint8_t>(ply);
            const double close_w = 1.0 / (1.0 + (y / 16.0) * (y / 16.0));
            cs.weight_q6 = static_cast<uint8_t>(std::clamp<long>(std::lround(close_w * 64.0), 1L, 255L));
            cs.pad = 0u;

            if (is_val) {
                val_samples[static_cast<size_t>(st)].push_back(cs);
            } else {
                train_samples[static_cast<size_t>(st)].push_back(cs);
            }
        }
    }

    size_t total_train = 0, total_val = 0;
    for (int st = 0; st < kStages; ++st) {
        total_train += train_samples[static_cast<size_t>(st)].size();
        total_val   += val_samples[static_cast<size_t>(st)].size();
    }
    if (total_train < 64u) {
        std::fprintf(stderr, "Error: insufficient midgame [0..59] samples (train=%zu, val=%zu)\n",
                     total_train, total_val);
        return 1;
    }

    const double extract_sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    std::printf("TrainMidMo (6-stage): train=%zu val=%zu (scanned=%llu, outliers=%llu, %.2fs)\n",
                total_train, total_val,
                static_cast<unsigned long long>(scanned_total),
                static_cast<unsigned long long>(outliers_skipped),
                extract_sec);

    p2c::eval::MidMoEval mo;
    mo.init();

    struct StageMetrics {
        double fp_val_mae    = 0.0;
        double quant_val_mae = 0.0;
        double q_abs_sum     = 0.0;
        double q_sq_sum      = 0.0;
        double qdiff_sq_sum  = 0.0;
        size_t val_cnt       = 0;
        float  bias0         = 0.0f;
        float  bias1         = 0.0f;
    };
    std::array<StageMetrics, kStages> stage_metrics{};

    const float lr_f    = static_cast<float>(base_lr);
    const float delta_f = static_cast<float>(huber_delta);
    constexpr float kL2 = 1e-5f;

    std::atomic<int> next_stage{0};
    const int worker_cnt = std::min(nthreads, kStages);
    const auto t_train0 = std::chrono::steady_clock::now();

    auto train_worker = [&]() {
        std::vector<float> w_fp(static_cast<size_t>(kStates), 0.0f);
        std::vector<float> g2_fp(static_cast<size_t>(kStates), 0.0f);
        std::vector<uint32_t> order;

        while (true) {
            const int st = next_stage.fetch_add(1, std::memory_order_relaxed);
            if (st >= kStages) break;

            const auto& tr = train_samples[static_cast<size_t>(st)];
            const auto& va = val_samples[static_cast<size_t>(st)];
            std::fill(w_fp.begin(), w_fp.end(), 0.0f);
            std::fill(g2_fp.begin(), g2_fp.end(), 0.0f);

            struct ParityBias {
                float b  = 0.0f;
                float g2 = 0.0f;
            };
            ParityBias pb[2]{};

            if (!tr.empty()) {
                order.resize(tr.size());
                for (size_t i = 0; i < tr.size(); ++i) order[i] = static_cast<uint32_t>(i);

                for (int ep = 1; ep <= epochs; ++ep) {
                    const uint64_t seed = 0xA1D30000ULL
                        + static_cast<uint64_t>(st) * 0x10000ULL
                        + static_cast<uint64_t>(ep) * 0x9E3779B97F4A7C15ULL;
                    std::mt19937_64 rng(seed);
                    std::shuffle(order.begin(), order.end(), rng);

                    for (uint32_t sidx : order) {
                        const auto& s = tr[sidx];
                        const int par = s.ply & 1;
                        float pred = pb[par].b;
                        for (int p = 0; p < kPats; ++p) {
                            pred += w_fp[po[static_cast<size_t>(p)] + s.local_c[p]];
                        }
                        const float y     = static_cast<float>(s.y_q2) * 0.5f;
                        const float w_s   = static_cast<float>(s.weight_q6) * (1.0f / 64.0f);
                        const float diff  = pred - y;
                        const float adiff = std::abs(diff);
                        const float h_g   = (adiff <= delta_f) ? diff : (diff > 0.0f ? delta_f : -delta_f);
                        const float g_b   = w_s * h_g;

                        const float gb2 = pb[par].g2 + g_b * g_b;
                        pb[par].g2 = gb2;
                        pb[par].b -= lr_f * g_b / std::sqrt(gb2 + 1e-6f);

                        for (int p = 0; p < kPats; ++p) {
                            const uint32_t idx = po[static_cast<size_t>(p)] + s.local_c[p];
                            const float wi  = w_fp[idx];
                            const float gi  = g_b + kL2 * wi;
                            const float acc = g2_fp[idx] + gi * gi;
                            g2_fp[idx] = acc;
                            w_fp[idx]  = wi - lr_f * gi / std::sqrt(acc + 1e-6f);
                        }
                    }
                }
            }

            mo.bias[st][0] = static_cast<int32_t>(std::lround(static_cast<double>(pb[0].b) * 8.0));
            mo.bias[st][1] = static_cast<int32_t>(std::lround(static_cast<double>(pb[1].b) * 8.0));
            int8_t* dst_w = mo.weights.data() + static_cast<size_t>(st) * static_cast<size_t>(kStates);
            for (int s = 0; s < kStates; ++s) {
                if (cmap[static_cast<size_t>(s)] == static_cast<uint32_t>(s)) {
                    const long q = std::lround(static_cast<double>(w_fp[static_cast<size_t>(s)]) * 8.0);
                    dst_w[s] = static_cast<int8_t>(std::clamp<long>(q, -127L, 127L));
                }
            }

            StageMetrics m{};
            m.val_cnt = va.size();
            m.bias0   = pb[0].b;
            m.bias1   = pb[1].b;
            if (!va.empty()) {
                double fp_abs = 0.0;
                for (const auto& s : va) {
                    const int par = s.ply & 1;
                    float pred_fp = pb[par].b;
                    int32_t sum_q = mo.bias[st][par];
                    for (int p = 0; p < kPats; ++p) {
                        const uint32_t idx = po[static_cast<size_t>(p)] + s.local_c[p];
                        pred_fp += w_fp[idx];
                        sum_q   += static_cast<int32_t>(dst_w[idx]);
                    }
                    const double pred_q = static_cast<double>(
                        std::clamp<int32_t>(sum_q * 16, -p2c::SCORE_MAX, p2c::SCORE_MAX))
                        / static_cast<double>(p2c::SCORE_UNIT);
                    const double y = static_cast<double>(s.y_q2) * 0.5;
                    const double err_fp = static_cast<double>(pred_fp) - y;
                    const double err_q  = pred_q - y;
                    const double qd     = pred_q - static_cast<double>(pred_fp);
                    fp_abs         += std::abs(err_fp);
                    m.q_abs_sum    += std::abs(err_q);
                    m.q_sq_sum     += err_q * err_q;
                    m.qdiff_sq_sum += qd * qd;
                }
                const double inv = 1.0 / static_cast<double>(va.size());
                m.fp_val_mae    = fp_abs * inv;
                m.quant_val_mae = m.q_abs_sum * inv;
            }
            stage_metrics[static_cast<size_t>(st)] = m;
        }
    };

    std::vector<std::thread> workers;
    workers.reserve(static_cast<size_t>(std::max(0, worker_cnt - 1)));
    for (int t = 1; t < worker_cnt; ++t) {
        workers.emplace_back(train_worker);
    }
    train_worker();
    for (auto& th : workers) th.join();

    mo.symmetrize();
    mo.loaded = true;

    if (!safe_create_parent_dir(out_path)) return 1;
    if (!mo.save(out_path)) {
        std::fprintf(stderr, "Error: failed to save MidMoEval to '%s'\n", out_path.c_str());
        return 1;
    }

    double tot_q_abs = 0.0, tot_q_sq = 0.0, tot_qd_sq = 0.0;
    size_t tot_vc = 0;
    for (int st = 0; st < kStages; ++st) {
        const auto& m = stage_metrics[static_cast<size_t>(st)];
        std::printf("  stage %d (ply %2d..%2d): train=%7zu val=%5zu | val_MAE=%.3f quant_MAE=%.3f bias=[%.3f, %.3f]\n",
                    st, st * 10, st * 10 + 9,
                    train_samples[static_cast<size_t>(st)].size(), m.val_cnt,
                    m.fp_val_mae, m.quant_val_mae, m.bias0, m.bias1);
        tot_q_abs += m.q_abs_sum;
        tot_q_sq  += m.q_sq_sum;
        tot_qd_sq += m.qdiff_sq_sum;
        tot_vc    += m.val_cnt;
    }
    const double q_mae  = (tot_vc > 0) ? (tot_q_abs / static_cast<double>(tot_vc)) : 0.0;
    const double q_rmse = (tot_vc > 0) ? std::sqrt(tot_q_sq / static_cast<double>(tot_vc)) : 0.0;
    const double qg_rms = (tot_vc > 0) ? std::sqrt(tot_qd_sq / static_cast<double>(tot_vc)) : 0.0;
    const double train_sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_train0).count();
    std::printf("Saved MIDMO3 (6-stage, %.2f KiB) to '%s' | quant_val_MAE=%.3f quant_val_RMSE=%.3f QuantGate_RMS=%.4f discs (%.2fs)\n",
                static_cast<double>(mo.weights.byte_size()) / 1024.0,
                out_path.c_str(), q_mae, q_rmse, qg_rms, train_sec);
    return 0;
}

inline int cmd_train_eg_mo(const ArgParser& ap) {
    if (ap.has_flag("--v3")) {
        return cmd_train_eg_mo_v3(ap);
    }
    if (ap.has_flag("--v1")) {
        return cmd_train_eg_mo_v1(ap);
    }

    const std::string ring_v2_p   = ap.get_str("--ring-v2", "");
    const uint64_t    ring_cap    = ap.get_u64("--ring-cap", 50000000ULL);
    const std::string teacher_p   = ap.get_str("--teacher", "");
    const std::string out_path    = ap.get_str("--out", "eg_mo_v2.egmo");
    const int         steps       = std::max(100, ap.get_int("--steps", 8000));
    const int         batch_sz    = std::clamp(ap.get_int("--batch", 1024), 64, 8192);
    const double      base_lr     = std::clamp(ap.get_double("--lr", 0.04), 1e-4, 1.0);
    const double      pair_weight = std::clamp(ap.get_double("--pair-weight", 0.50), 0.0, 5.0);
    const double      huber_delta = std::clamp(ap.get_double("--huber-delta", 4.0), 0.5, 32.0);
    const int         nthreads    = std::max(1, ap.get_int("--threads", 4));

    if (ring_v2_p.empty()) {
        std::fprintf(stderr, "Error: train-eg-mo requires --ring-v2 <path>\n");
        return 1;
    }
    p2c::train::MmapRingBufferV2 ring_v2;
    const uint64_t v2_cap = ap.has_flag("--ring-cap") ? ring_cap : 0ULL;
    if (!ring_v2.open(ring_v2_p, v2_cap, false, true) || ring_v2.size() == 0) {
        std::fprintf(stderr, "Error: v2 ring buffer '%s' missing or empty\n", ring_v2_p.c_str());
        return 1;
    }

    std::shared_ptr<p2c::eval::EoFmEval::Weights> teacher_w;
    bool has_teacher = false;
    if (!teacher_p.empty()) {
        teacher_w = std::make_shared<p2c::eval::EoFmEval::Weights>();
        if (!teacher_w->load_p2z(teacher_p)) {
            std::fprintf(stderr, "Error: failed to load EoFm teacher '%s'\n", teacher_p.c_str());
            return 1;
        }
        has_teacher = true;
    }

    struct ExactSample {
        uint64_t P;
        uint64_t O;
        float    y;
        uint8_t  empties;
        uint8_t  stage;
    };
    struct ParentPos {
        uint64_t P;
        uint64_t O;
        uint8_t  empties;
    };

    const size_t target_exact_train = 600000u;
    const size_t target_exact_val   = 10000u;
    const size_t target_par_train   = 180000u;
    const size_t target_par_val     = 3000u;

    std::vector<ExactSample> exact_train;
    std::vector<ExactSample> exact_val;
    std::vector<ParentPos>   par_train;
    std::vector<ParentPos>   par_val;
    exact_train.reserve(target_exact_train);
    exact_val.reserve(target_exact_val);
    par_train.reserve(target_par_train);
    par_val.reserve(target_par_val);

    std::unordered_set<uint64_t> seen_exact_keys;
    std::unordered_set<uint64_t> seen_par_keys;
    seen_exact_keys.reserve(target_exact_train + target_exact_val + 16384u);
    seen_par_keys.reserve(target_par_train + target_par_val + 16384u);

    const uint64_t rsz = ring_v2.size();
    const uint64_t stride = (rsz > 1000000ULL) ? 1ULL : 1ULL;
    // Scan from tail backward or strided across entire valid ring
    const uint64_t step_sz = (rsz > 4000000ULL) ? 3ULL : 1ULL;
    uint64_t scanned = 0u;
    for (uint64_t pass = 0; pass < step_sz; ++pass) {
        if (exact_train.size() >= target_exact_train && exact_val.size() >= target_exact_val &&
            par_train.size() >= target_par_train && par_val.size() >= target_par_val) {
            break;
        }
        for (uint64_t idx = pass; idx < rsz; idx += step_sz) {
            ++scanned;
            const auto& s = ring_v2.at_logical(rsz - 1ULL - idx);
            if ((s.flags & p2c::S32_IS_LEAF_RESEARCH) != 0u || s.weight_q8 == 0u) continue;
            const int ts_bk = p2c::train::sample_ts_bound_kind(s);
            if (ts_bk == 1 || ts_bk == -1) continue;
            const int emp = 64 - p2c::bb::popcount(s.P | s.O);
            // Strictly restrict to empties in [14..26] (never empties < 14)
            if (emp < 14 || emp > 26) continue;

            const uint64_t key = p2c::hash_board(s.P, s.O);
            const bool is_exact = (s.flags & p2c::S32_ENDGAME_EXACT) != 0u;

            // Stream A: Exact solutions in 14..20e
            if (is_exact && emp <= 20 &&
                (exact_train.size() < target_exact_train || exact_val.size() < target_exact_val)) {
                if (seen_exact_keys.insert(key).second) {
                    const float y = static_cast<float>(std::clamp(p2c::q8_to_discs(s.td_anchor_q8), -64.0, 64.0));
                    const uint8_t stg = static_cast<uint8_t>(p2c::eval::EndgameMoEval::v2_stage(emp));
                    ExactSample es{s.P, s.O, y, static_cast<uint8_t>(emp), stg};
                    if (exact_val.size() < target_exact_val && (scanned % 37ULL) == 0ULL) {
                        exact_val.push_back(es);
                    } else if (exact_train.size() < target_exact_train) {
                        exact_train.push_back(es);
                    }
                }
            }

            // Stream B: Parents in 15..26e for child expansion + teacher distillation
            if (has_teacher && emp >= 15 &&
                (par_train.size() < target_par_train || par_val.size() < target_par_val)) {
                const uint64_t m = p2c::bb::get_moves(s.P, s.O);
                if (m != 0ULL && (m & (m - 1)) != 0ULL && seen_par_keys.insert(key).second) {
                    ParentPos pp{s.P, s.O, static_cast<uint8_t>(emp)};
                    if (par_val.size() < target_par_val && (scanned % 41ULL) == 0ULL) {
                        par_val.push_back(pp);
                    } else if (par_train.size() < target_par_train) {
                        par_train.push_back(pp);
                    }
                }
            }

            if (exact_train.size() >= target_exact_train && exact_val.size() >= target_exact_val &&
                (!has_teacher || (par_train.size() >= target_par_train && par_val.size() >= target_par_val))) {
                break;
            }
        }
    }
    (void)stride;

    if (exact_train.size() < 256u && par_train.size() < 64u) {
        std::fprintf(stderr, "Error: insufficient endgame [14..26] samples in '%s' (exact=%zu, parents=%zu)\n",
                     ring_v2_p.c_str(), exact_train.size(), par_train.size());
        return 1;
    }

    const auto t0 = std::chrono::steady_clock::now();

    struct SiblingChild {
        uint64_t P;
        uint64_t O;
        float    y;
        uint8_t  empties;
        uint8_t  stage;
    };
    struct SiblingGroup {
        uint32_t start;
        uint16_t count;
        uint8_t  stage;
    };

    auto expand_parents = [&](const std::vector<ParentPos>& parents,
                              std::vector<SiblingChild>& out_children,
                              std::vector<SiblingGroup>& out_groups) {
        out_children.clear();
        out_groups.clear();
        if (!has_teacher || parents.empty()) return;

        const int tw = std::min<int>(nthreads, static_cast<int>(parents.size()));
        std::vector<std::vector<SiblingChild>> tc(static_cast<size_t>(tw));
        std::vector<std::vector<SiblingGroup>> tg(static_cast<size_t>(tw));

        auto worker = [&](int tid) {
            p2c::eval::EoFmEval ev(teacher_w);
            const size_t i0 = (parents.size() * static_cast<size_t>(tid)) / static_cast<size_t>(tw);
            const size_t i1 = (parents.size() * static_cast<size_t>(tid + 1)) / static_cast<size_t>(tw);
            tc[static_cast<size_t>(tid)].reserve((i1 - i0) * 10u);
            tg[static_cast<size_t>(tid)].reserve(i1 - i0);

            for (size_t i = i0; i < i1; ++i) {
                const auto& par = parents[i];
                const int c_emp = static_cast<int>(par.empties) - 1;
                if (c_emp < 14) continue;
                const int c_ply = std::clamp(60 - c_emp, 0, 59);
                const uint8_t c_stage = static_cast<uint8_t>(p2c::eval::EndgameMoEval::v2_stage(c_emp));
                uint64_t moves = p2c::bb::get_moves(par.P, par.O);
                const uint32_t start_idx = static_cast<uint32_t>(tc[static_cast<size_t>(tid)].size());
                uint16_t cnt = 0;

                while (moves) {
                    const int sq = p2c::bb::ctz(moves);
                    moves &= (moves - 1);
                    const uint64_t fl = p2c::bb::calc_flip(par.P, par.O, sq);
                    const uint64_t cP = par.O ^ fl;
                    const uint64_t cO = par.P ^ fl ^ (1ULL << sq);
                    float y_c = 0.0f;
                    if (cP == 0ULL) {
                        y_c = -64.0f;
                    } else if (p2c::bb::get_moves(cP, cO) == 0ULL && p2c::bb::get_moves(cO, cP) == 0ULL) {
                        y_c = static_cast<float>(p2c::final_disc_diff(cP, cO));
                    } else {
                        const auto eo = ev.evaluate_stateless(cP, cO, c_ply);
                        y_c = static_cast<float>(eo.score) / static_cast<float>(p2c::SCORE_UNIT);
                    }
                    tc[static_cast<size_t>(tid)].push_back(SiblingChild{cP, cO, y_c, static_cast<uint8_t>(c_emp), c_stage});
                    ++cnt;
                }
                if (cnt >= 2u) {
                    tg[static_cast<size_t>(tid)].push_back(SiblingGroup{start_idx, cnt, c_stage});
                } else {
                    tc[static_cast<size_t>(tid)].resize(start_idx);
                }
            }
        };

        if (tw <= 1) {
            worker(0);
        } else {
            std::vector<std::thread> ths;
            ths.reserve(static_cast<size_t>(tw - 1));
            for (int t = 1; t < tw; ++t) ths.emplace_back(worker, t);
            worker(0);
            for (auto& th : ths) th.join();
        }

        for (int t = 0; t < tw; ++t) {
            const uint32_t base = static_cast<uint32_t>(out_children.size());
            out_children.insert(out_children.end(), tc[static_cast<size_t>(t)].begin(), tc[static_cast<size_t>(t)].end());
            for (auto g : tg[static_cast<size_t>(t)]) {
                g.start += base;
                out_groups.push_back(g);
            }
        }
    };

    std::vector<SiblingChild> sib_children_train, sib_children_val;
    std::vector<SiblingGroup> sib_groups_train, sib_groups_val;
    expand_parents(par_train, sib_children_train, sib_groups_train);
    expand_parents(par_val, sib_children_val, sib_groups_val);

    std::printf("TrainEgMo v2 data: exact_train=%zu (val=%zu) | par_groups=%zu children=%zu (val_groups=%zu, teacher=%s)\n",
                exact_train.size(), exact_val.size(), sib_groups_train.size(), sib_children_train.size(),
                sib_groups_val.size(), has_teacher ? teacher_p.c_str() : "NONE");

    constexpr int kStates = p2c::eval::EndgameMoEval::kV2NumStates;
    constexpr int kPats   = p2c::eval::EndgameMoEval::kV2NumPatterns;
    constexpr int kStages = p2c::eval::EndgameMoEval::kV2NumStages;
    constexpr int kTotalW = kStages * kStates;
    const auto& cmap = p2c::eval::EndgameMoEval::tables_v2().canon_map;

    std::vector<float> w_fp(static_cast<size_t>(kTotalW), 0.0f);
    std::vector<float> m_w(static_cast<size_t>(kTotalW), 0.0f);
    std::vector<float> v_w(static_cast<size_t>(kTotalW), 0.0f);
    std::vector<uint16_t> t_w(static_cast<size_t>(kTotalW), 0u);
    std::vector<float> grad_acc(static_cast<size_t>(kTotalW), 0.0f);
    std::vector<int>   seen_step(static_cast<size_t>(kTotalW), 0);
    std::vector<int>   touched;
    touched.reserve(static_cast<size_t>(batch_sz) * static_cast<size_t>(kPats) * 2u);

    float b_fp[kStages]{};
    float m_b[kStages]{};
    float v_b[kStages]{};
    uint16_t t_b[kStages]{};

    auto eval_exact_fp = [&](const std::vector<ExactSample>& vs, double& out_mae, double& out_rmse) {
        if (vs.empty()) { out_mae = 0.0; out_rmse = 0.0; return; }
        double abs_s = 0.0, sq_s = 0.0;
        for (const auto& s : vs) {
            uint32_t off[kPats];
            p2c::eval::EndgameMoEval::compute_offsets_v2(s.P, s.O, off);
            const size_t base = static_cast<size_t>(s.stage) * static_cast<size_t>(kStates);
            float pred = b_fp[s.stage];
            for (int p = 0; p < kPats; ++p) {
                pred += w_fp[base + cmap[off[p]]];
            }
            const double d = static_cast<double>(pred - s.y);
            abs_s += std::abs(d);
            sq_s  += d * d;
        }
        const double inv = 1.0 / static_cast<double>(vs.size());
        out_mae  = abs_s * inv;
        out_rmse = std::sqrt(sq_s * inv);
    };

    auto eval_sib_fp = [&](double& out_mae, double& out_top1, double& out_conc) {
        if (sib_groups_val.empty()) { out_mae = 0.0; out_top1 = 0.0; out_conc = 0.0; return; }
        double abs_s = 0.0;
        size_t n_child = 0, top1_ok = 0, pair_ok = 0, pair_tot = 0;
        for (const auto& g : sib_groups_val) {
            float preds[32];
            int best_y = 0, best_p = 0;
            const uint32_t base = static_cast<uint32_t>(g.stage) * static_cast<uint32_t>(kStates);
            for (int i = 0; i < g.count; ++i) {
                const auto& c = sib_children_val[g.start + static_cast<size_t>(i)];
                uint32_t off[kPats];
                p2c::eval::EndgameMoEval::compute_offsets_v2(c.P, c.O, off);
                float pr = b_fp[g.stage];
                for (int p = 0; p < kPats; ++p) pr += w_fp[base + cmap[off[p]]];
                preds[i] = pr;
                abs_s += std::abs(static_cast<double>(pr - c.y));
                ++n_child;
                if (c.y < sib_children_val[g.start + static_cast<size_t>(best_y)].y) best_y = i;
                if (pr < preds[best_p]) best_p = i;
            }
            if (best_p == best_y) ++top1_ok;
            for (int a = 0; a < g.count; ++a) {
                const float ya = sib_children_val[g.start + static_cast<size_t>(a)].y;
                for (int b = a + 1; b < g.count; ++b) {
                    const float yb = sib_children_val[g.start + static_cast<size_t>(b)].y;
                    if (std::abs(ya - yb) < 0.5f) continue;
                    ++pair_tot;
                    if ((preds[a] - preds[b]) * (ya - yb) > 0.0f) ++pair_ok;
                }
            }
        }
        out_mae  = (n_child > 0) ? (abs_s / static_cast<double>(n_child)) : 0.0;
        out_top1 = static_cast<double>(top1_ok) / static_cast<double>(sib_groups_val.size());
        out_conc = (pair_tot > 0) ? (static_cast<double>(pair_ok) / static_cast<double>(pair_tot)) : 1.0;
    };

    double mae0 = 0.0, rmse0 = 0.0;
    eval_exact_fp(exact_val, mae0, rmse0);

    struct ThreadGradBuf {
        std::vector<uint32_t> idx;
        std::vector<float>    val;
    };
    const int n_work = std::min(nthreads, batch_sz / 16);
    std::vector<ThreadGradBuf> tbufs(static_cast<size_t>(std::max(1, n_work)));
    for (auto& tb : tbufs) {
        tb.idx.reserve(static_cast<size_t>(batch_sz) * static_cast<size_t>(kPats) * 2u / static_cast<size_t>(tbufs.size()) + 128u);
        tb.val.reserve(tb.idx.capacity());
    }

    uint64_t rng = 0x51A7E7B0ULL;
    auto next_u64 = [&]() noexcept -> uint64_t {
        uint64_t z = (rng += 0x9E3779B97F4A7C15ULL);
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
        return z ^ (z >> 31);
    };

    constexpr float kBeta1 = 0.9f;
    constexpr float kBeta2 = 0.999f;
    constexpr float kEps   = 1e-8f;
    constexpr float kWd    = 1e-4f;
    const float kHuber     = static_cast<float>(huber_delta);
    const float kPairW     = static_cast<float>(pair_weight);
    constexpr double kPi   = 3.14159265358979323846;

    const int exact_bs = (!exact_train.empty() && !sib_groups_train.empty()) ? (batch_sz / 2)
                       : (!exact_train.empty() ? batch_sz : 0);
    const int par_gs   = sib_groups_train.empty() ? 0 : std::max(16, (batch_sz - exact_bs) / 4);

    std::vector<uint32_t> exact_bidx(static_cast<size_t>(exact_bs));
    std::vector<uint32_t> group_bidx(static_cast<size_t>(par_gs));
    std::array<float, 256> inv_bc1_lut{};
    std::array<float, 4096> inv_bc2_lut{};
    inv_bc1_lut[0] = 1.0f;
    inv_bc2_lut[0] = 1.0f;
    {
        double p1 = 1.0, p2 = 1.0;
        for (size_t i = 1; i < 256; ++i) {
            p1 *= static_cast<double>(kBeta1);
            inv_bc1_lut[i] = static_cast<float>(1.0 / (1.0 - p1));
        }
        for (size_t i = 1; i < 4096; ++i) {
            p2 *= static_cast<double>(kBeta2);
            inv_bc2_lut[i] = static_cast<float>(1.0 / (1.0 - p2));
        }
    }

    p2c::train::detail::LocalTrainerPool pool_v2(std::max(1, static_cast<int>(tbufs.size())));

    for (int st = 1; st <= steps; ++st) {
        for (int i = 0; i < exact_bs; ++i) {
            exact_bidx[static_cast<size_t>(i)] = static_cast<uint32_t>(next_u64() % exact_train.size());
        }
        for (int i = 0; i < par_gs; ++i) {
            group_bidx[static_cast<size_t>(i)] = static_cast<uint32_t>(next_u64() % sib_groups_train.size());
        }

        const int tw = static_cast<int>(tbufs.size());
        std::vector<float> bgrad_t(static_cast<size_t>(tw) * static_cast<size_t>(kStages), 0.0f);

        auto run_slice = [&](int tid) {
            auto& tb = tbufs[static_cast<size_t>(tid)];
            tb.idx.clear();
            tb.val.clear();
            float gb[kStages]{};

            // 1. Stream A Exact samples (Huber loss)
            if (exact_bs > 0) {
                const int i0 = (exact_bs * tid) / tw;
                const int i1 = (exact_bs * (tid + 1)) / tw;
                const float inv_e = 1.0f / static_cast<float>(exact_bs + par_gs * 8);
                for (int i = i0; i < i1; ++i) {
                    const auto& s = exact_train[exact_bidx[static_cast<size_t>(i)]];
                    uint32_t off[kPats];
                    p2c::eval::EndgameMoEval::compute_offsets_v2(s.P, s.O, off);
                    const uint32_t base = static_cast<uint32_t>(s.stage) * static_cast<uint32_t>(kStates);
                    float pred = b_fp[s.stage];
                    uint32_t coff[kPats];
                    for (int p = 0; p < kPats; ++p) {
                        const uint32_t ci = base + cmap[off[p]];
                        coff[p] = ci;
                        pred += w_fp[ci];
                    }
                    const float err = pred - s.y;
                    const float g   = std::clamp(err, -kHuber, kHuber) * inv_e;
                    gb[s.stage] += g;
                    for (int p = 0; p < kPats; ++p) {
                        tb.idx.push_back(coff[p]);
                        tb.val.push_back(g);
                    }
                }
            }

            // 2. Stream B Sibling Groups (Huber + Pairwise Ranking)
            if (par_gs > 0) {
                const int g0 = (par_gs * tid) / tw;
                const int g1 = (par_gs * (tid + 1)) / tw;
                const float inv_g = 1.0f / static_cast<float>(exact_bs + par_gs * 8);
                uint32_t coff_buf[32][kPats];
                float    pred_buf[32];
                float    grad_buf[32];

                for (int gi = g0; gi < g1; ++gi) {
                    const auto& grp = sib_groups_train[group_bidx[static_cast<size_t>(gi)]];
                    const int m = std::min<int>(grp.count, 32);
                    const uint32_t base = static_cast<uint32_t>(grp.stage) * static_cast<uint32_t>(kStates);

                    int best_y_idx = 0;
                    for (int a = 0; a < m; ++a) {
                        const auto& c = sib_children_train[grp.start + static_cast<size_t>(a)];
                        if (c.y < sib_children_train[grp.start + static_cast<size_t>(best_y_idx)].y) {
                            best_y_idx = a;
                        }
                        uint32_t off[kPats];
                        p2c::eval::EndgameMoEval::compute_offsets_v2(c.P, c.O, off);
                        float pr = b_fp[grp.stage];
                        for (int p = 0; p < kPats; ++p) {
                            const uint32_t ci = base + cmap[off[p]];
                            coff_buf[a][p] = ci;
                            pr += w_fp[ci];
                        }
                        pred_buf[a] = pr;
                        // Child Huber gradient
                        grad_buf[a] = std::clamp(pr - c.y, -kHuber, kHuber) * inv_g;
                    }

                    // Sibling Pairwise Ranking gradient (Huber-scale normalized, 2x Top-1 emphasis)
                    if (kPairW > 0.0f && m >= 2) {
                        const float pair_norm = (kPairW * 4.0f / static_cast<float>(std::max(1, m - 1))) * inv_g;
                        for (int a = 0; a < m; ++a) {
                            const float ya = sib_children_train[grp.start + static_cast<size_t>(a)].y;
                            for (int b = a + 1; b < m; ++b) {
                                const float yb = sib_children_train[grp.start + static_cast<size_t>(b)].y;
                                const float raw_dy = ya - yb;
                                const float ady = std::abs(raw_dy);
                                if (ady < 0.5f) continue;
                                const float sign_ab = (raw_dy > 0.0f) ? 1.0f : -1.0f;
                                const float top1_mult = (a == best_y_idx || b == best_y_idx) ? 2.0f : 1.0f;
                                const float w_ab = std::min(ady / 4.0f, 2.0f) * pair_norm * top1_mult;
                                const float margin = sign_ab * (pred_buf[a] - pred_buf[b]) * 0.5f;
                                const float p_wrong = 1.0f / (1.0f + std::exp(std::clamp(margin, -20.0f, 20.0f)));
                                const float pg = sign_ab * 0.5f * w_ab * p_wrong;
                                grad_buf[a] -= pg;
                                grad_buf[b] += pg;
                            }
                        }
                    }

                    for (int a = 0; a < m; ++a) {
                        const float g = grad_buf[a];
                        gb[grp.stage] += g;
                        for (int p = 0; p < kPats; ++p) {
                            tb.idx.push_back(coff_buf[a][p]);
                            tb.val.push_back(g);
                        }
                    }
                }
            }

            for (int s = 0; s < kStages; ++s) {
                bgrad_t[static_cast<size_t>(tid) * static_cast<size_t>(kStages) + static_cast<size_t>(s)] = gb[s];
            }
        };

        pool_v2.run(run_slice);

        float bg[kStages]{};
        for (int t = 0; t < tw; ++t) {
            for (int s = 0; s < kStages; ++s) {
                bg[s] += bgrad_t[static_cast<size_t>(t) * static_cast<size_t>(kStages) + static_cast<size_t>(s)];
            }
        }

        touched.clear();
        for (const auto& tb : tbufs) {
            const size_t m = tb.idx.size();
            for (size_t k = 0; k < m; ++k) {
                const uint32_t idx = tb.idx[k];
                if (seen_step[idx] != st) {
                    seen_step[idx] = st;
                    grad_acc[idx]  = tb.val[k];
                    touched.push_back(static_cast<int>(idx));
                } else {
                    grad_acc[idx] += tb.val[k];
                }
            }
        }

        const double warmup = (st <= 200) ? (0.1 + 0.9 * static_cast<double>(st) / 200.0) : 1.0;
        const double prog = static_cast<double>(st) / static_cast<double>(steps);
        const double cos_d = 0.05 + 0.95 * 0.5 * (1.0 + std::cos(kPi * prog));
        const float lr = static_cast<float>(base_lr * warmup * cos_d);

        for (int s = 0; s < kStages; ++s) {
            if (bg[s] == 0.0f) continue;
            if (t_b[s] < 65535u) ++t_b[s];
            const uint16_t tc = t_b[s];
            const float inv_bc1 = (tc < 256u)  ? inv_bc1_lut[tc]  : 1.0f;
            const float inv_bc2 = (tc < 4096u) ? inv_bc2_lut[tc] : 1.0f;
            m_b[s] = kBeta1 * m_b[s] + (1.0f - kBeta1) * bg[s];
            v_b[s] = kBeta2 * v_b[s] + (1.0f - kBeta2) * (bg[s] * bg[s]);
            const float mh = m_b[s] * inv_bc1;
            const float vh = v_b[s] * inv_bc2;
            b_fp[s] -= lr * mh / (std::sqrt(vh) + kEps);
        }

        for (int idx : touched) {
            const size_t u = static_cast<size_t>(idx);
            if (t_w[u] < 65535u) ++t_w[u];
            const uint16_t tc = t_w[u];
            const float inv_bc1 = (tc < 256u)  ? inv_bc1_lut[tc]  : 1.0f;
            const float inv_bc2 = (tc < 4096u) ? inv_bc2_lut[tc] : 1.0f;
            const float g = grad_acc[u];
            const float m = kBeta1 * m_w[u] + (1.0f - kBeta1) * g;
            const float v = kBeta2 * v_w[u] + (1.0f - kBeta2) * (g * g);
            m_w[u] = m;
            v_w[u] = v;
            const float mh = m * inv_bc1;
            const float vh = v * inv_bc2;
            const float wi = w_fp[u];
            w_fp[u] = wi * (1.0f - lr * kWd) - lr * mh / (std::sqrt(vh) + kEps);
        }
    }

    double mae1 = 0.0, rmse1 = 0.0;
    eval_exact_fp(exact_val, mae1, rmse1);
    double sib_mae_fp = 0.0, sib_top1_fp = 0.0, sib_conc_fp = 0.0;
    eval_sib_fp(sib_mae_fp, sib_top1_fp, sib_conc_fp);

    auto mo = std::make_shared<p2c::eval::EndgameMoEval>();
    mo->init_v2();
    constexpr double kScale = static_cast<double>(p2c::eval::EndgameMoEval::kV2Scale);
    for (int s = 0; s < kStages; ++s) {
        const long bq = std::lround(static_cast<double>(b_fp[s]) * kScale);
        mo->bias_v2[s] = static_cast<int32_t>(std::clamp<long>(bq, -200000L, 200000L));
        const size_t base = static_cast<size_t>(s) * static_cast<size_t>(kStates);
        int8_t* dst = mo->weights_v2.data() + base;
        for (int idx = 0; idx < kStates; ++idx) {
            const float wf = w_fp[base + cmap[static_cast<size_t>(idx)]];
            const long wq = std::lround(static_cast<double>(wf) * kScale);
            dst[idx] = static_cast<int8_t>(std::clamp<long>(wq, -127L, 127L));
        }
    }
    mo->symmetrize();
    mo->loaded = true;

    double q_mae = 0.0;
    if (!exact_val.empty()) {
        double q_abs = 0.0;
        for (const auto& s : exact_val) {
            const double pred = static_cast<double>(mo->evaluate(s.P, s.O, s.empties))
                              / static_cast<double>(p2c::SCORE_UNIT);
            q_abs += std::abs(pred - static_cast<double>(s.y));
        }
        q_mae = q_abs / static_cast<double>(exact_val.size());
    }

    double q_sib_top1 = 0.0, q_sib_conc = 0.0;
    if (!sib_groups_val.empty()) {
        size_t top1_ok = 0, pair_ok = 0, pair_tot = 0;
        for (const auto& g : sib_groups_val) {
            int32_t preds[32];
            int best_y = 0, best_p = 0;
            for (int i = 0; i < g.count; ++i) {
                const auto& c = sib_children_val[g.start + static_cast<size_t>(i)];
                preds[i] = mo->evaluate(c.P, c.O, c.empties);
                if (c.y < sib_children_val[g.start + static_cast<size_t>(best_y)].y) best_y = i;
                if (preds[i] < preds[best_p]) best_p = i;
            }
            if (best_p == best_y) ++top1_ok;
            for (int a = 0; a < g.count; ++a) {
                const float ya = sib_children_val[g.start + static_cast<size_t>(a)].y;
                for (int b = a + 1; b < g.count; ++b) {
                    const float yb = sib_children_val[g.start + static_cast<size_t>(b)].y;
                    if (std::abs(ya - yb) < 0.5f) continue;
                    ++pair_tot;
                    if ((static_cast<float>(preds[a] - preds[b])) * (ya - yb) > 0.0f) ++pair_ok;
                }
            }
        }
        q_sib_top1 = static_cast<double>(top1_ok) / static_cast<double>(sib_groups_val.size());
        q_sib_conc = (pair_tot > 0) ? (static_cast<double>(pair_ok) / static_cast<double>(pair_tot)) : 1.0;
    }

    if (!safe_create_parent_dir(out_path)) return 1;
    if (!mo->save(out_path)) {
        std::fprintf(stderr, "Error: failed to save EndgameMoEval v2 to '%s'\n", out_path.c_str());
        return 1;
    }

    const double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    std::printf("TrainEgMo v2: exact=%zu par_groups=%zu steps=%d | ExactValMAE: %.3f -> %.3f (RMSE %.3f, QuantMAE=%.3f) | SibValMAE=%.3f Top1=%.2f%%->%.2f%% Conc=%.2f%%->%.2f%% | %.2fs -> %s\n",
                exact_train.size(), sib_groups_train.size(), steps,
                mae0, mae1, rmse1, q_mae,
                sib_mae_fp, sib_top1_fp * 100.0, q_sib_top1 * 100.0,
                sib_conc_fp * 100.0, q_sib_conc * 100.0,
                sec, out_path.c_str());
    return 0;
}

inline int cmd_train_eofm(const ArgParser& ap) {
    const std::string ring_v2_p = ap.get_str("--ring-v2", "");
    const std::string out_p2z   = ap.get_str("--out", "eofm_v1.p2z");
    const uint64_t    ring_cap  = ap.get_u64("--ring-cap", 0ULL);
    if (ring_v2_p.empty()) {
        std::fprintf(stderr, "Error: train-eofm requires --ring-v2 <path>\n");
        return 1;
    }
    p2c::train::MmapRingBufferV2 ring_v2;
    if (!ring_v2.open(ring_v2_p, ring_cap, false, true) || ring_v2.size() == 0) {
        std::fprintf(stderr, "Error: failed to open v2 ring buffer '%s'\n", ring_v2_p.c_str());
        return 1;
    }
    if (!safe_create_parent_dir(out_p2z)) return 1;

    p2c::train::EoFmTrainConfig cfg{};
    cfg.num_threads     = ap.get_int("--threads", 4);
    cfg.batch_size      = ap.get_int("--batch", 2048);
    cfg.pairs_per_step  = ap.get_int("--pairs-per-step", 256);
    cfg.phase1_epochs   = ap.get_int("--phase1-epochs", 2);
    cfg.phase2_epochs   = ap.get_int("--phase2-epochs", 6);
    cfg.phase2a_epochs  = ap.get_int("--phase2a-epochs", 2);
    cfg.phase2b_epochs  = ap.get_int("--phase2b-epochs", 4);
    cfg.sigma_epochs    = ap.get_int("--sigma-epochs", 8);
    cfg.p1_lr_start     = static_cast<float>(ap.get_double("--p1-lr", 0.030));
    cfg.p1_lr_end       = static_cast<float>(ap.get_double("--p1-lr-end", 0.002));
    cfg.p2_lr_start     = static_cast<float>(ap.get_double("--p2-lr", 0.015));
    cfg.p2_lr_end       = static_cast<float>(ap.get_double("--p2-lr-end", 0.001));
    cfg.p2_lin_lr_ratio = static_cast<float>(ap.get_double("--p2-lin-lr-ratio", 0.50));
    cfg.min_fm_count    = ap.get_int("--min-fm-count", 0);
    cfg.recent_ratio    = static_cast<float>(ap.get_double("--recent-ratio", 0.0));
    cfg.recent_window   = ap.get_u64("--recent-window", 0ULL);
    cfg.seed            = ap.get_u64("--seed", 0xE6B00001ULL);

    p2c::train::EoFmTrainer trainer(cfg.seed);
    const auto rep = trainer.train_from_ring_v2(ring_v2, out_p2z, cfg);
    std::printf("TrainEoFm: Train=%llu Val=%llu | P1_MAE=%.3f -> P2Best(MAE=%.3f mid20_30=%.3f ForkLeafRMSE=%.3f PairAcc=%.4f) | QuantRMS=%.4f (%s) saved=%d (%.1fs)\n",
                static_cast<unsigned long long>(rep.train_count),
                static_cast<unsigned long long>(rep.val_count),
                rep.phase1_val.overall_mae_discs,
                rep.phase2_best_val.overall_mae_discs,
                rep.phase2_best_val.mid20_30_mae,
                rep.phase2_best_val.fork_leaf_rmse,
                rep.phase2_best_val.pair_acc,
                rep.quant_rms_discs,
                rep.quant_passed ? "PASS" : "WARN",
                rep.saved ? 1 : 0,
                rep.elapsed_sec);
    return rep.saved ? 0 : 1;
}


inline int cmd_train_p2core(const ArgParser& ap) {
    const std::string ring_v2_p        = ap.get_str("--ring-v2", "");
    const std::string ring_v2_extra_p  = ap.get_str("--ring-v2-extra", "");
    const std::string ring_v2_extra2_p = ap.get_str("--ring-v2-extra2", "");
    const std::string ring_v2_extra3_p = ap.get_str("--ring-v2-extra3", "");
    const std::string ring_v2_extra4_p = ap.get_str("--ring-v2-extra4", "");
    const std::string ring_v2_dag_p    = ap.get_str("--ring-v2-dag", "");
    const std::string arch            = ap.get_str("--arch", "v1");
    const std::string out_p2z         = ap.get_str("--out", "p2core_v1.p2z");
    const uint64_t    ring_cap        = ap.get_u64("--ring-cap", 0ULL);
    if (ring_v2_p.empty()) {
        std::fprintf(stderr, "Error: train-p2core requires --ring-v2 <path>\n");
        return 1;
    }
    if (arch != "v1" && arch != "v2" && arch != "v3" && arch != "v4") {
        std::fprintf(stderr, "Error: train-p2core --arch must be 'v1', 'v2', 'v3', or 'v4' (got '%s')\n", arch.c_str());
        return 1;
    }
    p2c::train::MmapRingBufferV2 ring_v2;
    if (!ring_v2.open(ring_v2_p, ring_cap, false, true) || ring_v2.size() == 0) {
        std::fprintf(stderr, "Error: failed to open v2 ring buffer '%s'\n", ring_v2_p.c_str());
        return 1;
    }
    p2c::train::MmapRingBufferV2 ring_v2_extra;
    const p2c::train::MmapRingBufferV2* extra_ptr = nullptr;
    if (!ring_v2_extra_p.empty()) {
        if (!ring_v2_extra.open(ring_v2_extra_p, 0ULL, false, true) || ring_v2_extra.size() == 0) {
            std::fprintf(stderr, "Error: failed to open extra v2 ring buffer '%s'\n", ring_v2_extra_p.c_str());
            return 1;
        }
        extra_ptr = &ring_v2_extra;
    }
    p2c::train::MmapRingBufferV2 ring_v2_extra2;
    const p2c::train::MmapRingBufferV2* extra2_ptr = nullptr;
    if (!ring_v2_extra2_p.empty()) {
        if (!ring_v2_extra2.open(ring_v2_extra2_p, 0ULL, false, true) || ring_v2_extra2.size() == 0) {
            std::fprintf(stderr, "Error: failed to open extra2 v2 ring buffer '%s'\n", ring_v2_extra2_p.c_str());
            return 1;
        }
        extra2_ptr = &ring_v2_extra2;
    }
    p2c::train::MmapRingBufferV2 ring_v2_extra3;
    const p2c::train::MmapRingBufferV2* extra3_ptr = nullptr;
    if (!ring_v2_extra3_p.empty()) {
        if (!ring_v2_extra3.open(ring_v2_extra3_p, 0ULL, false, true) || ring_v2_extra3.size() == 0) {
            std::fprintf(stderr, "Error: failed to open extra3 v2 ring buffer '%s'\n", ring_v2_extra3_p.c_str());
            return 1;
        }
        extra3_ptr = &ring_v2_extra3;
    }
    p2c::train::MmapRingBufferV2 ring_v2_extra4;
    const p2c::train::MmapRingBufferV2* extra4_ptr = nullptr;
    if (!ring_v2_extra4_p.empty()) {
        if (!ring_v2_extra4.open(ring_v2_extra4_p, 0ULL, false, true) || ring_v2_extra4.size() == 0) {
            std::fprintf(stderr, "Error: failed to open extra4 v2 ring buffer '%s'\n", ring_v2_extra4_p.c_str());
            return 1;
        }
        extra4_ptr = &ring_v2_extra4;
    }
    p2c::train::MmapRingBufferV2 ring_v2_dag;
    const p2c::train::MmapRingBufferV2* dag_ptr = nullptr;
    if (!ring_v2_dag_p.empty()) {
        if (!ring_v2_dag.open(ring_v2_dag_p, 0ULL, false, true) || ring_v2_dag.size() == 0) {
            std::fprintf(stderr, "Error: failed to open dag v2 ring buffer '%s'\n", ring_v2_dag_p.c_str());
            return 1;
        }
        dag_ptr = &ring_v2_dag;
    }
    if (!safe_create_parent_dir(out_p2z)) return 1;

    p2c::train::P2CoreTrainConfig cfg{};
    cfg.num_threads   = ap.get_int("--threads", 4);
    cfg.batch_size    = ap.get_int("--batch", 4096);
    cfg.num_stages    = ap.get_int("--num-stages", 22);
    if (cfg.num_stages != 22 && cfg.num_stages != 60) {
        std::fprintf(stderr, "Error: train-p2core --num-stages must be 22 or 60 (got %d)\n", cfg.num_stages);
        return 1;
    }
    cfg.phase1_epochs = ap.get_int("--phase1-epochs", 6);
    cfg.phase2_epochs = ap.get_int("--phase2-epochs", 4);
    cfg.sigma_epochs  = ap.get_int("--sigma-epochs", 6);
    cfg.p1_lr_start   = static_cast<float>(ap.get_double("--p1-lr", 0.025));
    cfg.p1_lr_end     = static_cast<float>(ap.get_double("--p1-lr-end", 0.001));
    cfg.p2_lr_start   = static_cast<float>(ap.get_double("--p2-lr", 0.010));
    cfg.p2_lr_end     = static_cast<float>(ap.get_double("--p2-lr-end", 0.001));
    cfg.sigma_lr      = static_cast<float>(ap.get_double("--sigma-lr", 0.025));
    cfg.l2_reg        = static_cast<float>(ap.get_double("--l2-reg", 2.5e-4));
    cfg.parent_l2_reg = static_cast<float>(ap.get_double("--parent-l2-reg", 1.0e-4));
    cfg.wd_mid22      = static_cast<float>(ap.get_double("--wd-mid22", 1.5e-4));
    cfg.wd_fine60     = static_cast<float>(ap.get_double("--wd-fine60", 4.0e-4));
    cfg.pair_weight   = static_cast<float>(ap.get_double("--pair-weight", 0.25));
    cfg.gen_half_life = static_cast<float>(ap.get_double("--gen-half-life", 0.0));
    cfg.gen_min_weight = static_cast<float>(ap.get_double("--gen-min-weight", 0.20));
    cfg.use_wdl_loss   = !ap.has_flag("--no-wdl-loss");
    cfg.recent_ratio   = static_cast<float>(ap.get_double("--recent-ratio", 0.0));
    cfg.recent_window  = ap.get_u64("--recent-window", 0ULL);
    cfg.train_nl_head  = !ap.has_flag("--no-nl-head");
    cfg.train_sigma   = !ap.has_flag("--no-sigma");
    cfg.apply_unit_slope     = ap.has_flag("--unit-slope");
    const std::string opt_str = ap.get_str("--optimizer", "adamw");
    if (opt_str != "adamw" && opt_str != "pcg") {
        std::fprintf(stderr, "Error: train-p2core --optimizer must be 'adamw' or 'pcg' (got '%s')\n", opt_str.c_str());
        return 1;
    }
    cfg.use_pcg              = (opt_str == "pcg");
    cfg.pcg_outer            = ap.get_int("--pcg-outer", 6);
    cfg.pcg_inner            = ap.get_int("--pcg-inner", 12);
    cfg.tail_window          = ap.get_u64("--tail-window", 0ULL);
    cfg.old_weight           = static_cast<float>(ap.get_double("--old-weight", 0.25));
    cfg.d4_leaf_weight       = static_cast<float>(ap.get_double("--d4-leaf-weight", 0.15));
    cfg.skip_d4_leaves       = ap.has_flag("--skip-d4-leaves");
    cfg.pcg_close_weight     = ap.has_flag("--pcg-close-weight");
    cfg.pcg_wdl_alpha        = static_cast<float>(ap.get_double("--pcg-wdl-alpha", 0.15));
    cfg.pcg_lam0             = static_cast<float>(ap.get_double("--pcg-lam0", 3.0));
    cfg.pcg_lameven          = static_cast<float>(ap.get_double("--pcg-lameven", 16.0));
    cfg.pcg_lamodd           = static_cast<float>(ap.get_double("--pcg-lamodd", 2.0));
    cfg.pcg_hier             = !ap.has_flag("--no-pcg-hier");
    cfg.pcg_multiscale       = !ap.has_flag("--no-pcg-multiscale");
    cfg.pcg_child_thomas     = !ap.has_flag("--no-pcg-child-thomas");
    const bool ms            = cfg.pcg_multiscale;
    cfg.pcg_lam0_glob_p      = static_cast<float>(ap.get_double("--pcg-lam0-glob-p", 0.5));
    cfg.pcg_lam0_glob_c      = static_cast<float>(ap.get_double("--pcg-lam0-glob-c", 3.0));
    cfg.pcg_lam0_c6_p        = static_cast<float>(ap.get_double("--pcg-lam0-c6-p", 2.0));
    cfg.pcg_lam0_c6_c        = static_cast<float>(ap.get_double("--pcg-lam0-c6-c", 10.0));
    cfg.pcg_lam_c6_adj       = static_cast<float>(ap.get_double("--pcg-lam-c6-adj", 12.0));
    cfg.pcg_lam0_parent      = static_cast<float>(ap.get_double("--pcg-lam0-parent", ms ? 6.0 : 1.0));
    cfg.pcg_lameven_parent   = static_cast<float>(ap.get_double("--pcg-lameven-parent", 30.0));
    cfg.pcg_lam0_child       = static_cast<float>(ap.get_double("--pcg-lam0-child", ms ? 24.0 : 6.0));
    cfg.pcg_lameven_child    = static_cast<float>(ap.get_double("--pcg-lameven-child", 24.0));
    cfg.pcg_lam0_small       = static_cast<float>(ap.get_double("--pcg-lam0-small", ms ? 8.0 : 2.0));
    cfg.pcg_lam0_surplus     = static_cast<float>(ap.get_double("--pcg-lam0-surplus", 0.75));
    cfg.pcg_pair_bounded     = !ap.has_flag("--pcg-pair-legacy");
    cfg.pcg_pair_weight      = static_cast<float>(ap.get_double("--pcg-pair-weight", 0.25));
    cfg.pcg_pair_delta       = static_cast<float>(ap.get_double("--pcg-pair-delta", 2.0));
    cfg.pcg_pair_over_eps    = static_cast<float>(ap.get_double("--pcg-pair-over-eps", 0.10));
    cfg.pcg_pair_tau         = static_cast<float>(ap.get_double("--pcg-pair-tau", 3.0));
    cfg.continuous_w_fin     = !ap.has_flag("--legacy-w-fin");
    cfg.extra_tail_window    = ap.get_u64("--extra-tail-window", 0ULL);
    cfg.extra_weight         = static_cast<float>(ap.get_double("--extra-weight", 1.0));
    cfg.extra_skip_d4_leaves = ap.has_flag("--extra-skip-d4-leaves");
    cfg.extra2_tail_window   = ap.get_u64("--extra2-tail-window", 0ULL);
    cfg.extra2_weight        = static_cast<float>(ap.get_double("--extra2-weight", 1.0));
    cfg.extra2_skip_d4_leaves = ap.has_flag("--extra2-skip-d4-leaves");
    cfg.extra3_tail_window    = ap.get_u64("--extra3-tail-window", 0ULL);
    cfg.extra3_weight         = static_cast<float>(ap.get_double("--extra3-weight", 1.0));
    cfg.extra3_skip_d4_leaves = ap.has_flag("--extra3-skip-d4-leaves");
    cfg.extra4_tail_window    = ap.get_u64("--extra4-tail-window", 0ULL);
    cfg.extra4_weight         = static_cast<float>(std::clamp(ap.get_double("--extra4-weight", 1.0), 0.0, 10.0));
    cfg.extra4_skip_d4_leaves = ap.has_flag("--extra4-skip-d4-leaves");
    cfg.extra4_skip_distill   = ap.has_flag("--extra4-no-distill");
    cfg.no_d4_leaf_boost     = ap.has_flag("--no-d4-leaf-boost");
    cfg.dag_weight           = static_cast<float>(ap.get_double("--dag-weight", 1.0));
    cfg.dag_replace_ply      = ap.get_int("--dag-replace-ply", 9);
    cfg.mlp_complete         = ap.has_flag("--mlp-complete");
    cfg.mlp_hidden           = ap.get_int("--mlp-hidden", 48);
    cfg.mlp_epochs           = ap.get_int("--mlp-epochs", 25);
    cfg.mlp_min_obs          = ap.get_int("--mlp-min-obs", 5);
    cfg.mlp_kappa            = static_cast<float>(ap.get_double("--mlp-kappa", -1.0));
    cfg.mlp_map_pcg          = !ap.has_flag("--no-mlp-map-pcg");
    cfg.mlp_map_inner        = ap.get_int("--mlp-map-inner", 10);
    cfg.enable_qat           = !ap.has_flag("--no-qat");
    cfg.qat_epochs           = ap.get_int("--qat-epochs", 2);
    cfg.qat_lr_start         = static_cast<float>(ap.get_double("--qat-lr", 0.004));
    cfg.qat_lr_end           = static_cast<float>(ap.get_double("--qat-lr-end", 0.0004));
    cfg.qat_pair_weight      = static_cast<float>(ap.get_double("--qat-pair-weight", 0.40));
    cfg.qat_anchor_reg       = static_cast<float>(ap.get_double("--qat-anchor-reg", 5.0e-4));
    cfg.qat_sat_penalty      = static_cast<float>(ap.get_double("--qat-sat-penalty", 0.05));
    cfg.qat_stage_shifts     = !ap.has_flag("--no-qat-stage-shifts");
    cfg.use_rcr_pair         = ap.has_flag("--rcr-pair");
    cfg.eg_weight_scale      = static_cast<float>(std::clamp(ap.get_double("--eg-weight-scale", 1.0), 0.0, 2.0));
    cfg.treestrap_weight     = static_cast<float>(std::clamp(ap.get_double("--treestrap-weight", 0.50), 0.0, 2.0));
    cfg.train_folded_fm      = ap.has_flag("--folded-fm");
    cfg.fm_rank              = ap.get_int("--fm-rank", 16);
    if (cfg.fm_rank != 8 && cfg.fm_rank != 16) {
        std::fprintf(stderr, "Error: --fm-rank must be 8 or 16 (got %d)\n", cfg.fm_rank);
        return 1;
    }
    cfg.fm_epochs            = ap.get_int("--fm-epochs", 3);
    cfg.fm_lr_start          = static_cast<float>(ap.get_double("--fm-lr", 0.015));
    cfg.fm_lr_end            = static_cast<float>(ap.get_double("--fm-lr-end", 0.001));
    cfg.fm_l2_reg            = static_cast<float>(ap.get_double("--fm-l2", 5.0e-4));
    cfg.fm_hl_weight         = static_cast<float>(ap.get_double("--fm-hl-weight", 0.15));
    cfg.fm_joint_epochs       = std::max(0, ap.get_int("--fm-joint-epochs", 0));
    cfg.fm_joint_lr_start     = static_cast<float>(ap.get_double("--fm-joint-lr", 0.002));
    cfg.fm_joint_lr_end       = static_cast<float>(ap.get_double("--fm-joint-lr-end", 0.0003));
    cfg.fm_joint_lin_lr_ratio = static_cast<float>(std::clamp(ap.get_double("--fm-joint-lin-ratio", 0.20), 0.01, 1.0));
    cfg.fm_joint_anchor_reg   = static_cast<float>(std::clamp(ap.get_double("--fm-joint-anchor", 5.0e-4), 0.0, 0.1));
    cfg.fm_v2_head            = ap.has_flag("--fm-v2-head");
    cfg.fm_joint_pair_weight  = static_cast<float>(std::clamp(ap.get_double("--fm-joint-pair-weight", 0.30), 0.0, 4.0));
    cfg.fm_own_weight         = static_cast<float>(std::clamp(ap.get_double("--fm-own-weight", 0.0), 0.0, 2.0));
    cfg.train_dual_screlu     = ap.has_flag("--dual-screlu");
    cfg.ds_exact_mob          = !ap.has_flag("--no-exact-mob");
    cfg.ds_rank               = ap.get_int("--ds-rank", 16);
    if (cfg.ds_rank != 16 && cfg.ds_rank != 32) {
        std::fprintf(stderr, "Error: --ds-rank must be 16 or 32 (got %d)\n", cfg.ds_rank);
        return 1;
    }
    cfg.ds_l2                 = ap.has_flag("--ds-l2");
    cfg.ds_pat8               = ap.has_flag("--ds-pat8");
    if ((cfg.ds_l2 || cfg.ds_pat8) && (!cfg.train_dual_screlu || cfg.ds_rank != 32)) {
        std::fprintf(stderr, "Error: --ds-l2 and --ds-pat8 require --dual-screlu --ds-rank 32\n");
        return 1;
    }
    if (cfg.ds_pat8 && arch != "v3") {
        std::fprintf(stderr, "Error: --ds-pat8 requires --arch v3\n");
        return 1;
    }
    if (cfg.train_folded_fm && cfg.train_dual_screlu) {
        std::fprintf(stderr, "Error: --folded-fm and --dual-screlu are mutually exclusive\n");
        return 1;
    }
    {
        const std::string dt_raw = ap.get_str("--distill-teachers", "");
        if (!dt_raw.empty()) {
            size_t pos = 0;
            while (pos <= dt_raw.size() && cfg.distill_teachers.size() < 8u) {
                const size_t comma = dt_raw.find(',', pos);
                const size_t end = (comma == std::string::npos) ? dt_raw.size() : comma;
                size_t b = pos;
                while (b < end && (dt_raw[b] == ' ' || dt_raw[b] == '\t' || dt_raw[b] == '\r' || dt_raw[b] == '\n')) ++b;
                size_t e = end;
                while (e > b && (dt_raw[e - 1] == ' ' || dt_raw[e - 1] == '\t' || dt_raw[e - 1] == '\r' || dt_raw[e - 1] == '\n')) --e;
                if (e > b) cfg.distill_teachers.emplace_back(dt_raw.substr(b, e - b));
                if (comma == std::string::npos) break;
                pos = comma + 1;
            }
        }
    }
    cfg.distill_alpha        = static_cast<float>(std::clamp(ap.get_double("--distill-alpha", 0.50), 0.0, 0.95));
    cfg.distill_tau_u        = static_cast<float>(std::clamp(ap.get_double("--distill-tau-u", 3.50), 0.0, 20.0));
    cfg.distill_max_ply      = std::clamp(ap.get_int("--distill-max-ply", 42), 0, 60);
    cfg.distill_hl_alpha     = static_cast<float>(std::clamp(ap.get_double("--distill-hl-alpha", 0.50), 0.0, 1.0));
    cfg.adamw_close_weight   = ap.has_flag("--adamw-close-weight");
    cfg.qat_dampen           = static_cast<float>(std::clamp(ap.get_double("--qat-dampen", 0.0), 0.0, 0.5));
    cfg.qat_ema_decay        = static_cast<float>(std::clamp(ap.get_double("--qat-ema-decay", 0.0), 0.0, 0.9999));
    cfg.close_weight_max_ply = std::clamp(ap.get_int("--close-weight-max-ply", 60), 0, 60);
    cfg.close_weight_floor   = static_cast<float>(std::clamp(ap.get_double("--close-weight-floor", 0.20), 0.05, 1.0));
    cfg.qat_jitter_weight    = static_cast<float>(std::clamp(ap.get_double("--qat-jitter-weight", 0.0), 0.0, 2.0));
    cfg.qat_jitter_stride    = std::clamp(ap.get_int("--qat-jitter-stride", 8), 1, 64);
    cfg.wdl_power_alpha      = static_cast<float>(std::clamp(ap.get_double("--wdl-power-alpha", 0.0), 0.0, 0.85));
    cfg.seed                 = ap.get_u64("--seed", 0xC0DE6401ULL);

    p2c::train::P2CorePipelineReport rep{};
    if (arch == "v4") {
        p2c::train::P2CoreV4Trainer trainer(cfg.seed);
        rep = trainer.train_from_ring_v2(ring_v2, out_p2z, cfg, extra_ptr, dag_ptr, extra2_ptr, extra3_ptr, extra4_ptr);
    } else if (arch == "v3") {
        p2c::train::P2CoreV3Trainer trainer(cfg.seed);
        rep = trainer.train_from_ring_v2(ring_v2, out_p2z, cfg, extra_ptr, dag_ptr, extra2_ptr, extra3_ptr, extra4_ptr);
    } else if (arch == "v2") {
        p2c::train::P2CoreV2Trainer trainer(cfg.seed);
        rep = trainer.train_from_ring_v2(ring_v2, out_p2z, cfg, extra_ptr, dag_ptr, extra2_ptr, extra3_ptr, extra4_ptr);
    } else {
        p2c::train::P2CoreTrainer trainer(cfg.seed);
        rep = trainer.train_from_ring_v2(ring_v2, out_p2z, cfg, extra_ptr, dag_ptr, extra2_ptr, extra3_ptr, extra4_ptr);
    }
    const int report_stages = (cfg.num_stages == 60) ? 60 : p2c::eval::P2CoreEval::kDefaultStages;
    std::printf("TrainP2Core: Train=%llu Val=%llu | P1(MAE=%.3f mid20_30=%.3f) -> P2(MAE=%.3f mid20_30=%.3f PairAcc=%.4f nl_stages=%d/%d) | SigRMSE=%.3f | QuantRMS=%.4f (%s) QuantVal(MAE=%.3f mid20_30=%.3f PairAcc=%.4f)",
                static_cast<unsigned long long>(rep.train_count),
                static_cast<unsigned long long>(rep.val_count),
                rep.phase1_val.overall_mae_discs,
                rep.phase1_val.mid20_30_mae,
                rep.phase2_val.overall_mae_discs,
                rep.phase2_val.mid20_30_mae,
                rep.phase2_val.pair_acc,
                rep.nl_stages_enabled, report_stages,
                rep.sigma_rmse_discs,
                rep.quant_rms_discs,
                rep.quant_passed ? "PASS" : "WARN",
                rep.quant_val.overall_mae_discs,
                rep.quant_val.mid20_30_mae,
                rep.quant_val.pair_acc);
    if (arch == "v3" || arch == "v4") {
        std::printf(" Shifts(A=%.2f B=%.2f C=%.2f)", rep.avg_shift_a, rep.avg_shift_b, rep.avg_shift_c);
    }
    if (cfg.train_folded_fm) {
        std::printf(" FM(k=%d%s en=%d/%d valMAE=%.3f)",
                    cfg.fm_rank, cfg.fm_v2_head ? " v2" : "",
                    rep.fm_stages_enabled, report_stages, rep.fm_val_mae_discs);
    }
    if (cfg.train_dual_screlu) {
        std::printf(" DS(H=%d%s%s mob=%d en=%d/%d valMAE=%.3f)",
                    cfg.ds_rank,
                    cfg.ds_l2 ? "+L2" : "",
                    cfg.ds_pat8 ? "+P8" : "",
                    cfg.ds_exact_mob ? 1 : 0,
                    rep.fm_stages_enabled, report_stages, rep.fm_val_mae_discs);
    }
    if (cfg.fm_joint_epochs > 0) {
        std::printf(" Joint(ep=%d pw=%.2f valMAE=%.3f)",
                    cfg.fm_joint_epochs, static_cast<double>(cfg.fm_joint_pair_weight),
                    rep.fm_joint_val_mae_discs);
    }
    if (cfg.fm_own_weight > 0.0f && rep.own_sample_count > 0u) {
        std::printf(" Own(n=%llu w=%.2f valMAE=%.3f)",
                    static_cast<unsigned long long>(rep.own_sample_count),
                    static_cast<double>(cfg.fm_own_weight),
                    rep.fm_own_val_mae);
    }
    if (rep.eval_jitter_discs > 0.0) {
        std::printf(" Jitter(all=%.3f eg19_26=%.3f)", rep.eval_jitter_discs, rep.eval_jitter_eg19_26);
    }
    std::printf(" saved=%d (%.1fs)\n", rep.saved ? 1 : 0, rep.elapsed_sec);
    return rep.saved ? 0 : 1;
}

inline int cmd_convert_eofm_to_p2core(const ArgParser& ap) {
    const std::string in_p2z  = ap.get_str("--in", "");
    const std::string out_p2z = ap.get_str("--out", "");
    if (in_p2z.empty() || out_p2z.empty()) {
        std::fprintf(stderr, "Error: convert-eofm-to-p2core requires --in <eofm.p2z> --out <p2core.p2z>\n");
        return 1;
    }
    auto src = std::make_shared<p2c::eval::EoFmEval::Weights>();
    if (!src->load_p2z(in_p2z)) {
        std::fprintf(stderr, "Error: failed to load EoFm weights from '%s'\n", in_p2z.c_str());
        return 1;
    }
    auto dst = p2c::eval::P2CoreEval::convert_from_eofm(*src);
    if (!safe_create_parent_dir(out_p2z)) return 1;
    if (!dst->save(out_p2z)) {
        std::fprintf(stderr, "Error: failed to save P2Core weights to '%s'\n", out_p2z.c_str());
        return 1;
    }
    std::printf("Converted EoFm '%s' (%.2f MiB) -> P2Core '%s' (%.2f MiB, %.1f KiB/stage)\n",
                in_p2z.c_str(), static_cast<double>(src->memory_bytes()) / (1024.0 * 1024.0),
                out_p2z.c_str(), static_cast<double>(dst->memory_bytes()) / (1024.0 * 1024.0),
                static_cast<double>(sizeof(p2c::eval::P2CoreEval::StageTable)) / 1024.0);
    return 0;
}

inline int cmd_calibrate_fastgate(const ArgParser& ap) {
    const std::string weights   = ap.get_str("--weights", "");
    const std::string mpc_p     = ap.get_str("--mpc-csv", "");
    const std::string xot_p     = ap.get_str("--xot", "data/xot_openings.txt");
    const std::string out_fg    = ap.get_str("--out", "eofm_fg.csv");
    const std::string merge_mpc = ap.get_str("--merge-mpc", "");

    auto w = std::make_shared<p2c::eval::EoFmEval::Weights>();
    if (!weights.empty() && !w->load_p2z(weights)) {
        std::fprintf(stderr, "Error: failed to load EO-FM .p2z from '%s'\n", weights.c_str());
        return 1;
    }
    p2c::eval::EoFmEval ev(w);

    p2c::search::MpcTable mpc;
    const p2c::search::MpcTable* mpc_ptr = nullptr;
    if (!mpc_p.empty()) {
        if (!p2c::train::load_calibrated_mpc(mpc_p, mpc)) {
            std::fprintf(stderr, "Error: failed to load --mpc-csv '%s'\n", mpc_p.c_str());
            return 1;
        }
        mpc_ptr = &mpc;
    }

    auto openings = p2c::arena::load_xot_openings(xot_p);
    if (openings.empty()) openings = p2c::arena::generate_xot_openings(300);

    if (!safe_create_parent_dir(out_fg)) return 1;

    p2c::train::FastGateCalibConfig cfg{};
    cfg.depth          = ap.get_int("--depth", 8);
    cfg.target_samples = ap.get_int("--target-samples", 250000);
    cfg.num_threads    = ap.get_int("--threads", 4);
    cfg.mpc_t_base     = static_cast<float>(ap.get_double("--mpc-t-base", 1.45));
    cfg.seed           = ap.get_u64("--seed", 0xF6CA11B001ULL);

    const auto res = p2c::train::calibrate_fastgate(ev, mpc_ptr, openings, out_fg, merge_mpc, cfg);
    std::printf("CalibrateFastGate: collected=%llu (%.2fs) saved=%d merged=%d\n",
                static_cast<unsigned long long>(res.total_collected),
                res.elapsed_sec, res.saved ? 1 : 0, res.merged ? 1 : 0);
    const char* mode_names[2] = {"NORMAL_NW", "MPC_PROBE"};
    for (int m = 0; m < 2; ++m) {
        const auto& ms = res.mode_stats[static_cast<size_t>(m)];
        const double n = static_cast<double>(std::max<uint64_t>(1, ms.total_leaves));
        const double g1_pct   = 100.0 * static_cast<double>(ms.g1_skips) / n;
        const double g2_pct   = 100.0 * static_cast<double>(ms.g2_skips) / n;
        const double tot_pct  = g1_pct + g2_pct;
        const double mis_pct  = 100.0 * static_cast<double>(ms.miscuts) / n;
        const double vq4_pct  = ms.volq4_leaves
            ? (100.0 * static_cast<double>(ms.volq4_miscuts) / static_cast<double>(ms.volq4_leaves))
            : 0.0;
        std::printf("  Mode %-9s (leaves=%llu): G1_Skip=%.2f%% G2_Skip=%.2f%% Total_Skip=%.2f%% | Miscut=%.3f%% VolQ4_Miscut=%.3f%% ExpLoss=%.4f discs\n",
                    mode_names[m], static_cast<unsigned long long>(ms.total_leaves),
                    g1_pct, g2_pct, tot_pct, mis_pct, vq4_pct, ms.exp_disc_loss);
    }
    return res.saved ? 0 : 1;
}

inline std::shared_ptr<const p2c::eval::EndgameMoEval> load_eg_mo_file(const std::string& path, bool& ok) {
    ok = true;
    if (path.empty()) return nullptr;
    auto mo = std::make_shared<p2c::eval::EndgameMoEval>();
    if (!mo->load(path)) {
        std::fprintf(stderr, "Error: failed to load EndgameMoEval '%s'\n", path.c_str());
        ok = false;
        return nullptr;
    }
    return mo;
}

inline std::shared_ptr<const p2c::eval::MidMoEval> load_mid_mo_file(const std::string& path, bool& ok) {
    ok = true;
    if (path.empty()) return nullptr;
    auto mo = std::make_shared<p2c::eval::MidMoEval>();
    if (!mo->load(path)) {
        std::fprintf(stderr, "Error: failed to load MidMoEval '%s'\n", path.c_str());
        ok = false;
        return nullptr;
    }
    return mo;
}

struct CommonSearchCliOpts {
    int   endgame_empties        = 12;
    int   endgame_wld_empties    = 0;
    int   endgame_mpc_empties    = 0;
    float endgame_mpc_t          = 1.85f;
    int   endgame_mpc_leaf_exact = 12;
    float mpc_t_base             = 1.55f;
    bool  multi_stage_mpc        = false;
    bool  static_mpc             = false;
    bool  fast_gate              = false;
    float fast_gate_mult         = 2.5f;
    bool  fast_move_order        = false;
    bool  midgame_lmr_v2         = false;
    bool  endgame_ladder         = false;
    bool  eg_wld_first           = false;
    bool  cut_asym_mpc           = false;
    float cut_mpc_t_delta        = 0.12f;
    bool  mid_iir                = false;
    int   iir_min_depth          = 6;
    bool  mid_multicut           = false;
    int   multicut_m             = 6;
    int   multicut_c             = 3;
    bool  raw_enable_lmr         = false;
    bool  raw_no_lmr             = false;
    bool  disable_lmr            = true;
    bool  mpc_no_recursive       = false;
    bool  mid_mpc_recursive      = false;
    int   d1_skip_moves_empties  = 20;
    bool  d2_tt_probe            = true;
    float static_mpc_d2_t_offset = 0.35f;
    bool  mid_mpc_d3             = true;
    int   mo_1ply_top_k          = 5;
    int   etc_min_depth          = 6;
    bool  use_corr_hist          = false;
    float corr_hist_scale        = 1.0f;
    bool  mpc_tt_store           = false;
    bool  use_ua_mpc             = false;
    float ua_mpc_strength        = 1.0f;
};

static CommonSearchCliOpts parse_common_search_cli(const ArgParser& ap,
                                                   bool spsa_defaults = false,
                                                   int default_endgame = -1) {
    CommonSearchCliOpts o{};
    const int def_eg = (default_endgame >= 0) ? default_endgame : (spsa_defaults ? 18 : 12);
    o.endgame_empties        = ap.get_int("--endgame", def_eg);
    o.endgame_wld_empties    = ap.get_int("--endgame-wld", 0);
    o.endgame_mpc_empties    = ap.get_int("--endgame-mpc", spsa_defaults ? 26 : 0);
    o.endgame_mpc_t          = static_cast<float>(ap.get_double("--endgame-mpc-t", 1.85));
    o.endgame_mpc_leaf_exact = ap.get_int("--endgame-mpc-leaf", spsa_defaults ? 14 : 12);
    o.mpc_t_base             = static_cast<float>(ap.get_double("--mpc-t-base", spsa_defaults ? 0.95 : 1.55));
    o.multi_stage_mpc        = spsa_defaults ? !ap.has_flag("--no-multi-mpc") : ap.has_flag("--multi-mpc");
    o.static_mpc             = spsa_defaults ? !ap.has_flag("--no-static-mpc") : ap.has_flag("--static-mpc");
    o.fast_gate              = ap.has_flag("--fast-gate");
    o.fast_gate_mult         = static_cast<float>(ap.get_double("--fast-gate-mult", 2.5));
    o.fast_move_order        = ap.has_flag("--fast-mo");
    o.midgame_lmr_v2         = ap.has_flag("--mid-lmr");
    o.endgame_ladder         = spsa_defaults ? !ap.has_flag("--no-eg-ladder") : ap.has_flag("--eg-ladder");
    o.eg_wld_first           = ap.has_flag("--eg-wld-first");
    o.cut_asym_mpc           = ap.has_flag("--cut-asym-mpc");
    o.cut_mpc_t_delta        = static_cast<float>(std::clamp(ap.get_double("--cut-mpc-delta", 0.12), 0.0, 0.50));
    o.mid_iir                = ap.has_flag("--mid-iir");
    o.iir_min_depth          = std::clamp(ap.get_int("--iir-min-depth", 6), 4, 12);
    o.mid_multicut           = ap.has_flag("--mid-multicut");
    o.multicut_m             = std::clamp(ap.get_int("--multicut-m", 6), 2, 12);
    o.multicut_c             = std::clamp(ap.get_int("--multicut-c", 3), 2, 6);
    o.raw_enable_lmr         = o.midgame_lmr_v2 || ap.has_flag("--enable-lmr");
    o.raw_no_lmr             = ap.has_flag("--no-lmr");
    o.disable_lmr            = o.raw_no_lmr ? true : !o.raw_enable_lmr;
    o.mpc_no_recursive       = ap.has_flag("--mpc-no-rec");
    o.mid_mpc_recursive      = ap.has_flag("--mid-mpc-rec");
    o.d1_skip_moves_empties  = ap.get_int("--d1-skip-moves-emp", 20);
    o.d2_tt_probe            = !ap.has_flag("--no-d2-tt-probe");
    o.static_mpc_d2_t_offset = static_cast<float>(ap.get_double("--d2-mpc-offset", 0.35));
    o.mid_mpc_d3             = !ap.has_flag("--no-mid-mpc-d3");
    o.mo_1ply_top_k          = ap.get_int("--mo-1ply-top-k", 5);
    o.etc_min_depth          = ap.get_int("--etc-min-depth", 6);
    o.use_corr_hist          = ap.has_flag("--corr-hist");
    o.corr_hist_scale        = static_cast<float>(ap.get_double("--corr-hist-scale", 1.0));
    o.mpc_tt_store           = ap.has_flag("--mpc-tt-store");
    o.use_ua_mpc             = ap.has_flag("--ua-mpc");
    o.ua_mpc_strength        = std::clamp(static_cast<float>(ap.get_double("--ua-mpc-strength", 1.0)), 0.0f, 2.0f);
    return o;
}

inline int cmd_arena(const ArgParser& ap) {
    ModelKind mk_cand = ModelKind::CandB8;
    ModelKind mk_base = ModelKind::Null;
    if (!parse_model_kind(ap.get_str("--cand-model", "cand_b8"), mk_cand)) return 1;
    if (!parse_model_kind(ap.get_str("--base-model", "null"), mk_base)) return 1;

    const std::string cand_w     = ap.get_str("--cand-weights", "");
    const std::string base_w     = ap.get_str("--base-weights", "");
    const std::string xot_p      = ap.get_str("--xot", "data/xot_openings.txt");
    const std::string mpc_shared = ap.get_str("--mpc-csv", "");
    const std::string cand_mpc_p = ap.get_str("--cand-mpc-csv", mpc_shared);
    const std::string base_mpc_p = ap.get_str("--base-mpc-csv", mpc_shared);
    const std::string pwl_shared = ap.get_str("--pwl-csv", "");
    const std::string cand_pwl_p = ap.get_str("--cand-pwl-csv", pwl_shared);
    const std::string base_pwl_p = ap.get_str("--base-pwl-csv", pwl_shared);
    const std::string fg_shared  = ap.get_str("--fg-csv", "");
    const std::string cand_fg_p  = ap.get_str("--cand-fg-csv", fg_shared);
    const std::string base_fg_p  = ap.get_str("--base-fg-csv", fg_shared);
    const std::string mo_shared      = ap.get_str("--eg-mo", "");
    const std::string cand_mo_p      = ap.get_str("--cand-eg-mo", mo_shared);
    const std::string base_mo_p      = ap.get_str("--base-eg-mo", mo_shared);
    const std::string mid_mo_shared  = ap.get_str("--mid-mo", "");
    const std::string cand_mid_mo_p  = ap.get_str("--cand-mid-mo", mid_mo_shared);
    const std::string base_mid_mo_p  = ap.get_str("--base-mid-mo", mid_mo_shared);

    bool mo_ok1 = true, mo_ok2 = true, mid_ok1 = true, mid_ok2 = true;
    auto cand_mo     = load_eg_mo_file(cand_mo_p, mo_ok1);
    auto base_mo     = load_eg_mo_file(base_mo_p, mo_ok2);
    auto cand_mid_mo = load_mid_mo_file(cand_mid_mo_p, mid_ok1);
    auto base_mid_mo = load_mid_mo_file(base_mid_mo_p, mid_ok2);
    if (!mo_ok1 || !mo_ok2 || !mid_ok1 || !mid_ok2) return 1;

    auto openings = p2c::arena::load_xot_openings(xot_p);
    if (openings.empty()) {
        openings = p2c::arena::generate_xot_openings(300);
    }

    p2c::search::MpcTable cand_mpc, base_mpc;
    const p2c::search::MpcTable* cand_mpc_ptr = nullptr;
    const p2c::search::MpcTable* base_mpc_ptr = nullptr;
    const double shared_eg_c0 = ap.get_double("--eg-mpc-c0", 0.0);
    const double cand_eg_c0   = ap.get_double("--cand-eg-mpc-c0", shared_eg_c0);
    const double base_eg_c0   = ap.get_double("--base-eg-mpc-c0", shared_eg_c0);
    if (!cand_mpc_p.empty()) {
        if (!p2c::train::load_calibrated_mpc(cand_mpc_p, cand_mpc)) {
            std::fprintf(stderr, "Error: failed to load candidate MPC CSV '%s'\n", cand_mpc_p.c_str());
            return 1;
        }
        if (cand_eg_c0 > 0.0) {
            cand_mpc.override_param_eg_c0(static_cast<float>(cand_eg_c0), 1.0f);
        }
        cand_mpc_ptr = &cand_mpc;
    }
    if (!base_mpc_p.empty()) {
        if (!p2c::train::load_calibrated_mpc(base_mpc_p, base_mpc)) {
            std::fprintf(stderr, "Error: failed to load baseline MPC CSV '%s'\n", base_mpc_p.c_str());
            return 1;
        }
        if (base_eg_c0 > 0.0) {
            base_mpc.override_param_eg_c0(static_cast<float>(base_eg_c0), 1.0f);
        }
        base_mpc_ptr = &base_mpc;
    }

    const auto scli = parse_common_search_cli(ap, false);

    p2c::arena::ArenaConfig cfg{};
    cfg.depth               = ap.get_int("--depth", 4);
    cfg.time_limit_ms       = ap.get_int("--time-ms", 0);
    cfg.game_time_ms        = ap.get_int("--game-time-ms", 0);
    cfg.endgame_empties          = scli.endgame_empties;
    cfg.endgame_mpc_empties      = scli.endgame_mpc_empties;
    cfg.cand_endgame_mpc_empties = ap.get_int("--cand-endgame-mpc", -1);
    cfg.base_endgame_mpc_empties = ap.get_int("--base-endgame-mpc", -1);
    cfg.endgame_mpc_t            = scli.endgame_mpc_t;
    cfg.endgame_mpc_leaf_exact   = scli.endgame_mpc_leaf_exact;
    cfg.cand_endgame_wld_empties = ap.get_int("--cand-endgame-wld", scli.endgame_wld_empties);
    cfg.base_endgame_wld_empties = ap.get_int("--base-endgame-wld", scli.endgame_wld_empties);
    cfg.cand_multi_stage_mpc     = scli.multi_stage_mpc || ap.has_flag("--cand-multi-mpc");
    cfg.base_multi_stage_mpc     = scli.multi_stage_mpc || ap.has_flag("--base-multi-mpc");
    cfg.cand_static_mpc          = scli.static_mpc || ap.has_flag("--cand-static-mpc");
    cfg.base_static_mpc          = scli.static_mpc || ap.has_flag("--base-static-mpc");
    cfg.cand_fast_gate           = scli.fast_gate || ap.has_flag("--cand-fast-gate");
    cfg.base_fast_gate           = scli.fast_gate || ap.has_flag("--base-fast-gate");
    cfg.fast_gate_mult           = scli.fast_gate_mult;
    cfg.cand_fast_gate_mult      = static_cast<float>(ap.get_double("--cand-fast-gate-mult", -1.0));
    cfg.base_fast_gate_mult      = static_cast<float>(ap.get_double("--base-fast-gate-mult", -1.0));
    cfg.cand_fast_move_order     = scli.fast_move_order || ap.has_flag("--cand-fast-mo");
    cfg.base_fast_move_order     = scli.fast_move_order || ap.has_flag("--base-fast-mo");
    const bool cand_en_lmr       = scli.raw_enable_lmr || ap.has_flag("--cand-mid-lmr") || ap.has_flag("--cand-enable-lmr");
    const bool base_en_lmr       = scli.raw_enable_lmr || ap.has_flag("--base-mid-lmr") || ap.has_flag("--base-enable-lmr");
    cfg.cand_midgame_lmr_v2      = scli.midgame_lmr_v2 || ap.has_flag("--cand-mid-lmr");
    cfg.base_midgame_lmr_v2      = scli.midgame_lmr_v2 || ap.has_flag("--base-mid-lmr");
    cfg.cand_endgame_ladder      = scli.endgame_ladder || ap.has_flag("--cand-eg-ladder");
    cfg.base_endgame_ladder      = scli.endgame_ladder || ap.has_flag("--base-eg-ladder");
    cfg.cand_eg_wld_first        = scli.eg_wld_first || ap.has_flag("--cand-eg-wld-first");
    cfg.base_eg_wld_first        = scli.eg_wld_first || ap.has_flag("--base-eg-wld-first");
    cfg.cand_cut_asym_mpc        = scli.cut_asym_mpc || ap.has_flag("--cand-cut-asym-mpc");
    cfg.base_cut_asym_mpc        = scli.cut_asym_mpc || ap.has_flag("--base-cut-asym-mpc");
    cfg.cut_mpc_t_delta          = scli.cut_mpc_t_delta;
    cfg.cand_mid_iir             = scli.mid_iir || ap.has_flag("--cand-mid-iir");
    cfg.base_mid_iir             = scli.mid_iir || ap.has_flag("--base-mid-iir");
    cfg.iir_min_depth            = scli.iir_min_depth;
    cfg.cand_mid_multicut        = scli.mid_multicut || ap.has_flag("--cand-mid-multicut");
    cfg.base_mid_multicut        = scli.mid_multicut || ap.has_flag("--base-mid-multicut");
    cfg.multicut_m               = scli.multicut_m;
    cfg.multicut_c               = scli.multicut_c;
    cfg.cand_disable_lmr         = (scli.raw_no_lmr || ap.has_flag("--cand-no-lmr")) ? true : !cand_en_lmr;
    cfg.base_disable_lmr         = (scli.raw_no_lmr || ap.has_flag("--base-no-lmr")) ? true : !base_en_lmr;
    cfg.cand_mpc_no_recursive    = scli.mpc_no_recursive || ap.has_flag("--cand-mpc-no-rec");
    cfg.base_mpc_no_recursive    = scli.mpc_no_recursive || ap.has_flag("--base-mpc-no-rec");
    cfg.cand_mid_mpc_recursive   = scli.mid_mpc_recursive || ap.has_flag("--cand-mid-mpc-rec");
    cfg.base_mid_mpc_recursive   = scli.mid_mpc_recursive || ap.has_flag("--base-mid-mpc-rec");
    cfg.d1_skip_moves_empties    = scli.d1_skip_moves_empties;
    cfg.d2_tt_probe              = scli.d2_tt_probe;
    cfg.static_mpc_d2_t_offset   = scli.static_mpc_d2_t_offset;
    cfg.mid_mpc_d3               = scli.mid_mpc_d3;
    cfg.mo_1ply_top_k            = scli.mo_1ply_top_k;
    cfg.etc_min_depth            = scli.etc_min_depth;
    cfg.cand_use_corr_hist       = scli.use_corr_hist || ap.has_flag("--cand-corr-hist");
    cfg.base_use_corr_hist       = scli.use_corr_hist || ap.has_flag("--base-corr-hist");
    cfg.corr_hist_scale          = scli.corr_hist_scale;
    cfg.cand_mpc_tt_store        = scli.mpc_tt_store || ap.has_flag("--cand-mpc-tt-store");
    cfg.base_mpc_tt_store        = scli.mpc_tt_store || ap.has_flag("--base-mpc-tt-store");
    cfg.cand_use_ua_mpc          = scli.use_ua_mpc || ap.has_flag("--cand-ua-mpc");
    cfg.base_use_ua_mpc          = scli.use_ua_mpc || ap.has_flag("--base-ua-mpc");
    cfg.ua_mpc_strength          = scli.ua_mpc_strength;
    cfg.cand_mo_eval             = cand_mo;
    cfg.base_mo_eval             = base_mo;
    cfg.cand_mid_mo_eval         = cand_mid_mo;
    cfg.base_mid_mo_eval         = base_mid_mo;
    cfg.num_threads              = std::max(1, ap.get_int("--threads", 4));
    cfg.tt_mb               = static_cast<size_t>(std::max(1, ap.get_int("--tt-mb", 32)));
    cfg.smp                 = ap.has_flag("--smp");
    cfg.mpc_enabled         = (cand_mpc_ptr != nullptr || base_mpc_ptr != nullptr);
    cfg.mpc_t_base          = scli.mpc_t_base;
    const std::string shared_params_p = ap.get_str("--params-file", "");
    cfg.cand_params_file    = ap.get_str("--cand-params-file", shared_params_p);
    cfg.base_params_file    = ap.get_str("--base-params-file", shared_params_p);
    if (!cfg.cand_params_file.empty()) {
        p2c::search::SearchConfig probe{};
        if (!p2c::search::load_search_params_file(cfg.cand_params_file, probe)) {
            std::fprintf(stderr, "Error: failed to load --cand-params-file '%s'\n", cfg.cand_params_file.c_str());
            return 1;
        }
    }
    if (!cfg.base_params_file.empty()) {
        p2c::search::SearchConfig probe{};
        if (!p2c::search::load_search_params_file(cfg.base_params_file, probe)) {
            std::fprintf(stderr, "Error: failed to load --base-params-file '%s'\n", cfg.base_params_file.c_str());
            return 1;
        }
    }
    cfg.sprt.elo0           = ap.get_double("--elo0", 0.0);
    cfg.sprt.elo1           = ap.get_double("--elo1", 15.0);
    cfg.sprt.max_games      = ap.get_int("--max-games", 600);

    bool ok2 = false;
    bool ok = dispatch_eval(mk_cand, cand_w, [&](const auto& c_ev) {
        ok2 = dispatch_eval(mk_base, base_w, [&](const auto& b_ev) {
            const auto res = p2c::arena::run_xot_arena(c_ev, cand_mpc_ptr, b_ev, base_mpc_ptr, openings, cfg);
            std::printf("%s (%.2fs, %llu nodes)\n",
                        res.sprt.format_summary().c_str(), res.elapsed_sec,
                        static_cast<unsigned long long>(res.total_nodes));
            const double c_avgd = (res.cand_stats.moves > 0)
                ? (static_cast<double>(res.cand_stats.depth_sum) / static_cast<double>(res.cand_stats.moves))
                : 0.0;
            const double b_avgd = (res.base_stats.moves > 0)
                ? (static_cast<double>(res.base_stats.depth_sum) / static_cast<double>(res.base_stats.moves))
                : 0.0;
            const double c_knps = (res.cand_stats.sec > 1e-6)
                ? (static_cast<double>(res.cand_stats.nodes) / (res.cand_stats.sec * 1000.0))
                : 0.0;
            const double b_knps = (res.base_stats.sec > 1e-6)
                ? (static_cast<double>(res.base_stats.nodes) / (res.base_stats.sec * 1000.0))
                : 0.0;
            std::printf("SideStats[Cand: nodes=%llu (%.1fkNPS, avg_d=%.2f, %.2fs) vs Base: nodes=%llu (%.1fkNPS, avg_d=%.2f, %.2fs)]\n",
                        static_cast<unsigned long long>(res.cand_stats.nodes), c_knps, c_avgd, res.cand_stats.sec,
                        static_cast<unsigned long long>(res.base_stats.nodes), b_knps, b_avgd, res.base_stats.sec);
        }, base_pwl_p, base_fg_p);
    }, cand_pwl_p, cand_fg_p);
    return (ok && ok2) ? 0 : 1;
}

inline int cmd_bench_edax(const ArgParser& ap) {
    ModelKind mk = ModelKind::CandB8;
    if (!parse_model_kind(ap.get_str("--model", "cand_b8"), mk)) return 1;
    const std::string weights = ap.get_str("--weights", "");
    const std::string xot_p   = ap.get_str("--xot", "data/xot_openings.txt");
    const std::string mpc_p   = ap.get_str("--mpc-csv", "");
    const std::string pwl_p   = ap.get_str("--pwl-csv", "");
    const std::string fg_p    = ap.get_str("--fg-csv", "");
    const std::string mo_p     = ap.get_str("--eg-mo", "");
    const std::string mid_mo_p = ap.get_str("--mid-mo", "");

    bool mo_ok = true, mid_mo_ok = true;
    auto mo_eval     = load_eg_mo_file(mo_p, mo_ok);
    auto mid_mo_eval = load_mid_mo_file(mid_mo_p, mid_mo_ok);
    if (!mo_ok || !mid_mo_ok) return 1;

    auto openings = p2c::arena::load_xot_openings(xot_p);
    if (openings.empty()) openings = p2c::arena::generate_xot_openings(300);

    p2c::search::MpcTable mpc;
    const p2c::search::MpcTable* mpc_ptr = nullptr;
    const double eg_mpc_c0 = ap.get_double("--eg-mpc-c0", 0.0);
    if (!mpc_p.empty()) {
        if (!p2c::train::load_calibrated_mpc(mpc_p, mpc)) {
            std::fprintf(stderr, "Error: failed to load --mpc-csv '%s'\n", mpc_p.c_str());
            return 1;
        }
        if (eg_mpc_c0 > 0.0) {
            mpc.override_param_eg_c0(static_cast<float>(eg_mpc_c0), 1.0f);
        }
        mpc_ptr = &mpc;
    }

    p2c::arena::EdaxBenchConfig cfg{};
    cfg.edax_bin            = ap.get_str("--edax-bin", "/home/ubuntu/edax-reversi/bin/lEdax-armv8.2-a");
    cfg.eval_file           = ap.get_str("--edax-eval", "");
    cfg.edax_level          = ap.get_int("--edax-level", 1);
    cfg.num_pairs           = ap.get_int("--pairs", 100);
    cfg.engine_depth        = ap.get_int("--depth", 4);
    cfg.engine_time_ms      = ap.get_int("--time-ms", 0);
    cfg.engine_game_time_ms = ap.get_int("--game-time-ms", 0);
    cfg.edax_move_time_ms   = ap.get_int("--edax-move-time-ms", 0);
    cfg.edax_game_time_ms   = ap.get_int("--edax-game-time-ms", 0);
    const int equal_game_ms = ap.get_int("--equal-game-time-ms", 0);
    const int equal_move_ms = ap.get_int("--equal-move-time-ms", 0);
    if (equal_game_ms > 0) {
        cfg.engine_game_time_ms = equal_game_ms;
        cfg.edax_game_time_ms   = equal_game_ms;
        cfg.edax_level          = 60;
        cfg.engine_depth        = 60;
        cfg.engine_time_ms      = 0;
        cfg.edax_move_time_ms   = 0;
    } else if (equal_move_ms > 0) {
        cfg.engine_time_ms      = equal_move_ms;
        cfg.edax_move_time_ms   = equal_move_ms;
        cfg.edax_level          = 60;
        cfg.engine_depth        = 60;
        cfg.engine_game_time_ms = 0;
        cfg.edax_game_time_ms   = 0;
    }
    const auto scli = parse_common_search_cli(ap, false);
    cfg.endgame_empties        = scli.endgame_empties;
    cfg.endgame_wld_empties    = scli.endgame_wld_empties;
    cfg.endgame_mpc_empties    = scli.endgame_mpc_empties;
    cfg.endgame_mpc_t          = scli.endgame_mpc_t;
    cfg.endgame_mpc_leaf_exact = scli.endgame_mpc_leaf_exact;
    cfg.num_threads            = std::max(1, ap.get_int("--threads", 4));
    cfg.tt_mb               = static_cast<size_t>(std::max(1, ap.get_int("--tt-mb", 32)));
    cfg.mpc_enabled         = (mpc_ptr != nullptr);
    cfg.mpc_t_base          = scli.mpc_t_base;
    cfg.multi_stage_mpc     = scli.multi_stage_mpc;
    cfg.static_mpc          = scli.static_mpc;
    cfg.fast_gate           = scli.fast_gate;
    cfg.fast_gate_mult      = scli.fast_gate_mult;
    cfg.fast_move_order     = scli.fast_move_order;
    cfg.midgame_lmr_v2      = scli.midgame_lmr_v2;
    cfg.endgame_ladder      = scli.endgame_ladder;
    cfg.eg_wld_first        = scli.eg_wld_first;
    cfg.cut_asym_mpc        = scli.cut_asym_mpc;
    cfg.cut_mpc_t_delta     = scli.cut_mpc_t_delta;
    cfg.mid_iir             = scli.mid_iir;
    cfg.iir_min_depth       = scli.iir_min_depth;
    cfg.mid_multicut        = scli.mid_multicut;
    cfg.multicut_m          = scli.multicut_m;
    cfg.multicut_c          = scli.multicut_c;
    cfg.disable_lmr         = scli.disable_lmr;
    cfg.mpc_no_recursive       = scli.mpc_no_recursive;
    cfg.mid_mpc_recursive      = scli.mid_mpc_recursive;
    cfg.d1_skip_moves_empties  = scli.d1_skip_moves_empties;
    cfg.d2_tt_probe            = scli.d2_tt_probe;
    cfg.static_mpc_d2_t_offset = scli.static_mpc_d2_t_offset;
    cfg.mid_mpc_d3             = scli.mid_mpc_d3;
    cfg.mo_1ply_top_k          = scli.mo_1ply_top_k;
    cfg.etc_min_depth          = scli.etc_min_depth;
    cfg.use_corr_hist          = scli.use_corr_hist;
    cfg.corr_hist_scale        = scli.corr_hist_scale;
    cfg.use_ua_mpc             = scli.use_ua_mpc;
    cfg.ua_mpc_strength        = scli.ua_mpc_strength;
    cfg.use_ua_mpc             = scli.use_ua_mpc;
    cfg.ua_mpc_strength        = scli.ua_mpc_strength;
    cfg.edax_restart_per_game  = ap.has_flag("--edax-restart-per-game");
    cfg.forfeit_on_time        = ap.has_flag("--forfeit-on-time");
    cfg.mo_eval                = mo_eval;
    cfg.mid_mo_eval            = mid_mo_eval;
    cfg.params_file         = ap.get_str("--params-file", "");
    if (!cfg.params_file.empty()) {
        p2c::search::SearchConfig probe{};
        if (!p2c::search::load_search_params_file(cfg.params_file, probe)) {
            std::fprintf(stderr, "Error: failed to load --params-file '%s'\n", cfg.params_file.c_str());
            return 1;
        }
    }
    cfg.log_csv             = ap.get_str("--log", "");
    cfg.trace_csv           = ap.get_str("--trace-csv", "");
    cfg.gen_id              = static_cast<uint32_t>(ap.get_int("--gen", 0));
    cfg.model_name          = model_kind_name(mk);

    if (!p2c::arena::EdaxProcess::is_available(cfg.edax_bin)) {
        std::fprintf(stderr, "Error: Edax binary not executable at '%s'\n", cfg.edax_bin.c_str());
        return 1;
    }
    if (cfg.edax_game_time_ms > 0 && cfg.edax_game_time_ms < 2500) {
        std::fprintf(stderr,
            "Warning: Edax 4.7 enforces minimal_needed_time=100ms/move (~1.5s/game floor); "
            "equal-game-time-ms=%d will give Edax extra time. Use >=3000ms for strict 1:1 clock parity.\n",
            cfg.edax_game_time_ms);
    }
    if (cfg.edax_move_time_ms > 0 && cfg.edax_move_time_ms < 1000) {
        std::fprintf(stderr,
            "Warning: Edax 4.7 clamps per-move time (-t) to a minimum of 1000ms (1s); "
            "edax-move-time-ms=%d will be clamped to 1000ms.\n",
            cfg.edax_move_time_ms);
    }

    bool bench_ok = false;
    bool ok = dispatch_eval(mk, weights, [&](const auto& ev) {
        const auto res = p2c::arena::run_edax_benchmark(ev, mpc_ptr, openings, cfg);
        bench_ok = res.available;
        std::printf("EdaxBench[-l %d, book=off]: Games=%d W=%d D=%d L=%d | WR=%.2f%% AvgDiff=%+.2f Elo=%.1f +/-%.1f (%.2fs)\n",
                    cfg.edax_level, res.games, res.wins, res.draws, res.losses,
                    res.win_rate * 100.0, res.avg_disc_diff, res.elo, res.elo_ci95, res.elapsed_sec);
        const double p2c_spg  = (res.games > 0) ? (res.p2c_total_sec / static_cast<double>(res.games)) : 0.0;
        const double edax_spg = (res.games > 0) ? (res.edax_total_sec / static_cast<double>(res.games)) : 0.0;
        const double p2c_mpm  = (res.p2c_moves > 0) ? (res.p2c_total_sec * 1000.0 / static_cast<double>(res.p2c_moves)) : 0.0;
        const double edax_mpm = (res.edax_moves > 0) ? (res.edax_total_sec * 1000.0 / static_cast<double>(res.edax_moves)) : 0.0;
        std::printf("Time[P2C=%.2fs/g (%.0fms/m, avg_d=%.1f) vs Edax=%.2fs/g (%.0fms/m)]\n",
                    p2c_spg, p2c_mpm, res.p2c_avg_depth, edax_spg, edax_mpm);
        const int g1_n = res.g1_wins + res.g1_draws + res.g1_losses;
        const int g2_n = res.g2_wins + res.g2_draws + res.g2_losses;
        const double g1_wr = (g1_n > 0) ? (100.0 * (res.g1_wins + 0.5 * res.g1_draws) / g1_n) : 0.0;
        const double g2_wr = (g2_n > 0) ? (100.0 * (res.g2_wins + 0.5 * res.g2_draws) / g2_n) : 0.0;
        const double ex_pct = (res.games > 0) ? (100.0 * res.exact_games / res.games) : 0.0;
        std::printf("Audit[Game1(B): %d-%d-%d (%.2f%%) | Game2(W): %d-%d-%d (%.2f%%) | ExactReach=%.1f%% (avg_emp=%.1f) | restart=%d]\n",
                    res.g1_wins, res.g1_draws, res.g1_losses, g1_wr,
                    res.g2_wins, res.g2_draws, res.g2_losses, g2_wr,
                    ex_pct, res.exact_avg_empties, cfg.edax_restart_per_game ? 1 : 0);
        if (res.protocol_errors > 0) {
            std::fprintf(stderr, "Warning: EdaxBench protocol_errors=%d\n", res.protocol_errors);
        }
    }, pwl_p, fg_p);
    return (ok && bench_ok) ? 0 : 1;
}

inline int cmd_bench_ffo(const ArgParser& ap) {
    ModelKind mk = ModelKind::CandAAuto;
    if (!parse_model_kind(ap.get_str("--model", "cand_a_auto"), mk)) return 1;
    const std::string weights = ap.get_str("--weights", "");
    const std::string ffo_p   = ap.get_str("--ffo", "data/ffo40_59.pos");
    const std::string mpc_p   = ap.get_str("--mpc-csv", "");
    const std::string pwl_p   = ap.get_str("--pwl-csv", "");
    const std::string fg_p    = ap.get_str("--fg-csv", "");
    const std::string mo_p     = ap.get_str("--eg-mo", "");
    const std::string mid_mo_p = ap.get_str("--mid-mo", "");
    const std::string params_p = ap.get_str("--params-file", "");
    const std::string jitter_ring_p = ap.get_str("--jitter-ring", "");
    const int jitter_samples        = std::max(1, ap.get_int("--jitter-samples", 2048));
    if (!params_p.empty()) {
        p2c::search::SearchConfig probe{};
        if (!p2c::search::load_search_params_file(params_p, probe)) {
            std::fprintf(stderr, "Error: failed to load --params-file '%s'\n", params_p.c_str());
            return 1;
        }
    }
    const auto scli = parse_common_search_cli(ap, false, 0);
    const int limit             = std::max(1, ap.get_int("--limit", 20));
    const int eval_depth        = ap.get_int("--eval-depth", 10);
    const int threads           = std::max(1, ap.get_int("--threads", 4));
    const size_t tt_mb          = static_cast<size_t>(std::max(1, ap.get_int("--tt-mb", 256)));
    const bool run_exact        = ap.has_flag("--exact");
    const bool use_local_tt     = !ap.has_flag("--no-local-tt");

    bool mo_ok = true, mid_mo_ok = true;
    auto mo_eval     = load_eg_mo_file(mo_p, mo_ok);
    auto mid_mo_eval = load_mid_mo_file(mid_mo_p, mid_mo_ok);
    if (!mo_ok || !mid_mo_ok) return 1;

    struct FfoItem {
        int id;
        std::string board64;
        char side;
        int expected_score;
        std::string expected_move;
    };
    std::vector<FfoItem> items;
    {
        std::ifstream ifs(ffo_p);
        if (!ifs) {
            std::fprintf(stderr, "Error: failed to open FFO file '%s'\n", ffo_p.c_str());
            return 1;
        }
        std::string line;
        while (std::getline(ifs, line)) {
            if (line.empty() || line[0] == '#') continue;
            std::istringstream iss(line);
            FfoItem it{};
            if (iss >> it.id >> it.board64 >> it.side >> it.expected_score >> it.expected_move) {
                items.push_back(std::move(it));
            }
        }
    }
    if (items.empty()) return 1;
    const size_t count = std::min<size_t>(static_cast<size_t>(limit), items.size());

    p2c::search::MpcTable mpc;
    const p2c::search::MpcTable* mpc_ptr = nullptr;
    const double eg_mpc_c0 = ap.get_double("--eg-mpc-c0", 0.0);
    if (!mpc_p.empty()) {
        if (!p2c::train::load_calibrated_mpc(mpc_p, mpc)) {
            std::fprintf(stderr, "Error: failed to load --mpc-csv '%s'\n", mpc_p.c_str());
            return 1;
        }
        if (eg_mpc_c0 > 0.0) {
            mpc.override_param_eg_c0(static_cast<float>(eg_mpc_c0), 1.0f);
        }
        mpc_ptr = &mpc;
    }

    int match_top1 = 0;
    int exact_pass = 0;
    double mae_sum = 0.0;
    uint64_t eval_nodes = 0, exact_nodes = 0;
    double eval_ms = 0.0, exact_ms = 0.0;

    std::vector<p2c::train::detail::EvalJitterPos> jitter_pos;
    if (!jitter_ring_p.empty()) {
        p2c::train::MmapRingBufferV2 jring;
        if (!jring.open(jitter_ring_p, 0ULL, false, true) || jring.size() == 0) {
            std::fprintf(stderr, "Error: failed to open --jitter-ring '%s'\n", jitter_ring_p.c_str());
            return 1;
        }
        const uint64_t jn = jring.size();
        const size_t buckets = std::min<size_t>(static_cast<size_t>(jn), static_cast<size_t>(jitter_samples));
        jitter_pos.reserve(buckets);
        for (size_t b = 0; b < buckets; ++b) {
            const uint64_t i0 = (static_cast<uint64_t>(b) * jn) / static_cast<uint64_t>(buckets);
            const uint64_t i1 = (static_cast<uint64_t>(b + 1u) * jn) / static_cast<uint64_t>(buckets);
            for (uint64_t i = i0; i < i1; ++i) {
                const p2c::train::Sample32& s = jring.at_logical(i);
                if ((s.flags & p2c::S32_OFFPOLICY_TRUNC) != 0u) continue;
                const int ply = static_cast<int>(s.ply);
                if (ply < 12 || ply > 41) continue;
                if (p2c::bb::get_moves(s.P, s.O) == 0ULL) continue;
                jitter_pos.push_back(p2c::train::detail::EvalJitterPos{s.P, s.O, ply});
                break;
            }
        }
        jring.close();
    }
    p2c::train::detail::EvalJitterStats jitter_stats{};

    bool ok = dispatch_eval(mk, weights, [&](const auto& ev) {
        using EvalT = std::decay_t<decltype(ev)>;
        p2c::search::TranspositionTable tt(tt_mb);
        p2c::search::SearchEngine<EvalT> engine(tt, mpc_ptr, ev);
        engine.set_endgame_mo(mo_eval);
        engine.set_midgame_mo(mid_mo_eval);

        std::printf("=== Trained-Eval FFO Benchmark (%zu problems, eval_d=%d, mpc=%s, T=%d, exact=%d, eg_mo=%s, local_tt=%d) ===\n",
                    count, eval_depth, mpc_ptr ? "ON" : "OFF", threads, run_exact ? 1 : 0,
                    mo_eval ? "ON" : "OFF", use_local_tt ? 1 : 0);
        std::printf("  ID   Emp   Ply  Eval(d)   Exp   Move/Exp   Exact   ExactNodes\n");

        for (size_t i = 0; i < count; ++i) {
            const auto& it = items[i];
            const p2c::Board b = p2c::board_from_string(it.board64, it.side);
            const int emp = b.empties();
            const int ply = 60 - emp;

            tt.clear();
            engine.clear_aux_tt();
            p2c::search::SearchConfig sc{};
            sc.max_depth              = eval_depth;
            sc.endgame_exact_empties  = scli.endgame_empties;
            sc.endgame_wld_empties    = scli.endgame_wld_empties;
            sc.endgame_mpc_empties    = scli.endgame_mpc_empties;
            sc.endgame_mpc_t          = scli.endgame_mpc_t;
            sc.endgame_mpc_leaf_exact = scli.endgame_mpc_leaf_exact;
            sc.num_threads            = threads;
            sc.mpc_enabled            = (mpc_ptr != nullptr);
            sc.mpc_t_base             = scli.mpc_t_base;
            sc.multi_stage_mpc        = scli.multi_stage_mpc;
            sc.static_mpc             = scli.static_mpc;
            sc.fast_gate              = scli.fast_gate;
            sc.fast_gate_mult         = scli.fast_gate_mult;
            sc.fast_move_order        = scli.fast_move_order;
            sc.midgame_lmr_v2         = scli.midgame_lmr_v2;
            sc.endgame_ladder         = scli.endgame_ladder;
            sc.eg_wld_first           = scli.eg_wld_first;
            sc.cut_asym_mpc           = scli.cut_asym_mpc;
            sc.cut_mpc_t_delta        = scli.cut_mpc_t_delta;
            sc.mid_iir                = scli.mid_iir;
            sc.iir_min_depth          = scli.iir_min_depth;
            sc.mid_multicut           = scli.mid_multicut;
            sc.multicut_m             = scli.multicut_m;
            sc.multicut_c             = scli.multicut_c;
            sc.disable_lmr            = scli.disable_lmr;
            sc.mpc_no_recursive       = scli.mpc_no_recursive;
            sc.mid_mpc_recursive      = scli.mid_mpc_recursive;
            sc.d1_skip_moves_empties  = scli.d1_skip_moves_empties;
            sc.d2_tt_probe            = scli.d2_tt_probe;
            sc.static_mpc_d2_t_offset = scli.static_mpc_d2_t_offset;
            sc.mid_mpc_d3             = scli.mid_mpc_d3;
            sc.mo_1ply_top_k          = scli.mo_1ply_top_k;
            sc.etc_min_depth          = scli.etc_min_depth;
            sc.use_local_tt           = use_local_tt;
            sc.use_corr_hist          = scli.use_corr_hist;
            sc.corr_hist_scale        = scli.corr_hist_scale;
            sc.mpc_tt_store           = scli.mpc_tt_store;
            sc.use_ua_mpc             = scli.use_ua_mpc;
            sc.ua_mpc_strength        = scli.ua_mpc_strength;
            if (!params_p.empty()) {
                (void)p2c::search::load_search_params_file(params_p, sc);
            }
            const auto t0 = std::chrono::steady_clock::now();
            const auto er = engine.search(b.P, b.O, ply, sc);
            const auto t1 = std::chrono::steady_clock::now();
            eval_ms    += std::chrono::duration<double, std::milli>(t1 - t0).count();
            eval_nodes += er.nodes;

            const double est_discs = static_cast<double>(er.score) / static_cast<double>(p2c::SCORE_UNIT);
            mae_sum += std::abs(est_discs - static_cast<double>(it.expected_score));
            const std::string mv_str = p2c::move_to_string(er.best_move);
            std::string exp_lower = it.expected_move;
            for (char& c : exp_lower) {
                if (c >= 'A' && c <= 'Z') c = static_cast<char>(c - 'A' + 'a');
            }
            if (mv_str == exp_lower) ++match_top1;

            int ex_sc = 0;
            uint64_t ex_n = 0;
            if (run_exact) {
                tt.clear();
                int ex_mv = p2c::MOVE_NONE;
                const auto e0 = std::chrono::steady_clock::now();
                ex_sc = p2c::search::solve_endgame_nws_smp(
                    b.P, b.O, tt, 1, threads, ex_mv, ex_n, 0, mo_eval.get(), use_local_tt
                );
                const auto e1 = std::chrono::steady_clock::now();
                exact_ms    += std::chrono::duration<double, std::milli>(e1 - e0).count();
                exact_nodes += ex_n;
                if (ex_sc == it.expected_score) ++exact_pass;
            }
            if (run_exact) {
                std::printf("  #%-2d   %2d   %2d   %+6.2f  %+4d   %-4s/%-4s  %+4d  %11llu\n",
                            it.id, emp, ply, est_discs, it.expected_score,
                            mv_str.c_str(), it.expected_move.c_str(),
                            ex_sc, static_cast<unsigned long long>(ex_n));
            } else {
                std::printf("  #%-2d   %2d   %2d   %+6.2f  %+4d   %-4s/%-4s   --         --\n",
                            it.id, emp, ply, est_discs, it.expected_score,
                            mv_str.c_str(), it.expected_move.c_str());
            }
            std::fflush(stdout);
        }
        if (!jitter_ring_p.empty()) {
            jitter_stats = p2c::train::detail::compute_eval_jitter_1ply(ev, jitter_pos);
        }
    }, pwl_p, fg_p);
    if (!ok) return 1;
    std::printf("--------------------------------------------------------------------\n");
    std::printf("Eval Summary: MAE=%.2f discs | Top1_Move=%d/%zu | EvalNodes=%llu (%.2fs)\n",
                mae_sum / static_cast<double>(count), match_top1, count,
                static_cast<unsigned long long>(eval_nodes), eval_ms / 1000.0);
    if (run_exact) {
        const double mnps = (exact_ms > 0.0) ? (static_cast<double>(exact_nodes) / (exact_ms * 1000.0)) : 0.0;
        std::printf("Exact Summary: PASS=%d/%zu | ExactNodes=%llu (%.2fs, %.2f MNPS)\n",
                    exact_pass, count, static_cast<unsigned long long>(exact_nodes),
                    exact_ms / 1000.0, mnps);
    }
    if (!jitter_ring_p.empty()) {
        const std::string jlabel = weights.empty() ? ap.get_str("--model", "cand_a_auto") : weights;
        std::printf("EvalJitter[%s]: n=%llu all=%.4f eg19_26=%.4f (n_eg=%llu) discs\n",
                    jlabel.c_str(),
                    static_cast<unsigned long long>(jitter_stats.count_all),
                    jitter_stats.mean_all,
                    jitter_stats.mean_eg19_26,
                    static_cast<unsigned long long>(jitter_stats.count_eg));
    }
    if (run_exact && exact_pass != static_cast<int>(count)) return 2;
    return 0;
}

template <typename EvalT>
inline EvalT make_evolve_eval(const std::shared_ptr<typename EvalT::Weights>& w, bool eval_nonlin) {
    if constexpr (std::is_same_v<EvalT, p2c::eval::FusedNTupleEval>) {
        return EvalT(w, eval_nonlin);
    } else {
        (void)eval_nonlin;
        return EvalT(w);
    }
}

template <typename EvalT>
inline EvalT load_evolve_eval(const std::string& p2z_path, bool default_nonlin,
                              bool auto_from_file, bool& loaded_ok) {
    auto w = std::make_shared<typename EvalT::Weights>();
    bool use_nl = default_nonlin;
    loaded_ok = false;
    if (!p2z_path.empty() && fs::exists(p2z_path)) {
        if constexpr (std::is_same_v<EvalT, p2c::eval::FusedNTupleEval>) {
            bool file_nl = default_nonlin;
            loaded_ok = w->load_p2z(p2z_path, &file_nl);
            if (loaded_ok && auto_from_file) use_nl = file_nl;
        } else {
            loaded_ok = w->load_p2z(p2z_path);
        }
    }
    return make_evolve_eval<EvalT>(w, use_nl);
}

inline std::vector<std::string> scan_pool_files(const std::string& pool_dir) {
    std::vector<std::string> files;
    if (!fs::exists(pool_dir) || !fs::is_directory(pool_dir)) return files;
    for (const auto& entry : fs::directory_iterator(pool_dir)) {
        if (!entry.is_regular_file()) continue;
        const std::string fn = entry.path().filename().string();
        if (fn.rfind("pool_gen_", 0) == 0 && entry.path().extension() == ".p2z") {
            files.push_back(entry.path().string());
        }
    }
    std::sort(files.begin(), files.end());
    return files;
}

inline void prune_pool_files(const std::string& pool_dir, size_t max_keep = 6) {
    auto files = scan_pool_files(pool_dir);
    while (files.size() > max_keep) {
        std::error_code ec;
        fs::remove(files.front(), ec);
        files.erase(files.begin());
    }
}

template <typename TrainerT, typename EvalT, typename SaveFpFn, typename LoadFpFn, typename GateFn, typename ExportP2zFn>
inline int run_evolve_loop(const ArgParser& ap, TrainerT& tr,
                           SaveFpFn&& save_fp, LoadFpFn&& load_fp, GateFn&& gate_fn, ExportP2zFn&& export_p2z,
                           const std::string& model_name, bool eval_nonlin = true,
                           bool auto_phase2_nonlin = false, uint64_t init_seed = 0xE7017E00ULL) {
    const std::string workdir        = ap.get_str("--workdir", "runs/evolve");
    const int         max_gens       = ap.get_int("--max-gens", 5);
    const double      max_seconds    = ap.get_double("--max-seconds", 0.0);
    const int         games_gen      = ap.get_int("--games-per-gen", 1000);
    const int         train_st       = ap.get_int("--train-steps", 400);
    const int         batch_sz       = std::max(1, ap.get_int("--batch", 1024));
    const int         sprt_games     = ap.get_int("--sprt-games", 600);
    const int         nthreads       = std::max(1, ap.get_int("--threads", 4));
    const uint64_t    ring_cap       = ap.get_u64("--ring-cap", 2000000ULL);
    const uint64_t    train_window   = ap.get_u64("--train-window", 0ULL);
    const double      recent_ratio   = std::clamp(ap.get_double("--recent-ratio", 0.50), 0.0, 1.0);
    const float       mpc_t_base     = static_cast<float>(ap.get_double("--mpc-t-base", 1.55));
    const int         p3_endgame     = ap.get_int("--p3-endgame", 14);
    const int         p4_gen         = ap.get_int("--p4-gen", 40);
    const int         p4_depth       = ap.get_int("--p4-depth", 10);
    const int         p4_endgame     = ap.get_int("--p4-endgame", 16);
    const float       p3_lambda      = static_cast<float>(ap.get_double("--p3-lambda", 0.45));
    const float       p4_lambda      = static_cast<float>(ap.get_double("--p4-lambda", 0.50));
    const double      p4_lr_mult     = ap.get_double("--p4-lr-mult", 0.10);
    const int         start_phase    = ap.get_int("--start-phase", -1);
    const int         init_gen       = std::max(0, ap.get_int("--init-gen", 0));
    const std::string init_fp        = ap.get_str("--init-fp", "");
    const std::string init_mpc       = ap.get_str("--init-mpc", "");
    const int         edax_int       = std::max(1, ap.get_int("--edax-interval", 1));
    const int         mpc_int        = std::max(1, ap.get_int("--mpc-interval", 1));
    const std::string gate_str       = ap.get_str("--gate-mode", "nonreg");
    const double      nonreg_elo     = ap.get_double("--nonreg-min-elo", 5.0);
    const float       sp_eps         = static_cast<float>(ap.get_double("--eps", ap.get_double("--midgame-eps", 0.0)));
    const int         open_min       = ap.get_int("--opening-min", 8);
    const int         open_max       = ap.get_int("--opening-max", 8);
    const bool        ts_enabled     = ap.has_flag("--treestrap");
    const int         ts_min_d       = ap.get_int("--treestrap-min-depth", 4);
    const int         ts_max_game    = ap.get_int("--treestrap-max-game", 50);
    const float       ts_weight      = static_cast<float>(ap.get_double("--treestrap-weight", 0.25));
    const std::string xot_p          = ap.get_str("--xot", "data/xot_openings.txt");
    const std::string edax_bin       = ap.get_str("--edax-bin", "");
    const int         edax_pairs     = ap.get_int("--edax-pairs", 100);
    const int         edax_start_lvl = std::max(1, ap.get_int("--edax-start-level", 1));
    const int         edax_depth     = ap.get_int("--edax-depth", 0);
    const int         edax_endgame   = ap.get_int("--edax-endgame", 0);
    const double      base_lr        = ap.get_double("--lr", 0.5);
    const float       ply_smooth     = static_cast<float>(ap.get_double("--smooth", 0.0));
    const std::string loss_str       = ap.get_str("--loss", "huber");
    p2c::train::LossMode loss_mode   = p2c::train::LossMode::Huber;
    if (!parse_loss_mode(loss_str, loss_mode)) {
        std::fprintf(stderr, "Error: unknown --loss '%s' (expected 'huber' or 'calrank')\n", loss_str.c_str());
        return 1;
    }
    const float       wdl_weight     = static_cast<float>(ap.get_double("--wdl-weight", 0.50));
    const float       hub_cal_w      = static_cast<float>(ap.get_double("--huber-cal-weight", 0.20));
    const float       wdl_tau        = static_cast<float>(ap.get_double("--wdl-tau", 8.0));
    const bool        sigma_weight   = ap.has_flag("--sigma-weight");
    const float       count_damp_n0  = static_cast<float>(ap.get_double("--count-damp-n0", 0.0));
    const float       ema_decay      = static_cast<float>(ap.get_double("--ema-decay", 0.0));
    const bool        use_cosine_lr  = ap.has_flag("--cosine-lr");
    const double      lr_min_ratio   = std::clamp(ap.get_double("--lr-min-ratio", 0.10), 0.0, 1.0);

    // Phase B DCR options (--dcr)
    const bool        dcr_mode       = ap.has_flag("--dcr");
    const int         d_fast         = ap.get_int("--d-fast", 5);
    const int         d_deep         = ap.get_int("--d-deep", 8);
    const bool        d_deep_mpc     = ap.has_flag("--d-deep-mpc");
    const float       d_deep_mpc_t   = static_cast<float>(ap.get_double("--d-deep-mpc-t", 2.4));
    const float       p_deep         = static_cast<float>(ap.get_double("--p-deep", 0.25));
    const int         eg_anchor      = ap.get_int("--eg-anchor", 18);
    const float       td_lambda      = static_cast<float>(ap.get_double("--td-lambda", 0.75));
    const float       fork_prob      = static_cast<float>(ap.get_double("--fork-prob", 0.25));
    const float       pool_prob      = static_cast<float>(ap.get_double("--pool-prob", 0.20));
    const int         pool_interval  = std::max(1, ap.get_int("--pool-save-interval", 20));
    const bool        leaf_research  = ap.has_flag("--no-leaf-research") ? false : true;
    const float       leaf_weight    = static_cast<float>(ap.get_double("--leaf-weight", 0.75));
    const bool        has_mpc_samp   = ap.has_flag("--mpc-samples");
    const int         mpc_samples    = std::max(8, ap.get_int("--mpc-samples", 64));

    // Phase C L_pair options (--pair-rank)
    const bool        pair_rank_on   = ap.has_flag("--pair-rank");
    const int         pair_batch_sz  = std::max(0, ap.get_int("--pair-batch", 256));
    const float       pair_weight    = static_cast<float>(ap.get_double("--pair-weight", 1.0));
    const float       pair_huber     = static_cast<float>(ap.get_double("--pair-huber", 0.35));
    const float       pair_rk_coeff  = static_cast<float>(ap.get_double("--pair-rank-coeff", 0.25));
    const float       pair_kappa     = static_cast<float>(ap.get_double("--pair-kappa", 0.50));
    const float       pair_tau       = static_cast<float>(ap.get_double("--pair-tau", 2.0));

    // Phase E E1-1 / E1-2 options
    const bool        learn_alpha_on = ap.has_flag("--learn-alpha");
    const float       cal_hub_delta  = static_cast<float>(ap.get_double("--cal-huber-delta", 8.0));
    const float       slope_reg_lam  = static_cast<float>(ap.get_double("--slope-reg", 0.0));
    const float       slope_reg_eps  = static_cast<float>(ap.get_double("--slope-reg-eps", 1.0));
    const float       eb_kf_val      = static_cast<float>(ap.get_double("--eb-kf", 0.0));
    const float       eb_ks_val      = static_cast<float>(ap.get_double("--eb-ks", 0.0));

    if (dcr_mode) {
        if constexpr (!std::is_same_v<TrainerT, p2c::train::FusedNTupleTrainer>) {
            std::fprintf(stderr, "Error: --dcr currently supports cand_a / cand_a_auto only\n");
            return 1;
        }
    }

    p2c::arena::GateMode gate_mode = p2c::arena::GateMode::NonReg;
    if (!p2c::arena::parse_gate_mode(gate_str, gate_mode)) {
        std::fprintf(stderr, "Error: unknown --gate-mode '%s' (expected 'strict', 'nonreg', or 'continuous')\n",
                     gate_str.c_str());
        return 1;
    }

    if (!safe_create_directories(workdir)) return 1;
    const std::string pool_dir = workdir + "/pool";
    if (dcr_mode && !safe_create_directories(pool_dir)) return 1;
    auto openings = p2c::arena::load_xot_openings(xot_p);
    if (openings.empty()) openings = p2c::arena::generate_xot_openings(300);

    const std::string ring_path   = workdir + "/replay.ring";
    const std::string ring_v2_p   = workdir + "/replay_v2.ring";
    const std::string state_path  = workdir + "/state.txt";
    const std::string mpc_path    = workdir + "/mpc_cal.csv";
    const std::string champ_p2z   = workdir + "/champion.p2z";
    const std::string cand_p2z    = workdir + "/candidate.p2z";
    const std::string champ_fp    = workdir + "/champion.p2zfp";
    const std::string cand_fp     = workdir + "/candidate.p2zfp";
    const std::string best_p2z    = workdir + "/best_edax.p2z";
    const std::string best_fp     = workdir + "/best_edax.p2zfp";
    const std::string evo_csv     = workdir + "/evolution_log.csv";

    p2c::train::MmapRingBuffer ring;
    p2c::train::MmapRingBufferV2 ring_v2;
    if (dcr_mode) {
        const uint64_t open_cap = is_existing_nonempty_file(ring_v2_p) ? 0ULL : ring_cap;
        if (!ring_v2.open(ring_v2_p, open_cap, false)) {
            std::fprintf(stderr, "Error: cannot open v2 ring '%s'\n", ring_v2_p.c_str());
            return 1;
        }
    } else {
        const uint64_t open_cap = is_existing_nonempty_file(ring_path) ? 0ULL : ring_cap;
        if (!ring.open(ring_path, open_cap, false)) {
            std::fprintf(stderr, "Error: cannot open ring '%s'\n", ring_path.c_str());
            return 1;
        }
    }
    p2c::train::ForkQueue fork_queue;
    const uint64_t active_ring_size = dcr_mode ? ring_v2.size() : ring.size();

    int start_gen = init_gen;
    int champ_gen = init_gen;
    int edax_lvl  = edax_start_lvl;
    int best_edax_lvl = 0;
    double best_edax_wr = -1.0;
    bool cur_nonlin = eval_nonlin;
    if (fs::exists(state_path)) {
        std::ifstream ifs(state_path);
        int nl_flag = cur_nonlin ? 1 : 0;
        if (ifs && (ifs >> start_gen >> champ_gen >> edax_lvl)) {
            if (ifs >> nl_flag) cur_nonlin = (nl_flag != 0);
            int blvl = 0;
            double bwr = -1.0;
            if (ifs >> blvl >> bwr) {
                best_edax_lvl = blvl;
                best_edax_wr  = bwr;
            }
            if (fs::exists(champ_fp)) {
                if (!load_fp(tr, champ_fp)) {
                    std::fprintf(stderr, "Error: failed to load champion checkpoint '%s'\n", champ_fp.c_str());
                    return 1;
                }
            }
            if constexpr (std::is_same_v<TrainerT, p2c::train::FusedNTupleTrainer>) {
                cur_nonlin = tr.use_nonlinear();
            }
            std::printf("Resuming evolve in '%s' at gen=%d champ_gen=%d edax_lvl=%d nonlin=%d (ring=%llu)\n",
                        workdir.c_str(), start_gen, champ_gen, edax_lvl, cur_nonlin ? 1 : 0,
                        static_cast<unsigned long long>(active_ring_size));
        }
    } else if (!init_fp.empty()) {
        if (!fs::exists(init_fp) || !load_fp(tr, init_fp)) {
            std::fprintf(stderr, "Error: failed to load --init-fp checkpoint '%s'\n", init_fp.c_str());
            return 1;
        }
        if constexpr (std::is_same_v<TrainerT, p2c::train::FusedNTupleTrainer>) {
            cur_nonlin = tr.use_nonlinear();
        }
        if (!save_fp(tr, champ_fp) || !export_p2z(tr, champ_p2z, ema_decay > 0.0f)) {
            std::fprintf(stderr, "Error: failed to initialize champion files in '%s'\n", workdir.c_str());
            return 1;
        }
        if (dcr_mode && fs::exists(champ_p2z)) {
            char pbuf[128];
            std::snprintf(pbuf, sizeof(pbuf), "/pool_gen_%06d.p2z", start_gen);
            if (!safe_copy_file(champ_p2z, pool_dir + pbuf)) return 1;
        }
        if (!init_mpc.empty() && fs::exists(init_mpc)) {
            if (!safe_copy_file(init_mpc, mpc_path)) return 1;
        }
        std::printf("Initialized '%s' from --init-fp '%s' (gen=%d edax_lvl=%d nonlin=%d)\n",
                    workdir.c_str(), init_fp.c_str(), start_gen, edax_lvl, cur_nonlin ? 1 : 0);
    }

    p2c::search::MpcTable mpc_tbl;
    bool has_mpc = fs::exists(mpc_path) && p2c::train::load_calibrated_mpc(mpc_path, mpc_tbl);
    bool force_mpc_next = false;
    const auto evolve_t0 = std::chrono::steady_clock::now();

    auto compute_phase = [&](int g, int& sp_depth, int& eg_empties, float& lambda, double& lr_mult) -> int {
        if (start_phase == 4 || g >= p4_gen) {
            sp_depth = p4_depth; eg_empties = p4_endgame; lambda = p4_lambda; lr_mult = p4_lr_mult;
            return 4;
        }
        if (start_phase == 3 || g >= 12) {
            sp_depth = 8; eg_empties = p3_endgame; lambda = p3_lambda; lr_mult = 0.20;
            return 3;
        }
        if (start_phase == 2 || g >= 6) {
            sp_depth = 6; eg_empties = 14; lambda = 0.35f; lr_mult = 0.40;
            return 2;
        }
        if (start_phase == 1 || g >= 2) {
            sp_depth = 6; eg_empties = 14; lambda = 0.25f; lr_mult = 0.70;
            return 1;
        }
        sp_depth = 4; eg_empties = 12; lambda = 0.0f; lr_mult = 1.00;
        return 0;
    };

    for (int gen = start_gen; gen < max_gens; ++gen) {
        // 5-stage automatic curriculum schedule (Phase 0..4)
        int sp_depth = 4;
        int eg_empties = 12;
        float lambda = 0.0f;
        double lr_mult = 1.0;
        const int phase = compute_phase(gen, sp_depth, eg_empties, lambda, lr_mult);
        int prev_d = 0, prev_eg = 0; float prev_l = 0.0f; double prev_m = 0.0;
        const int prev_phase = (gen > 0) ? compute_phase(gen - 1, prev_d, prev_eg, prev_l, prev_m) : -1;
        const double phase_lr = base_lr * lr_mult;

        const int eff_depth = dcr_mode ? d_deep : sp_depth;
        const int eff_eg    = dcr_mode ? eg_anchor : eg_empties;

        // Load champion weights for self-play
        bool champ_exists = false;
        EvalT champ_ev = load_evolve_eval<EvalT>(champ_p2z, cur_nonlin, auto_phase2_nonlin, champ_exists);

        p2c::train::SelfPlayStats sp_st{};
        p2c::train::DcrSelfPlayStats dcr_st{};
        if (dcr_mode) {
            if constexpr (std::is_same_v<TrainerT, p2c::train::FusedNTupleTrainer>) {
                std::vector<EvalT> pool_evals;
                const auto pool_files = scan_pool_files(pool_dir);
                const size_t p_beg = (pool_files.size() > 6u) ? (pool_files.size() - 6u) : 0u;
                for (size_t pi = p_beg; pi < pool_files.size(); ++pi) {
                    bool pok = false;
                    EvalT pev = load_evolve_eval<EvalT>(pool_files[pi], cur_nonlin, auto_phase2_nonlin, pok);
                    if (pok) pool_evals.push_back(std::move(pev));
                }

                p2c::train::DcrSelfPlayConfig dcfg{};
                dcfg.num_threads       = nthreads;
                dcfg.num_games         = games_gen;
                dcfg.tt_mb_per_thread  = 64;
                dcfg.d_fast            = d_fast;
                dcfg.d_deep            = d_deep;
                dcfg.d_deep_mpc        = d_deep_mpc;
                dcfg.d_deep_mpc_t      = d_deep_mpc_t;
                dcfg.mpc_t_base        = mpc_t_base;
                dcfg.p_deep            = p_deep;
                dcfg.eg_anchor_empties = eg_anchor;
                dcfg.td_lambda         = td_lambda;
                dcfg.fork_prob         = fork_prob;
                dcfg.pool_prob         = pool_prob;
                dcfg.leaf_research     = leaf_research;
                dcfg.gen_id            = static_cast<uint16_t>(gen);
                dcfg.seed              = 0xD0C20000ULL + static_cast<uint64_t>(gen) * 1337ULL;

                dcr_st = p2c::train::run_selfplay_dcr(
                    champ_ev, pool_evals, has_mpc ? &mpc_tbl : nullptr, ring_v2, &fork_queue, dcfg
                );
                ring_v2.set_current_gen(static_cast<uint32_t>(gen));
                ring_v2.sync();
                sp_st.games_completed = dcr_st.games_completed;
                sp_st.samples_written = dcr_st.samples_written;
                sp_st.total_nodes     = dcr_st.total_nodes;
                sp_st.elapsed_sec     = dcr_st.elapsed_sec;
            }
        } else {
            p2c::train::SelfPlayConfig sp_cfg{};
            sp_cfg.num_threads              = nthreads;
            sp_cfg.num_games                = games_gen;
            sp_cfg.tt_mb_per_thread         = 64;
            sp_cfg.gen0_bootstrap           = (gen == 0 && ring.size() == 0 && !champ_exists);
            sp_cfg.search_depth             = sp_depth;
            sp_cfg.endgame_empties          = eg_empties;
            sp_cfg.mpc_enabled              = (phase >= 1 && has_mpc);
            sp_cfg.mpc_t_base               = mpc_t_base;
            sp_cfg.opening_random_plies     = open_min;
            sp_cfg.opening_random_min_plies = open_min;
            sp_cfg.opening_random_max_plies = open_max;
            sp_cfg.epsilon_greedy_prob      = sp_eps;
            sp_cfg.treestrap_enabled        = ts_enabled;
            sp_cfg.treestrap_min_depth      = ts_min_d;
            sp_cfg.treestrap_max_per_game   = ts_max_game;
            sp_cfg.gen_id                   = static_cast<uint16_t>(gen);
            sp_cfg.seed                     = 0x5E1F0000ULL + static_cast<uint64_t>(gen) * 1337ULL;

            sp_st = p2c::train::run_selfplay(champ_ev, sp_cfg.mpc_enabled ? &mpc_tbl : nullptr, ring, sp_cfg);
            ring.set_current_gen(static_cast<uint32_t>(gen));
            ring.sync();
        }

        const bool need_mpc_cal = ((dcr_mode || phase >= 1) && champ_exists)
                               && (!has_mpc || force_mpc_next || (phase != prev_phase)
                                   || (((gen + 1) % mpc_int) == 0));
        if (need_mpc_cal) {
            auto pool = dcr_mode
                ? p2c::train::collect_calib_pool_v2(ring_v2, 60000, 0xC4100ULL + gen)
                : p2c::train::collect_calib_pool(ring, 40000, 0xC4100ULL + gen);
            p2c::train::MpcCalibConfig mc{};
            mc.max_depth          = dcr_mode
                ? std::min(std::max({d_fast, d_deep, edax_depth}), 10)
                : std::min(std::max(sp_depth, edax_depth), 10);
            mc.samples_per_bucket = dcr_mode
                ? mpc_samples
                : (has_mpc_samp ? mpc_samples : ((mc.max_depth >= 9) ? 32 : 64));
            mc.num_threads        = nthreads;
            const auto cr = p2c::train::calibrate_mpc(champ_ev, pool, mpc_path, mc, &mpc_tbl);
            has_mpc = cr.saved;
            force_mpc_next = false;
        }

        // Train candidate from current champion FP32 weights
        bool merged_phase2_this_gen = false;
        if constexpr (std::is_same_v<TrainerT, p2c::train::FusedNTupleTrainer>) {
            if (auto_phase2_nonlin && phase >= 2 && !tr.use_nonlinear()) {
                tr.init_phase2_nonlinear(init_seed ^ (0x94A5E2ULL + static_cast<uint64_t>(gen)), false);
                tr.set_use_nonlinear(true);
                cur_nonlin = true;
                merged_phase2_this_gen = true;
                std::printf("[Gen %d | %s] Phase 2 reached: merged linear weights into Zero-Init Nonlinear SDOT (2x train steps=%d)\n",
                            gen, model_name.c_str(), train_st * 2);
            }
        } else {
            (void)auto_phase2_nonlin;
            (void)init_seed;
        }

        const int gen_train_st = merged_phase2_this_gen ? (train_st * 2) : train_st;
        p2c::train::TrainConfig tcfg{};
        tcfg.batch_size           = batch_sz;
        tcfg.num_threads          = nthreads;
        tcfg.lr                   = static_cast<float>(phase_lr);
        tcfg.lambda               = lambda;
        tcfg.bellman_weight       = (!dcr_mode && (gen >= 1 || champ_exists)) ? 0.05f : 0.0f;
        tcfg.ply_smooth_lambda    = ply_smooth;
        tcfg.treestrap_weight     = ts_weight;
        tcfg.leaf_research_weight = leaf_weight;
        tcfg.loss_mode            = loss_mode;
        tcfg.wdl_weight           = wdl_weight;
        tcfg.huber_cal_weight     = hub_cal_w;
        tcfg.wdl_tau              = wdl_tau;
        tcfg.use_sigma_weight     = sigma_weight;
        tcfg.count_damp_n0        = count_damp_n0;
        tcfg.ema_decay            = ema_decay;
        tcfg.pair_rank_enabled    = dcr_mode && pair_rank_on;
        tcfg.pair_loss_weight     = pair_weight;
        tcfg.pair_huber_coeff     = pair_huber;
        tcfg.pair_rank_coeff      = pair_rk_coeff;
        tcfg.pair_margin_kappa    = pair_kappa;
        tcfg.pair_rank_tau        = pair_tau;
        tcfg.learn_rank_alpha     = learn_alpha_on;
        tcfg.cal_huber_delta      = cal_hub_delta;
        tcfg.slope_reg_lambda     = slope_reg_lam;
        tcfg.slope_reg_eps        = slope_reg_eps;
        tcfg.eb_kf                = eb_kf_val;
        tcfg.eb_ks                = eb_ks_val;

        p2c::train::BatchMetrics last_m{};
        std::vector<p2c::train::Sample32Pair> pair_batch;
        uint64_t pair_rng = 0xD0C30000ULL ^ static_cast<uint64_t>(gen) * 65537ULL;
        const int qat_start = (gen_train_st * 3) / 4;
        for (int s = 0; s < gen_train_st; ++s) {
            tcfg.qat_enabled = (s >= qat_start);
            if (use_cosine_lr) {
                const double t = (gen_train_st > 1) ? (static_cast<double>(s) / static_cast<double>(gen_train_st - 1)) : 1.0;
                const double mult = lr_min_ratio + 0.5 * (1.0 - lr_min_ratio) * (1.0 + std::cos(3.14159265358979323846 * t));
                tcfg.lr = static_cast<float>(phase_lr * mult);
            } else {
                tcfg.lr = static_cast<float>(tcfg.qat_enabled ? (phase_lr * 0.5) : phase_lr);
            }
            if (dcr_mode) {
                if constexpr (std::is_same_v<TrainerT, p2c::train::FusedNTupleTrainer>) {
                    auto batch_v2 = p2c::train::detail::sample_batch_v2_from_ring(
                        ring_v2, static_cast<size_t>(batch_sz),
                        0xA1B200ULL + (static_cast<uint64_t>(gen) << 32) + static_cast<uint64_t>(s),
                        train_window, recent_ratio
                    );
                    const std::vector<p2c::train::Sample32Pair>* pair_ptr = nullptr;
                    if (tcfg.pair_rank_enabled && pair_batch_sz > 0) {
                        ring_v2.sample_pairs_v2(
                            pair_batch, static_cast<size_t>(pair_batch_sz), train_window, recent_ratio,
                            static_cast<double>(tcfg.pair_min_diff), static_cast<double>(tcfg.pair_max_diff),
                            pair_rng
                        );
                        if (!pair_batch.empty()) pair_ptr = &pair_batch;
                    }
                    last_m = tr.train_step_v2(batch_v2, tcfg, pair_ptr);
                }
            } else {
                auto batch = p2c::train::detail::sample_batch_from_ring(
                    ring, static_cast<size_t>(batch_sz),
                    0xA1B200ULL + (static_cast<uint64_t>(gen) << 32) + static_cast<uint64_t>(s),
                    train_window, recent_ratio
                );
                last_m = tr.train_step(batch, tcfg);
            }
        }

        if constexpr (std::is_same_v<TrainerT, p2c::train::FusedNTupleTrainer>) {
            if (ema_decay > 0.0f) tr.sync_ema_all(ema_decay);
        }
        if (!save_fp(tr, cand_fp)) {
            std::fprintf(stderr, "Error: failed to save candidate checkpoint '%s'\n", cand_fp.c_str());
            return 1;
        }
        std::vector<p2c::train::TrainingSample> vals;
        if (dcr_mode) {
            const auto val_v2 = ring_v2.sample_batch_v2(5000, 0x9999ULL + gen, train_window, recent_ratio);
            vals.reserve(val_v2.size());
            for (const auto& s : val_v2) {
                p2c::train::TrainingSample ts{};
                ts.P = s.P; ts.O = s.O; ts.ply = s.ply; ts.search_depth = s.depth_eff; ts.gen_id = s.gen_id;
                vals.push_back(ts);
            }
        } else {
            auto val_items = p2c::train::detail::sample_batch_from_ring(
                ring, 5000, 0x9999ULL + gen, train_window, recent_ratio
            );
            vals.reserve(val_items.size());
            for (const auto& it : val_items) vals.push_back(it.sample);
        }
        const bool use_ema = (ema_decay > 0.0f);
        const auto qrep = gate_fn(tr, vals, cand_p2z, use_ema);

        double val_final_mae = 0.0;
        double mpc_slope     = 1.0;
        if (dcr_mode) {
            if constexpr (std::is_same_v<TrainerT, p2c::train::FusedNTupleTrainer>) {
                const uint64_t recent_win = std::max<uint64_t>(1ULL, std::min<uint64_t>(ring_v2.size(), std::max<uint64_t>(sp_st.samples_written, 8000ULL)));
                const size_t n_hold = std::min<size_t>(12000u, static_cast<size_t>(recent_win));
                const auto hold_v2 = ring_v2.sample_batch_v2(n_hold, 0xF1A1ULL + static_cast<uint64_t>(gen), recent_win, 1.0);
                double mae_sum = 0.0;
                size_t root_cnt = 0;
                double sx = 0.0, sy = 0.0, sxx = 0.0, sxy = 0.0;
                size_t sl_cnt = 0;
                for (const auto& s : hold_v2) {
                    if ((s.flags & p2c::S32_IS_LEAF_RESEARCH) != 0u) continue;
                    const double pred = std::clamp(
                        tr.forward_fp32(s.P, s.O, s.ply, true, use_ema, eb_kf_val, eb_ks_val).pred_discs, -64.0, 64.0
                    );
                    if (root_cnt < 2000u) {
                        mae_sum += std::abs(pred - p2c::q8_to_discs(s.td_anchor_q8));
                        ++root_cnt;
                    }
                    if ((s.flags & p2c::S32_ENDGAME_EXACT) == 0u && s.depth_eff > 0 && sl_cnt < 2000u) {
                        const double y_search = p2c::q8_to_discs(s.leaf_val_q8);
                        sx  += pred;
                        sy  += y_search;
                        sxx += pred * pred;
                        sxy += pred * y_search;
                        ++sl_cnt;
                    }
                    if (root_cnt >= 2000u && sl_cnt >= 2000u) break;
                }
                if (root_cnt > 0) val_final_mae = mae_sum / static_cast<double>(root_cnt);
                if (sl_cnt >= 2) {
                    const double n_sl  = static_cast<double>(sl_cnt);
                    const double var_x = sxx - (sx * sx) / n_sl;
                    const double cov   = sxy - (sx * sy) / n_sl;
                    if (var_x > 1e-9) mpc_slope = cov / var_x;
                }
            }
        } else {
            const uint64_t recent_win = std::max<uint64_t>(1ULL, std::min<uint64_t>(ring.size(), sp_st.samples_written));
            const size_t n_hold = std::min<size_t>(ts_enabled ? 12000u : 2000u, static_cast<size_t>(recent_win));
            auto hold_items = p2c::train::detail::sample_batch_from_ring(
                ring, n_hold, 0xF1A1ULL + static_cast<uint64_t>(gen), recent_win, 1.0
            );
            double mae_sum = 0.0;
            size_t root_cnt = 0;
            for (const auto& it : hold_items) {
                if ((it.sample.flags & p2c::FLAG_TREESTRAP_NODE) != 0u) continue;
                double pred = 0.0;
                if constexpr (std::is_same_v<TrainerT, p2c::train::FusedNTupleTrainer>) {
                    pred = std::clamp(tr.forward_fp32(it.sample.P, it.sample.O, it.sample.ply, true, use_ema).pred_discs, -64.0, 64.0);
                } else {
                    pred = std::clamp(tr.forward_fp32(it.sample.P, it.sample.O, it.sample.ply, true).pred_discs, -64.0, 64.0);
                }
                mae_sum += std::abs(pred - static_cast<double>(it.sample.final_diff));
                if (++root_cnt >= 2000u) break;
            }
            if (root_cnt > 0) {
                val_final_mae = mae_sum / static_cast<double>(root_cnt);
            }
        }

        bool promoted = false;
        double sprt_elo = 0.0;
        std::string sprt_str = "INIT";
        if (qrep.passed) {
            if (!champ_exists) {
                promoted = true;
                sprt_str = "BOOT_PROMOTE";
            } else if (gate_mode == p2c::arena::GateMode::Continuous) {
                promoted = true;
                sprt_elo = 0.0;
                sprt_str = "CONTINUOUS_UPDATE";
            } else {
                bool cand_ok = false;
                EvalT cand_ev = load_evolve_eval<EvalT>(cand_p2z, cur_nonlin, auto_phase2_nonlin, cand_ok);

                p2c::arena::ArenaConfig acfg{};
                acfg.depth           = eff_depth;
                acfg.endgame_empties = eff_eg;
                acfg.num_threads     = nthreads;
                acfg.tt_mb           = 32;
                acfg.mpc_enabled     = ((dcr_mode || phase >= 1) && has_mpc);
                acfg.mpc_t_base      = mpc_t_base;
                acfg.sprt            = p2c::arena::sprt_config_for_evolve(gate_mode, phase, sprt_games);
                const auto ar = p2c::arena::run_xot_arena(
                    cand_ev, acfg.mpc_enabled ? &mpc_tbl : nullptr,
                    champ_ev, acfg.mpc_enabled ? &mpc_tbl : nullptr,
                    openings, acfg
                );
                sprt_elo = ar.sprt.elo();
                sprt_str = p2c::arena::PentanomialSprt::state_str(ar.final_state);
                promoted = p2c::arena::should_promote(gate_mode, phase, ar.final_state, sprt_elo, nonreg_elo);
                if (promoted && ar.final_state == p2c::arena::SprtState::INCONCLUSIVE) {
                    sprt_str = "NONREG_PROMOTE";
                }
            }
        } else {
            sprt_str = "QUANT_FAIL";
            std::printf("[Gen %d | %s] QUANT_FAIL: n=%zu FP32_RMS=%.4f FP32_Max=%.4f | QAT_RMS=%.4f QAT_Max=%.4f\n",
                        gen, model_name.c_str(), qrep.num_positions,
                        qrep.rms_err_discs, qrep.max_err_discs,
                        qrep.qat_rms_discs, qrep.qat_max_discs);
        }

        if (promoted) {
            if (!safe_copy_file(cand_p2z, champ_p2z)) return 1;
            if (!safe_copy_file(cand_fp,  champ_fp))  return 1;
            champ_gen = gen + 1;
            if (merged_phase2_this_gen) force_mpc_next = true;
        } else if (fs::exists(champ_fp)) {
            if (!load_fp(tr, champ_fp)) {
                std::fprintf(stderr, "Error: failed to reload champion checkpoint '%s'\n", champ_fp.c_str());
                return 1;
            }
        }
        if (dcr_mode && (((gen + 1) % pool_interval) == 0) && fs::exists(champ_p2z)) {
            char pbuf[128];
            std::snprintf(pbuf, sizeof(pbuf), "/pool_gen_%06d.p2z", gen + 1);
            if (!safe_copy_file(champ_p2z, pool_dir + pbuf)) return 1;
            prune_pool_files(pool_dir, 6u);
        }
        if constexpr (std::is_same_v<TrainerT, p2c::train::FusedNTupleTrainer>) {
            cur_nonlin = tr.use_nonlinear();
        }

        const int tested_edax_lvl = edax_lvl;
        double edax_wr = -1.0;
        const bool run_edax = p2c::arena::EdaxProcess::is_available(edax_bin)
                           && ((gen == 0) || (((gen + 1) % edax_int) == 0));
        if (run_edax) {
            bool cw_ok = false;
            EvalT cur_champ = load_evolve_eval<EvalT>(champ_p2z, cur_nonlin, auto_phase2_nonlin, cw_ok);
            if (cw_ok) {
                p2c::arena::EdaxBenchConfig ec{};
                ec.edax_bin        = edax_bin;
                ec.edax_level      = tested_edax_lvl;
                ec.num_pairs       = edax_pairs;
                ec.engine_depth    = (edax_depth > 0) ? edax_depth : eff_depth;
                ec.endgame_empties = (edax_endgame > 0) ? edax_endgame : eff_eg;
                ec.num_threads     = nthreads;
                ec.mpc_enabled     = ((dcr_mode || phase >= 1) && has_mpc);
                ec.mpc_t_base      = mpc_t_base;
                ec.gen_id          = static_cast<uint32_t>(gen + 1);
                ec.model_name      = model_name;
                const auto er = p2c::arena::run_edax_benchmark(cur_champ, ec.mpc_enabled ? &mpc_tbl : nullptr, openings, ec);
                if (er.available) {
                    edax_wr = er.win_rate;
                    if (tested_edax_lvl > best_edax_lvl ||
                        (tested_edax_lvl == best_edax_lvl && edax_wr > best_edax_wr)) {
                        best_edax_lvl = tested_edax_lvl;
                        best_edax_wr  = edax_wr;
                        if (fs::exists(champ_p2z) && !safe_copy_file(champ_p2z, best_p2z)) return 1;
                        if (fs::exists(champ_fp)  && !safe_copy_file(champ_fp,  best_fp))  return 1;
                    }
                    if (edax_wr >= 0.70) {
                        if (edax_lvl == 1) edax_lvl = 5;
                        else if (edax_lvl == 5) edax_lvl = 10;
                        else if (edax_lvl == 10) edax_lvl = 15;
                    }
                }
            }
        }

        const double elapsed_wall = std::chrono::duration<double>(std::chrono::steady_clock::now() - evolve_t0).count();
        {
            const std::string tmp_path = state_path + ".tmp";
            {
                std::ofstream st_ofs(tmp_path, std::ios::trunc);
                if (!st_ofs) {
                    std::fprintf(stderr, "Error: failed to open temp state file '%s'\n", tmp_path.c_str());
                    return 1;
                }
                st_ofs << (gen + 1) << ' ' << champ_gen << ' ' << edax_lvl << ' ' << (cur_nonlin ? 1 : 0)
                       << ' ' << best_edax_lvl << ' ' << best_edax_wr << '\n';
                st_ofs.flush();
                if (!st_ofs.good()) {
                    std::fprintf(stderr, "Error: failed to write temp state file '%s'\n", tmp_path.c_str());
                    return 1;
                }
            }
            std::error_code ec;
            fs::rename(tmp_path, state_path, ec);
            if (ec) {
                std::fprintf(stderr, "Error: failed to rename '%s' to '%s': %s\n",
                             tmp_path.c_str(), state_path.c_str(), ec.message().c_str());
                return 1;
            }
        }
        const uint64_t cur_ring_sz = dcr_mode ? ring_v2.size() : ring.size();
        const double rep_rmse = (last_m.root_count > 0) ? last_m.root_rmse_discs : last_m.rmse_discs;
        {
            bool need_hdr = !fs::exists(evo_csv);
            std::ofstream lofs(evo_csv, std::ios::app);
            if (need_hdr) {
                if (dcr_mode) {
                    lofs << "gen,phase,depth,samples_total,rmse_discs,qat_rms,sprt,sprt_elo,promoted,champ_gen,edax_lvl,edax_wr,elapsed_sec,fp32_rms,val_final_mae,leaf_rmse,games_per_sec,mpc_slope\n";
                } else {
                    lofs << "gen,phase,depth,samples_total,rmse_discs,qat_rms,sprt,sprt_elo,promoted,champ_gen,edax_lvl,edax_wr,elapsed_sec,fp32_rms,val_final_mae\n";
                }
            }
            lofs << gen << ',' << phase << ',' << eff_depth << ',' << cur_ring_sz << ','
                 << rep_rmse << ',' << qrep.qat_rms_discs << ','
                 << sprt_str << ',' << sprt_elo << ',' << (promoted ? 1 : 0) << ','
                 << champ_gen << ',' << tested_edax_lvl << ',' << edax_wr << ','
                 << elapsed_wall << ',' << qrep.rms_err_discs << ',' << val_final_mae;
            if (dcr_mode) {
                lofs << ',' << last_m.leaf_rmse_discs << ',' << sp_st.games_per_sec() << ',' << mpc_slope;
            }
            lofs << '\n';
        }

        char gate_disp[128];
        if (sprt_str == "CONTINUOUS_UPDATE") {
            std::snprintf(gate_disp, sizeof(gate_disp), "CONTINUOUS_UPDATE (no-SPRT)");
        } else {
            std::snprintf(gate_disp, sizeof(gate_disp), "%s (Elo=%.1f)", sprt_str.c_str(), sprt_elo);
        }

        if (dcr_mode) {
            char pair_disp[96] = "";
            if (tcfg.pair_rank_enabled) {
                std::snprintf(pair_disp, sizeof(pair_disp), " PairLoss=%.3f PairAcc=%.1f%%",
                              last_m.pair_loss, last_m.pair_rank_acc * 100.0);
            }
            if (edax_wr >= 0.0) {
                std::printf("[Gen %d | %s | DCR d=%d/%d eg=%d lr=%.3f %s] selfplay=%llu games (%.1f games/s, %.0f samples/s, fork=%llu pool=%llu pairs=%llu fq=%zu) | RootRMSE=%.3f LeafRMSE=%.3f ValMAE=%.2f MPC_Slope=%.3f%s | %s | champ=%d | Edax[Lv.%d WR=%.1f%%] (%.0fs)\n",
                            gen, model_name.c_str(), d_fast, d_deep, eg_anchor, phase_lr, p2c::arena::gate_mode_name(gate_mode),
                            static_cast<unsigned long long>(sp_st.games_completed), sp_st.games_per_sec(), sp_st.samples_per_sec(),
                            static_cast<unsigned long long>(dcr_st.fork_starts),
                            static_cast<unsigned long long>(dcr_st.pool_games),
                            static_cast<unsigned long long>(dcr_st.pair_count),
                            fork_queue.size(),
                            rep_rmse, last_m.leaf_rmse_discs, val_final_mae, mpc_slope, pair_disp, gate_disp, champ_gen,
                            tested_edax_lvl, edax_wr * 100.0, elapsed_wall);
            } else {
                std::printf("[Gen %d | %s | DCR d=%d/%d eg=%d lr=%.3f %s] selfplay=%llu games (%.1f games/s, %.0f samples/s, fork=%llu pool=%llu pairs=%llu fq=%zu) | RootRMSE=%.3f LeafRMSE=%.3f ValMAE=%.2f MPC_Slope=%.3f%s | %s | champ=%d (%.0fs)\n",
                            gen, model_name.c_str(), d_fast, d_deep, eg_anchor, phase_lr, p2c::arena::gate_mode_name(gate_mode),
                            static_cast<unsigned long long>(sp_st.games_completed), sp_st.games_per_sec(), sp_st.samples_per_sec(),
                            static_cast<unsigned long long>(dcr_st.fork_starts),
                            static_cast<unsigned long long>(dcr_st.pool_games),
                            static_cast<unsigned long long>(dcr_st.pair_count),
                            fork_queue.size(),
                            rep_rmse, last_m.leaf_rmse_discs, val_final_mae, mpc_slope, pair_disp, gate_disp, champ_gen, elapsed_wall);
            }
        } else if (edax_wr >= 0.0) {
            std::printf("[Gen %d | %s | Phase %d d=%d lr=%.3f %s] selfplay=%llu games (%.0f samp/s) | RootRMSE=%.3f TsViol=%.1f%% ValMAE=%.2f | %s | champ=%d | Edax[Lv.%d WR=%.1f%%] (%.0fs)\n",
                        gen, model_name.c_str(), phase, sp_depth, phase_lr, p2c::arena::gate_mode_name(gate_mode),
                        static_cast<unsigned long long>(sp_st.games_completed), sp_st.samples_per_sec(),
                        rep_rmse, last_m.ts_viol_rate * 100.0, val_final_mae, gate_disp, champ_gen,
                        tested_edax_lvl, edax_wr * 100.0, elapsed_wall);
        } else {
            std::printf("[Gen %d | %s | Phase %d d=%d lr=%.3f %s] selfplay=%llu games (%.0f samp/s) | RootRMSE=%.3f TsViol=%.1f%% ValMAE=%.2f | %s | champ=%d (%.0fs)\n",
                        gen, model_name.c_str(), phase, sp_depth, phase_lr, p2c::arena::gate_mode_name(gate_mode),
                        static_cast<unsigned long long>(sp_st.games_completed), sp_st.samples_per_sec(),
                        rep_rmse, last_m.ts_viol_rate * 100.0, val_final_mae, gate_disp, champ_gen, elapsed_wall);
        }
        std::fflush(stdout);

        if (max_seconds > 0.0 && elapsed_wall >= max_seconds) {
            std::printf("Stopped evolve after gen %d: wall-clock limit %.1fs reached (elapsed=%.1fs)\n",
                        gen, max_seconds, elapsed_wall);
            std::fflush(stdout);
            break;
        }
    }
    return 0;
}

inline int cmd_evolve(const ArgParser& ap) {
    ModelKind mk = ModelKind::CandB8;
    const std::string model_str = ap.get_str("--model", "cand_b8");
    if (!parse_model_kind(model_str, mk)) return 1;
    const uint64_t seed = ap.get_u64("--seed", 0xE7017E00ULL);

    if (mk == ModelKind::CandB8) {
        p2c::train::L2HybridTrainer<8> tr(seed);
        return run_evolve_loop<p2c::train::L2HybridTrainer<8>, p2c::eval::L2HybridEval<8>>(
            ap, tr,
            [](const auto& t, const std::string& p) { return p2c::train::save_checkpoint_cand_b(t, p); },
            [](auto& t, const std::string& p) { return p2c::train::load_checkpoint_cand_b(t, p); },
            [](const auto& t, const auto& v, const std::string& p, bool use_ema) {
                (void)use_ema;
                return p2c::train::verify_quantization_gate_cand_b(t, v, p, 3.0, 12.0);
            },
            [](const auto& t, const std::string& p, bool use_ema) {
                (void)use_ema;
                return p2c::train::export_weights_cand_b(t)->save_p2z(p);
            },
            model_str, true, false, seed
        );
    }
    if (mk == ModelKind::CandB16) {
        p2c::train::L2HybridTrainer<16> tr(seed);
        return run_evolve_loop<p2c::train::L2HybridTrainer<16>, p2c::eval::L2HybridEval<16>>(
            ap, tr,
            [](const auto& t, const std::string& p) { return p2c::train::save_checkpoint_cand_b(t, p); },
            [](auto& t, const std::string& p) { return p2c::train::load_checkpoint_cand_b(t, p); },
            [](const auto& t, const auto& v, const std::string& p, bool use_ema) {
                (void)use_ema;
                return p2c::train::verify_quantization_gate_cand_b(t, v, p, 3.0, 12.0);
            },
            [](const auto& t, const std::string& p, bool use_ema) {
                (void)use_ema;
                return p2c::train::export_weights_cand_b(t)->save_p2z(p);
            },
            model_str, true, false, seed
        );
    }
    if (mk == ModelKind::CandAFull || mk == ModelKind::CandALinear || mk == ModelKind::CandAAuto) {
        const bool is_auto = (mk == ModelKind::CandAAuto);
        const bool nonlin  = (mk == ModelKind::CandAFull);
        p2c::train::FusedNTupleTrainer tr(nonlin);
        if (nonlin) tr.init_phase2_nonlinear(seed, true);
        else        tr.init_phase0_zero();
        if (ap.has_flag("--p2-hpf")) {
            tr.set_p2_hpf_enabled(true);
        }
        if (ap.has_flag("--spatial-sub")) {
            tr.set_spatial_sub_enabled(true);
        }
        const float eb_kf_ev = static_cast<float>(ap.get_double("--eb-kf", 0.0));
        const float eb_ks_ev = static_cast<float>(ap.get_double("--eb-ks", 0.0));
        return run_evolve_loop<p2c::train::FusedNTupleTrainer, p2c::eval::FusedNTupleEval>(
            ap, tr,
            [](const auto& t, const std::string& p) { return p2c::train::save_checkpoint_cand_a(t, p); },
            [](auto& t, const std::string& p) { return p2c::train::load_checkpoint_cand_a(t, p); },
            [eb_kf_ev, eb_ks_ev](const auto& t, const auto& v, const std::string& p, bool use_ema) {
                return p2c::train::verify_quantization_gate_cand_a(t, v, p, 3.0, 12.0, use_ema, eb_kf_ev, eb_ks_ev);
            },
            [eb_kf_ev, eb_ks_ev](const auto& t, const std::string& p, bool use_ema) {
                return p2c::train::export_weights_cand_a(t, use_ema, eb_kf_ev, eb_ks_ev)->save_p2z(p, t.use_nonlinear());
            },
            model_str, nonlin, is_auto, seed
        );
    }
    if (mk == ModelKind::EoFm50) {
        std::fprintf(stderr, "Use 'train-eofm' subcommand for eofm_50 training.\n");
        return 1;
    }
    std::fprintf(stderr, "Model '%s' is not supported for evolve.\n", model_str.c_str());
    return 1;
}

inline int cmd_spsa_tune(const ArgParser& ap) {
    ModelKind mk = ModelKind::P2CoreV3Lin;
    if (!parse_model_kind(ap.get_str("--model", "p2core_v3_lin"), mk)) return 1;

    const std::string weights  = ap.get_str("--weights", "");
    const std::string xot_p    = ap.get_str("--xot", "data/xot_openings.txt");
    const std::string mpc_p    = ap.get_str("--mpc-csv", "");
    const std::string pwl_p    = ap.get_str("--pwl-csv", "");
    const std::string fg_p     = ap.get_str("--fg-csv", "");
    const std::string mo_p     = ap.get_str("--eg-mo", "");
    const std::string mid_mo_p = ap.get_str("--mid-mo", "");
    const std::string group    = ap.get_str("--group", "group1");

    bool mo_ok = true, mid_mo_ok = true;
    auto mo_eval     = load_eg_mo_file(mo_p, mo_ok);
    auto mid_mo_eval = load_mid_mo_file(mid_mo_p, mid_mo_ok);
    if (!mo_ok || !mid_mo_ok) return 1;

    auto holdout_xot = p2c::arena::load_xot_openings(xot_p);
    if (holdout_xot.empty()) {
        holdout_xot = p2c::arena::generate_xot_openings(300);
    }

    p2c::search::MpcTable mpc;
    const p2c::search::MpcTable* mpc_ptr = nullptr;
    const double eg_mpc_c0 = ap.get_double("--eg-mpc-c0", 0.0);
    if (!mpc_p.empty()) {
        if (!p2c::train::load_calibrated_mpc(mpc_p, mpc)) {
            std::fprintf(stderr, "Error: failed to load MPC CSV '%s'\n", mpc_p.c_str());
            return 1;
        }
        if (eg_mpc_c0 > 0.0) {
            mpc.override_param_eg_c0(static_cast<float>(eg_mpc_c0), 1.0f);
        }
        mpc_ptr = &mpc;
    }

    const auto scli = parse_common_search_cli(ap, true);

    p2c::arena::SpsaConfig cfg{};
    cfg.iters                  = ap.get_int("--iters", 100);
    cfg.pairs_per_iter         = ap.get_int("--pairs-per-iter", ap.get_int("--pairs", 8));
    cfg.num_threads            = ap.get_int("--threads", 4);
    cfg.tt_mb                  = static_cast<size_t>(std::max(1, ap.get_int("--tt-mb", 16)));
    cfg.game_time_ms           = ap.get_int("--game-time-ms", 500);
    cfg.time_limit_ms          = ap.get_int("--time-ms", 0);
    cfg.depth                  = ap.get_int("--depth", 60);
    cfg.endgame_empties        = scli.endgame_empties;
    cfg.endgame_wld_empties    = scli.endgame_wld_empties;
    cfg.endgame_mpc_empties    = scli.endgame_mpc_empties;
    cfg.endgame_mpc_t          = scli.endgame_mpc_t;
    cfg.endgame_mpc_leaf_exact = scli.endgame_mpc_leaf_exact;
    cfg.mpc_enabled            = (mpc_ptr != nullptr);
    cfg.mpc_t_base             = scli.mpc_t_base;
    cfg.multi_stage_mpc        = scli.multi_stage_mpc;
    cfg.static_mpc             = scli.static_mpc;
    cfg.fast_gate              = scli.fast_gate;
    cfg.fast_gate_mult         = scli.fast_gate_mult;
    cfg.fast_move_order        = scli.fast_move_order;
    cfg.midgame_lmr_v2         = scli.midgame_lmr_v2;
    cfg.endgame_ladder         = scli.endgame_ladder;
    cfg.disable_lmr            = scli.disable_lmr;
    cfg.mpc_no_recursive       = scli.mpc_no_recursive;
    cfg.mid_mpc_recursive      = scli.mid_mpc_recursive;
    cfg.d1_skip_moves_empties  = scli.d1_skip_moves_empties;
    cfg.d2_tt_probe            = scli.d2_tt_probe;
    cfg.static_mpc_d2_t_offset = scli.static_mpc_d2_t_offset;
    cfg.mid_mpc_d3             = scli.mid_mpc_d3;
    cfg.mo_1ply_top_k          = scli.mo_1ply_top_k;
    cfg.etc_min_depth          = scli.etc_min_depth;
    cfg.use_corr_hist          = scli.use_corr_hist;
    cfg.corr_hist_scale        = scli.corr_hist_scale;
    cfg.use_ua_mpc             = scli.use_ua_mpc;
    cfg.ua_mpc_strength        = scli.ua_mpc_strength;
    cfg.mo_eval                = mo_eval;
    cfg.mid_mo_eval            = mid_mo_eval;
    cfg.w_wdl                  = ap.get_double("--w-wdl", 0.85);
    cfg.disc_tau               = ap.get_double("--disc-tau", 6.0);
    cfg.polyak_tail_frac       = ap.get_double("--polyak-tail", 0.25);
    cfg.monitor_every          = ap.get_int("--monitor-every", 500);
    cfg.monitor_pairs          = ap.get_int("--monitor-pairs", 200);
    cfg.abort_elo_drop         = ap.get_double("--abort-elo-drop", -10.0);
    cfg.abort_consec           = ap.get_int("--abort-consec", 2);
    cfg.seed                   = ap.get_u64("--seed", 0x5A5A2026ULL);
    cfg.init_params_file       = ap.get_str("--init-params-file", "");
    cfg.out_final_params       = ap.get_str("--out-final", "");
    cfg.out_polyak_params      = ap.get_str("--out-polyak", "");
    cfg.trace_csv              = ap.get_str("--trace-csv", "");

    if (!cfg.out_final_params.empty() && !safe_create_parent_dir(cfg.out_final_params)) return 1;
    if (!cfg.out_polyak_params.empty() && !safe_create_parent_dir(cfg.out_polyak_params)) return 1;
    if (!cfg.trace_csv.empty() && !safe_create_parent_dir(cfg.trace_csv)) return 1;

    p2c::search::SearchConfig init_scfg{};
    init_scfg.max_depth              = cfg.depth;
    init_scfg.time_limit_ms          = cfg.time_limit_ms;
    init_scfg.endgame_exact_empties  = cfg.endgame_empties;
    init_scfg.endgame_wld_empties    = cfg.endgame_wld_empties;
    init_scfg.endgame_mpc_empties    = cfg.endgame_mpc_empties;
    init_scfg.endgame_mpc_t          = cfg.endgame_mpc_t;
    init_scfg.endgame_mpc_leaf_exact = cfg.endgame_mpc_leaf_exact;
    init_scfg.mpc_enabled            = cfg.mpc_enabled;
    init_scfg.mpc_t_base             = cfg.mpc_t_base;
    init_scfg.multi_stage_mpc        = cfg.multi_stage_mpc;
    init_scfg.static_mpc             = cfg.static_mpc;
    init_scfg.fast_gate              = cfg.fast_gate;
    init_scfg.fast_gate_mult         = cfg.fast_gate_mult;
    init_scfg.fast_move_order        = cfg.fast_move_order;
    init_scfg.midgame_lmr_v2         = cfg.midgame_lmr_v2;
    init_scfg.endgame_ladder         = cfg.endgame_ladder;
    init_scfg.disable_lmr            = cfg.disable_lmr;
    init_scfg.mpc_no_recursive       = cfg.mpc_no_recursive;
    init_scfg.mid_mpc_recursive      = cfg.mid_mpc_recursive;
    init_scfg.d1_skip_moves_empties  = cfg.d1_skip_moves_empties;
    init_scfg.d2_tt_probe            = cfg.d2_tt_probe;
    init_scfg.static_mpc_d2_t_offset = cfg.static_mpc_d2_t_offset;
    init_scfg.mid_mpc_d3             = cfg.mid_mpc_d3;
    init_scfg.mo_1ply_top_k          = cfg.mo_1ply_top_k;
    init_scfg.etc_min_depth          = cfg.etc_min_depth;
    init_scfg.use_corr_hist          = cfg.use_corr_hist;
    init_scfg.corr_hist_scale        = cfg.corr_hist_scale;
    init_scfg.use_ua_mpc             = cfg.use_ua_mpc;
    init_scfg.ua_mpc_strength        = cfg.ua_mpc_strength;
    if (!cfg.init_params_file.empty()) {
        if (!p2c::search::load_search_params_file(cfg.init_params_file, init_scfg)) {
            std::fprintf(stderr, "Error: failed to load --init-params-file '%s'\n", cfg.init_params_file.c_str());
            return 1;
        }
    }

    std::vector<p2c::arena::SpsaParamSpec> specs;
    if (group == "group1" || group == "1") {
        specs = p2c::arena::make_spsa_group1_specs(init_scfg);
    } else if (group == "group2" || group == "2") {
        specs = p2c::arena::make_spsa_group2_specs(init_scfg);
    } else if (group == "all") {
        specs = p2c::arena::make_spsa_all_specs(init_scfg);
    } else {
        std::fprintf(stderr, "Error: unknown --group '%s' (expected 1|group1|2|group2|all)\n", group.c_str());
        return 1;
    }

    const size_t train_n      = static_cast<size_t>(std::max(16, ap.get_int("--train-openings", 512)));
    const double max_op_discs = ap.get_double("--max-opening-eval", 4.0);

    bool save_ok = true;
    bool ok = dispatch_eval(mk, weights, [&](const auto& ev) {
        const auto train_ops = p2c::arena::generate_spsa_training_openings(
            ev, holdout_xot, train_n, max_op_discs, cfg.seed ^ 0x4F50454EULL
        );
        std::printf("SPSA[%s]: %zu params, %zu train openings (D4-disjoint from %zu holdout), %d iters x %d pairs (%dT, %dms/g)\n",
                    group.c_str(), specs.size(), train_ops.size(), holdout_xot.size(),
                    cfg.iters, cfg.pairs_per_iter, cfg.num_threads, cfg.game_time_ms);
        const auto res = p2c::arena::run_spsa_tune(ev, mpc_ptr, train_ops, holdout_xot, specs, cfg);
        save_ok = res.save_ok;
        std::printf("SPSA Done: iters=%d/%d games=%d aborted=%d last_mon_elo=%+.1f (%.2fs)\n",
                    res.completed_iters, cfg.iters, res.total_games,
                    res.aborted_early ? 1 : 0, res.last_monitor_elo, res.elapsed_sec);
    }, pwl_p, fg_p);
    return (ok && save_ok) ? 0 : 1;
}


inline int cmd_reanalyze_ring(const ArgParser& ap) {
    auto parse_csv_paths = [](const std::string& raw, std::vector<std::string>& out, size_t max_items) {
        size_t pos = 0;
        while (pos <= raw.size() && out.size() < max_items) {
            const size_t comma = raw.find(',', pos);
            const size_t end = (comma == std::string::npos) ? raw.size() : comma;
            size_t b = pos;
            while (b < end && (raw[b] == ' ' || raw[b] == '\t' || raw[b] == '\r' || raw[b] == '\n')) ++b;
            size_t e = end;
            while (e > b && (raw[e - 1] == ' ' || raw[e - 1] == '\t' || raw[e - 1] == '\r' || raw[e - 1] == '\n')) --e;
            if (e > b) out.emplace_back(raw.substr(b, e - b));
            if (comma == std::string::npos) break;
            pos = comma + 1;
        }
    };

    p2c::train::ReanalyzeConfig cfg{};
    parse_csv_paths(ap.get_str("--src-rings", ""), cfg.src_rings, 16u);
    cfg.out_ring    = ap.get_str("--out-ring", "");
    cfg.ref_weights = ap.get_str("--weights", "");
    parse_csv_paths(ap.get_str("--committee", ""), cfg.committee_weights, 8u);

    if (cfg.src_rings.empty() || cfg.out_ring.empty() || cfg.ref_weights.empty()) {
        std::fprintf(stderr, "Error: reanalyze-ring requires --src-rings <csv>, --out-ring <path>, and --weights <p2z>\n");
        return 1;
    }
    if (!safe_create_parent_dir(cfg.out_ring)) return 1;

    cfg.ply_min           = std::clamp(ap.get_int("--ply-min", 12), 0, 59);
    cfg.ply_max           = std::clamp(ap.get_int("--ply-max", 41), cfg.ply_min, 59);
    cfg.scan_stride       = std::max(1, ap.get_int("--scan-stride", 1));
    cfg.max_positions     = ap.get_u64("--max-positions", 100000ULL);
    cfg.search_depth      = std::max(1, ap.get_int("--depth", 12));
    cfg.num_threads       = std::max(1, ap.get_int("--threads", 4));
    cfg.tt_mb_per_thread  = static_cast<size_t>(std::max(1, ap.get_int("--tt-mb", 64)));
    cfg.drift_weight      = static_cast<float>(std::clamp(ap.get_double("--drift-weight", 0.50), 0.0, 5.0));
    cfg.close_floor       = static_cast<float>(std::clamp(ap.get_double("--close-floor", 0.25), 0.05, 1.0));
    cfg.gen_id            = static_cast<uint32_t>(std::max(0, ap.get_int("--gen-id", 999)));
    cfg.weight_q8         = static_cast<uint16_t>(std::clamp(ap.get_int("--weight-q8", 256), 1, 65535));
    cfg.exclude_val_mod20 = !ap.has_flag("--include-val");
    cfg.truncate_out      = !ap.has_flag("--append");

    const std::string mpc_p    = ap.get_str("--mpc-csv", "");
    const std::string mo_p     = ap.get_str("--eg-mo", "");
    const std::string mid_mo_p = ap.get_str("--mid-mo", "");
    const std::string params_p = ap.get_str("--params-file", "");
    const double eg_mpc_c0     = ap.get_double("--eg-mpc-c0", 0.0);
    const bool use_local_tt    = !ap.has_flag("--no-local-tt");

    bool mo_ok = true, mid_mo_ok = true;
    cfg.mo_eval     = load_eg_mo_file(mo_p, mo_ok);
    cfg.mid_mo_eval = load_mid_mo_file(mid_mo_p, mid_mo_ok);
    if (!mo_ok || !mid_mo_ok) return 1;

    p2c::search::MpcTable mpc;
    if (!mpc_p.empty()) {
        if (!p2c::train::load_calibrated_mpc(mpc_p, mpc)) {
            std::fprintf(stderr, "Error: failed to load --mpc-csv '%s'\n", mpc_p.c_str());
            return 1;
        }
        if (eg_mpc_c0 > 0.0) {
            mpc.override_param_eg_c0(static_cast<float>(eg_mpc_c0), 1.0f);
        }
        cfg.mpc = &mpc;
    }

    const auto scli = parse_common_search_cli(ap, false, 12);
    auto& sc = cfg.base_search_cfg;
    sc.max_depth              = cfg.search_depth;
    sc.endgame_exact_empties  = scli.endgame_empties;
    sc.endgame_wld_empties    = scli.endgame_wld_empties;
    sc.endgame_mpc_empties    = scli.endgame_mpc_empties;
    sc.endgame_mpc_t          = scli.endgame_mpc_t;
    sc.endgame_mpc_leaf_exact = scli.endgame_mpc_leaf_exact;
    sc.num_threads            = 1;
    sc.mpc_enabled            = (cfg.mpc != nullptr);
    sc.mpc_t_base             = scli.mpc_t_base;
    sc.multi_stage_mpc        = scli.multi_stage_mpc;
    sc.static_mpc             = scli.static_mpc;
    sc.fast_gate              = scli.fast_gate;
    sc.fast_gate_mult         = scli.fast_gate_mult;
    sc.fast_move_order        = scli.fast_move_order;
    sc.midgame_lmr_v2         = scli.midgame_lmr_v2;
    sc.endgame_ladder         = scli.endgame_ladder;
    sc.eg_wld_first           = scli.eg_wld_first;
    sc.cut_asym_mpc           = scli.cut_asym_mpc;
    sc.cut_mpc_t_delta        = scli.cut_mpc_t_delta;
    sc.mid_iir                = scli.mid_iir;
    sc.iir_min_depth          = scli.iir_min_depth;
    sc.mid_multicut           = scli.mid_multicut;
    sc.multicut_m             = scli.multicut_m;
    sc.multicut_c             = scli.multicut_c;
    sc.disable_lmr            = scli.disable_lmr;
    sc.mpc_no_recursive       = scli.mpc_no_recursive;
    sc.mid_mpc_recursive      = scli.mid_mpc_recursive;
    sc.d1_skip_moves_empties  = scli.d1_skip_moves_empties;
    sc.d2_tt_probe            = scli.d2_tt_probe;
    sc.static_mpc_d2_t_offset = scli.static_mpc_d2_t_offset;
    sc.mid_mpc_d3             = scli.mid_mpc_d3;
    sc.mo_1ply_top_k          = scli.mo_1ply_top_k;
    sc.etc_min_depth          = scli.etc_min_depth;
    sc.use_local_tt           = use_local_tt;
    sc.use_corr_hist          = scli.use_corr_hist;
    sc.corr_hist_scale        = scli.corr_hist_scale;
    sc.mpc_tt_store           = scli.mpc_tt_store;
    sc.use_ua_mpc             = scli.use_ua_mpc;
    sc.ua_mpc_strength        = scli.ua_mpc_strength;
    if (!params_p.empty()) {
        if (!p2c::search::load_search_params_file(params_p, sc)) {
            std::fprintf(stderr, "Error: failed to load --params-file '%s'\n", params_p.c_str());
            return 1;
        }
    }

    const auto rep = p2c::train::run_reanalyze_ring(cfg);
    if (!rep.ok) return 1;
    std::printf("ReanalyzeRing: scanned=%llu cands=%llu selected=%llu relabeled=%llu depth=%d T=%d | mean_comm_std=%.3f mean_shift=%.3f | nodes=%llu time=%.2fs (%.1f pos/s)\n",
                static_cast<unsigned long long>(rep.scanned),
                static_cast<unsigned long long>(rep.candidates),
                static_cast<unsigned long long>(rep.selected),
                static_cast<unsigned long long>(rep.relabeled),
                cfg.search_depth,
                cfg.num_threads,
                rep.mean_comm_std,
                rep.mean_abs_shift,
                static_cast<unsigned long long>(rep.total_nodes),
                rep.elapsed_sec,
                (rep.elapsed_sec > 1e-6) ? (static_cast<double>(rep.relabeled) / rep.elapsed_sec) : 0.0);
    return 0;
}

inline void print_usage() {
    std::printf(
        "P2C-Zero (C++17 x ARM64 NEON/SDOT Othello Engine)\n"
        "Usage: p2c_zero <subcommand> [options]\n\n"
        "Subcommands:\n"
        "  selfplay       Run 4-core independent self-play into mmap ring buffer (--treestrap, --opening-min/max)\n"
        "  selfplay-dcr       Run DCR deep self-play & pair generation into MmapRingBufferV2 (--model eofm_50, --ring-v2, --fast-gate)\n"
        "  gen-open-dag       Build deduplicated opening DAG ring from self-play/XOT (--ring-v2 / --out, --max-ply)\n"
        "  train              Train FP32 master weights, run QAT, save .p2zfp & verify .p2z gate (--ring-v2, --spatial-sub, --learn-alpha, --slope-reg, --eb-kf/ks, --fast-loss-weight)\n"
        "  train-eofm         3-stage tabula-rasa trainer for eofm_50 (.p2z) with OOF Faithful sigma (--ring-v2, --out, --phase1-epochs, --phase2-epochs, --recent-ratio)\n"
        "  train-p2core       3-stage trainer for L2-resident p2core (64-pat linear + L1 NL head + split uint8 sigma) (--ring-v2, --out, --no-nl-head, --no-sigma)\n"
        "  convert-eofm-to-p2core  Convert existing eofm_50 .p2z weights into p2core .p2z warm-start (--in, --out)\n"
        "  calibrate-mpc      Calibrate eg_d2 MPC (d=2..16) & endgame MPC (15..30) to CSV (--ring-v2, --pwl-csv, --high-depth-samples, --eg-max, --eg-samples)\n"
        "  calibrate-fastgate Collect real NWS search leaves and binary-search 2-stage FastGate thresholds (--weights, --mpc-csv, --out, --merge-mpc)\n"
        "  calibrate-pwl  Fit odd-symmetric per-ply 2-segment PWL integer scaling (--ring-v2, --samples, --out)\n"
        "  train-eg-mo    Train L2-resident 4-pattern EndgameMoEval (.egmo) from v2 ring buffer (--ring-v2, --out, --steps)\n"
        "  train-mid-mo   Train 6-stage 2-Q NEON MidMoEval (.midmo) in parallel from v2 ring buffers (--ring-v2, --ring-v2-dag, --out, --epochs)\n"
        "  arena          Play paired XOT Pentanomial SPRT match (--cand-mpc-csv / --base-mpc-csv, --game-time-ms, --pwl-csv, --endgame-mpc, --endgame-wld, --eg-mo, --multi-mpc, --static-mpc, --fast-gate, --fast-mo, --mid-lmr)\n"
        "  bench-edax     Play XOT benchmark against Edax 4.6/4.7 (--equal-game-time-ms, --equal-move-time-ms, --game-time-ms, --edax-game-time-ms, --edax-move-time-ms, --pwl-csv, --endgame-mpc, --endgame-wld, --eg-mo, --multi-mpc, --static-mpc, --fast-gate, --fast-mo, --mid-lmr)\n"
        "  bench-ffo      Evaluate trained model (and optional --exact solve) on FFO #40-59 (--pwl-csv, --endgame-mpc, --endgame-wld, --eg-mo, --multi-mpc, --static-mpc, --fast-gate, --fast-mo, --mid-lmr)\n"
        "  spsa-tune      Run 4-core in-process SPSA search/TM tuner (--group group1|group2|all, --iters, --pairs, --game-time-ms, --out-final, --out-polyak, --trace-csv)\n"
        "  reanalyze-ring Offline high-disagreement selection & parallel deep-search relabel (--src-rings, --out-ring, --weights, --committee, --depth, --max-positions)\n"
        "  evolve         Run curriculum or Phase B/C DCR (--dcr, --pair-rank, --d-fast/deep, --eg-anchor, --p-deep, --pool-prob)\n"
    );
}

} // namespace

int main(int argc, char** argv) {
    if (argc < 2 || std::strcmp(argv[1], "--help") == 0 || std::strcmp(argv[1], "-h") == 0) {
        print_usage();
        return (argc < 2) ? 1 : 0;
    }

    const ArgParser ap{argc, argv};
    const std::string sub = argv[1];
    int rc = -1;
    if      (sub == "selfplay")              rc = cmd_selfplay(ap);
    else if (sub == "selfplay-dcr")          rc = cmd_selfplay_dcr(ap);
    else if (sub == "gen-open-dag")          rc = cmd_gen_open_dag(ap);
    else if (sub == "train")                 rc = cmd_train(ap);
    else if (sub == "train-eofm")            rc = cmd_train_eofm(ap);
    else if (sub == "train-p2core")          rc = cmd_train_p2core(ap);
    else if (sub == "convert-eofm-to-p2core") rc = cmd_convert_eofm_to_p2core(ap);
    else if (sub == "calibrate-mpc")         rc = cmd_calibrate_mpc(ap);
    else if (sub == "calibrate-fastgate")    rc = cmd_calibrate_fastgate(ap);
    else if (sub == "calibrate-pwl")         rc = cmd_calibrate_pwl(ap);
    else if (sub == "train-eg-mo")           rc = cmd_train_eg_mo(ap);
    else if (sub == "train-mid-mo")          rc = cmd_train_mid_mo(ap);
    else if (sub == "arena")                 rc = cmd_arena(ap);
    else if (sub == "bench-edax")            rc = cmd_bench_edax(ap);
    else if (sub == "bench-ffo")             rc = cmd_bench_ffo(ap);
    else if (sub == "spsa-tune")             rc = cmd_spsa_tune(ap);
    else if (sub == "reanalyze-ring")        rc = cmd_reanalyze_ring(ap);
    else if (sub == "evolve")                rc = cmd_evolve(ap);

    if (rc >= 0) {
        (void)ap.check_unknown_flags();
        return rc;
    }

    std::fprintf(stderr, "Unknown subcommand '%s'\n", sub.c_str());
    print_usage();
    return 1;
}
