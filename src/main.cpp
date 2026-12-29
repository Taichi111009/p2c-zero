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
#include "eval/eval_p2core.hpp"
#include "search/mpc.hpp"
#include "train/mpc_calibrator.hpp"
#include "train/open_dag.hpp"
#include "train/ring_buffer.hpp"
#include "train/selfplay.hpp"
#include "train/trainer_p2core.hpp"
#include "train/reanalyze.hpp"

namespace fs = std::filesystem;

namespace {
#include "cli/common.hpp"
#include "cli/cmd_train_mo.hpp"
#include "cli/cmd_train_data.hpp"
#include "cli/cmd_eval_bench.hpp"

inline void print_usage() {
    std::printf(
        "P2C-Zero (C++17 x ARM64 NEON/SDOT Othello Engine)\n"
        "Usage: p2c_zero <subcommand> [options]\n\n"
        "Subcommands:\n"
        "  selfplay-dcr       Run DCR deep self-play & pair generation into MmapRingBufferV2 (--model eofm_50, --ring-v2, --fast-gate)\n"
        "  gen-open-dag       Build deduplicated opening DAG ring from self-play/XOT (--ring-v2 / --out, --max-ply)\n"
        "  train-p2core       3-stage trainer for L2-resident p2core (64-pat linear + L1 NL head + split uint8 sigma) (--ring-v2, --out, --no-nl-head, --no-sigma)\n"
        "  calibrate-mpc      Calibrate eg_d2 MPC (d=2..16) & endgame MPC (15..30) to CSV (--ring-v2, --pwl-csv, --high-depth-samples, --eg-max, --eg-samples)\n"
        "  train-eg-mo    Train L2-resident 4-pattern EndgameMoEval (.egmo) from v2 ring buffer (--ring-v2, --out, --steps)\n"
        "  train-mid-mo   Train 6-stage 2-Q NEON MidMoEval (.midmo) in parallel from v2 ring buffers (--ring-v2, --ring-v2-dag, --out, --epochs)\n"
        "  arena          Play paired XOT Pentanomial SPRT match (--cand-mpc-csv / --base-mpc-csv, --game-time-ms, --pwl-csv, --endgame-mpc, --endgame-wld, --eg-mo, --multi-mpc, --static-mpc, --fast-gate, --fast-mo, --mid-lmr)\n"
        "  bench-edax     Play XOT benchmark against Edax 4.6/4.7 (--equal-game-time-ms, --equal-move-time-ms, --game-time-ms, --edax-game-time-ms, --edax-move-time-ms, --pwl-csv, --endgame-mpc, --endgame-wld, --eg-mo, --multi-mpc, --static-mpc, --fast-gate, --fast-mo, --mid-lmr)\n"
        "  bench-ffo      Evaluate trained model (and optional --exact solve) on FFO #40-59 (--pwl-csv, --endgame-mpc, --endgame-wld, --eg-mo, --multi-mpc, --static-mpc, --fast-gate, --fast-mo, --mid-lmr)\n"
        "  spsa-tune      Run 4-core in-process SPSA search/TM tuner (--group group1|group2|all, --iters, --pairs, --game-time-ms, --out-final, --out-polyak, --trace-csv)\n"
        "  reanalyze-ring Offline high-disagreement selection & parallel deep-search relabel (--src-rings, --out-ring, --weights, --committee, --depth, --max-positions)\n"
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
    if      (sub == "selfplay-dcr")          rc = cmd_selfplay_dcr(ap);
    else if (sub == "gen-open-dag")          rc = cmd_gen_open_dag(ap);
    else if (sub == "train-p2core")          rc = cmd_train_p2core(ap);
    else if (sub == "calibrate-mpc")         rc = cmd_calibrate_mpc(ap);
    else if (sub == "train-eg-mo")           rc = cmd_train_eg_mo(ap);
    else if (sub == "train-mid-mo")          rc = cmd_train_mid_mo(ap);
    else if (sub == "arena")                 rc = cmd_arena(ap);
    else if (sub == "bench-edax")            rc = cmd_bench_edax(ap);
    else if (sub == "bench-ffo")             rc = cmd_bench_ffo(ap);
    else if (sub == "spsa-tune")             rc = cmd_spsa_tune(ap);
    else if (sub == "reanalyze-ring")        rc = cmd_reanalyze_ring(ap);

    if (rc >= 0) {
        (void)ap.check_unknown_flags();
        return rc;
    }

    std::fprintf(stderr, "Unknown subcommand '%s'\n", sub.c_str());
    print_usage();
    return 1;
}
