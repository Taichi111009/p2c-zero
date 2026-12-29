// Responsibility: P2CoreTrainerT public facade assembling modular p2core/ training stages.
// Provides P2CoreV3Trainer (AdamW + Multi-Teacher GLS + Dual-SCReLU H=32 + STE QAT + export).
#pragma once

#include "core/hash.hpp"
#include "core/thread_pool.hpp"
#include "eval/eval_p2core.hpp"
#include "train/ring_buffer.hpp"
#include "train/p2core/config.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <memory>
#include <numeric>
#include <random>
#include <string>
#include <thread>
#include <type_traits>
#include <utility>
#include <vector>

namespace p2c::train {

template <typename EvalT = p2c::eval::P2CoreV3Eval>
class P2CoreTrainerT {
public:
#include "p2core/hier_map.hpp"
#include "p2core/dataset_distill.hpp"
#include "p2core/phase1_adamw.hpp"
#include "p2core/phase2_ds32_a.hpp"
#include "p2core/phase2_ds32_b.hpp"
#include "p2core/phase2_v5.hpp"
#include "p2core/phase3_qat_export.hpp"
};

using P2CoreV3Trainer = P2CoreTrainerT<p2c::eval::P2CoreV3Eval>;

} // namespace p2c::train
