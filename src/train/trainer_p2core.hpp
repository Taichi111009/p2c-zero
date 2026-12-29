#pragma once

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <exception>
#include <memory>
#include <mutex>
#include <random>
#include <string>
#include <thread>
#include <type_traits>
#include <vector>

#include "core/thread_pool.hpp"
#include "eval/eval_p2core.hpp"
#include "train/ring_buffer.hpp"

namespace p2c::train {

namespace detail {

struct BandSchedule {
    double w_ply;
#include "train/p2core/config.hpp"
#include "train/p2core/dataset_distill.hpp"
#include "train/p2core/phase1_adamw.hpp"
#include "train/p2core/phase2_ds32_a.hpp"
#include "train/p2core/phase2_ds32_b.hpp"
#include "train/p2core/phase3_qat_export.hpp"
