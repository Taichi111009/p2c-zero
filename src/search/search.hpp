#pragma once

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include "core/bitboard_simd.hpp"
#include "core/board.hpp"
#include "core/hash.hpp"
#include "core/types.hpp"
#include "eval/endgame_mo.hpp"
#include "eval/midgame_mo.hpp"
#include "eval/eval_interface.hpp"
#include "search/endgame.hpp"
#include "search/mpc.hpp"
#include "search/tt.hpp"

namespace p2c::search {

#include "search/detail/config_params.hpp"

template <typename Eval>
class SearchEngine {
#include "search/detail/root_clock_wld.hpp"
#include "search/detail/root_workers.hpp"
#include "search/detail/leaf_d1_d3.hpp"
#include "search/detail/move_order.hpp"
#include "search/detail/mpc_probe.hpp"
#include "search/detail/pvs_core.hpp"
};

} // namespace p2c::search
