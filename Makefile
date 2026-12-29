CXX ?= g++
ARCH := $(shell uname -m)

ifeq ($(ARCH),aarch64)
    ARCH_FLAGS := -mcpu=neoverse-n1 -flto=auto
else ifeq ($(ARCH),x86_64)
    ARCH_FLAGS := -march=native
else
    ARCH_FLAGS :=
endif

CXXFLAGS := -O3 -std=c++17 -fno-rtti -DNDEBUG -Wall -Wextra -Wpedantic -Isrc $(ARCH_FLAGS)
LDFLAGS  := -pthread $(ARCH_FLAGS)

BUILD_DIR := build

TEST_BINS := \
	$(BUILD_DIR)/test_core \
	$(BUILD_DIR)/test_tt \
	$(BUILD_DIR)/test_layer1 \
	$(BUILD_DIR)/test_layer2 \
	$(BUILD_DIR)/test_layer3_ffo \
	$(BUILD_DIR)/test_layer4_fuzz \
	$(BUILD_DIR)/test_eval \
	$(BUILD_DIR)/test_train \
	$(BUILD_DIR)/test_arena

CLI_BIN := $(BUILD_DIR)/p2c_zero

BENCH_BINS := \
	$(BUILD_DIR)/bench_bitboard \
	$(BUILD_DIR)/bench_eval

CORE_HDRS := \
	src/core/types.hpp \
	src/core/bitboard_simd.hpp \
	src/core/board.hpp \
	src/core/hash.hpp \
	src/core/thread_pool.hpp

EVAL_HDRS := \
	src/eval/eval_interface.hpp \
	src/eval/eval_baseline.hpp \
	src/eval/eval_common.hpp \
	src/eval/endgame_mo.hpp \
	src/eval/midgame_mo.hpp \
	src/eval/eval_p2core.hpp \
	src/eval/p2core/types.hpp \
	src/eval/p2core/weights_io.hpp \
	src/eval/p2core/eval_d1_batch.hpp \
	src/eval/p2core/eval_linear_neon.hpp \
	src/eval/p2core/eval_ds32_neon.hpp \
	src/eval/p2core/eval_scalar_ref.hpp

SEARCH_HDRS := \
	src/eval/eval_common.hpp \
	src/eval/endgame_mo.hpp \
	src/eval/midgame_mo.hpp \
	src/search/tt.hpp \
	src/search/stability.hpp \
	src/search/mpc.hpp \
	src/search/endgame.hpp \
	src/search/search.hpp \
	src/search/detail/config_params.hpp \
	src/search/detail/root_clock_wld.hpp \
	src/search/detail/move_order.hpp \
	src/search/detail/leaf_d1_d3.hpp \
	src/search/detail/mpc_probe.hpp \
	src/search/detail/pvs_core.hpp

CLI_HDRS := \
	src/cli/common.hpp \
	src/cli/cmd_train_data.hpp \
	src/cli/cmd_eval_bench.hpp

TRAIN_HDRS := \
	src/train/ring_buffer.hpp \
	src/train/open_dag.hpp \
	src/train/selfplay.hpp \
	src/train/trainer_p2core.hpp \
	src/train/p2core/config.hpp \
	src/train/p2core/dataset_distill.hpp \
	src/train/p2core/phase1_adamw.hpp \
	src/train/p2core/phase2_ds32_a.hpp \
	src/train/p2core/phase2_ds32_b.hpp \
	src/train/p2core/phase3_qat_export.hpp \
	src/train/reanalyze.hpp \
	src/train/mpc_calibrator.hpp

ARENA_HDRS := \
	src/arena/xot.hpp \
	src/arena/sprt.hpp \
	src/arena/arena.hpp \
	src/arena/edax_driver.hpp \
	src/arena/spsa.hpp

.PHONY: all pgo test test-ffo20 bench-bb bench-eval check-arm64 clean

all: $(TEST_BINS) $(BENCH_BINS) $(CLI_BIN)

$(BUILD_DIR):
	@mkdir -p $(BUILD_DIR)

$(BUILD_DIR)/test_core: tests/test_core.cpp tests/test_common.hpp $(CORE_HDRS) $(SEARCH_HDRS) | $(BUILD_DIR)
	$(CXX) $(CXXFLAGS) $< -o $@ $(LDFLAGS)

$(BUILD_DIR)/test_tt: tests/test_tt.cpp tests/test_common.hpp $(CORE_HDRS) $(SEARCH_HDRS) | $(BUILD_DIR)
	$(CXX) $(CXXFLAGS) $< -o $@ $(LDFLAGS)

$(BUILD_DIR)/test_layer1: tests/test_layer1.cpp tests/test_common.hpp $(CORE_HDRS) $(SEARCH_HDRS) | $(BUILD_DIR)
	$(CXX) $(CXXFLAGS) $< -o $@ $(LDFLAGS)

$(BUILD_DIR)/test_layer2: tests/test_layer2.cpp tests/test_common.hpp $(CORE_HDRS) $(SEARCH_HDRS) | $(BUILD_DIR)
	$(CXX) $(CXXFLAGS) $< -o $@ $(LDFLAGS)

$(BUILD_DIR)/test_layer3_ffo: tests/test_layer3_ffo.cpp tests/test_common.hpp $(CORE_HDRS) $(SEARCH_HDRS) | $(BUILD_DIR)
	$(CXX) $(CXXFLAGS) $< -o $@ $(LDFLAGS)

$(BUILD_DIR)/test_layer4_fuzz: tests/test_layer4_fuzz.cpp tests/test_common.hpp $(CORE_HDRS) $(EVAL_HDRS) $(SEARCH_HDRS) | $(BUILD_DIR)
	$(CXX) $(CXXFLAGS) $< -o $@ $(LDFLAGS)

$(BUILD_DIR)/test_eval: tests/test_eval.cpp tests/test_common.hpp $(CORE_HDRS) $(EVAL_HDRS) | $(BUILD_DIR)
	$(CXX) $(CXXFLAGS) $< -o $@ $(LDFLAGS)

$(BUILD_DIR)/test_train: tests/test_train.cpp tests/test_common.hpp $(CORE_HDRS) $(EVAL_HDRS) $(SEARCH_HDRS) $(TRAIN_HDRS) | $(BUILD_DIR)
	$(CXX) $(CXXFLAGS) $< -o $@ $(LDFLAGS)

$(BUILD_DIR)/test_arena: tests/test_arena.cpp $(CORE_HDRS) $(EVAL_HDRS) $(SEARCH_HDRS) $(TRAIN_HDRS) $(ARENA_HDRS) | $(BUILD_DIR)
	$(CXX) $(CXXFLAGS) $< -o $@ $(LDFLAGS)

$(CLI_BIN): src/main.cpp $(CORE_HDRS) $(EVAL_HDRS) $(SEARCH_HDRS) $(TRAIN_HDRS) $(ARENA_HDRS) $(CLI_HDRS) | $(BUILD_DIR)
	$(CXX) $(CXXFLAGS) $< -o $@ $(LDFLAGS)

$(BUILD_DIR)/bench_bitboard: tests/bench_bitboard.cpp $(CORE_HDRS) | $(BUILD_DIR)
	$(CXX) $(CXXFLAGS) $< -o $@ $(LDFLAGS)

$(BUILD_DIR)/bench_eval: tests/bench_eval.cpp $(CORE_HDRS) $(EVAL_HDRS) $(SEARCH_HDRS) | $(BUILD_DIR)
	$(CXX) $(CXXFLAGS) $< -o $@ $(LDFLAGS)

PGO_DIR := $(BUILD_DIR)/pgo_prof

pgo: src/main.cpp tests/bench_eval.cpp $(CORE_HDRS) $(EVAL_HDRS) $(SEARCH_HDRS) $(TRAIN_HDRS) $(ARENA_HDRS) | $(BUILD_DIR)
	@rm -rf $(PGO_DIR) && mkdir -p $(PGO_DIR)
	$(CXX) $(CXXFLAGS) -fprofile-generate=$(PGO_DIR) src/main.cpp -o $(CLI_BIN) $(LDFLAGS) -fprofile-generate=$(PGO_DIR)
	$(CXX) $(CXXFLAGS) -fprofile-generate=$(PGO_DIR) tests/bench_eval.cpp -o $(BUILD_DIR)/bench_eval $(LDFLAGS) -fprofile-generate=$(PGO_DIR)
	./$(BUILD_DIR)/bench_eval
	@if [ -f runs/p2core_e9d/p2core_v3_r70.p2z ] && [ -f runs/p2core_e10b/p2core_v3_r70_mpc_e10b.csv ]; then \
		./$(CLI_BIN) bench-ffo --model p2core_lin --weights runs/p2core_e9d/p2core_v3_r70.p2z --mpc-csv runs/p2core_e10b/p2core_v3_r70_mpc_e10b.csv --limit 10 --eval-depth 14 --endgame 0 --multi-mpc --mid-mpc-rec --threads 1; \
		if [ -x /usr/local/bin/edax ] || command -v edax >/dev/null 2>&1; then \
			./$(CLI_BIN) bench-edax --model p2core_lin --weights runs/p2core_e9d/p2core_v3_r70.p2z --mpc-csv runs/p2core_e10b/p2core_v3_r70_mpc_e10b.csv --eg-mo runs/eofm_phase_e7/eg_mo_v2.egmo --xot data/xot_openings.txt --pairs 2 --equal-game-time-ms 1500 --endgame 18 --endgame-wld 0 --endgame-mpc 26 --multi-mpc --eg-ladder --mid-mpc-rec --edax-restart-per-game --threads 1 || true; \
		fi; \
	else \
		./$(CLI_BIN) bench-ffo --limit 10 --eval-depth 12 --threads 1; \
	fi
	$(CXX) $(CXXFLAGS) -fprofile-use=$(PGO_DIR) -fprofile-correction -Werror=missing-profile src/main.cpp -o $(CLI_BIN) $(LDFLAGS) -fprofile-use=$(PGO_DIR) -fprofile-correction
	$(CXX) $(CXXFLAGS) -fprofile-use=$(PGO_DIR) -fprofile-correction -Werror=missing-profile tests/bench_eval.cpp -o $(BUILD_DIR)/bench_eval $(LDFLAGS) -fprofile-use=$(PGO_DIR) -fprofile-correction

test: $(TEST_BINS) $(CLI_BIN)
	./$(BUILD_DIR)/test_core
	./$(BUILD_DIR)/test_tt
	./$(BUILD_DIR)/test_layer1
	./$(BUILD_DIR)/test_layer2
	./$(BUILD_DIR)/test_layer3_ffo --limit 8
	./$(BUILD_DIR)/test_layer4_fuzz
	./$(BUILD_DIR)/test_eval
	./$(BUILD_DIR)/test_train
	./$(BUILD_DIR)/test_arena

test-ffo20: $(BUILD_DIR)/test_layer3_ffo
	./$(BUILD_DIR)/test_layer3_ffo --all

bench-bb: $(BUILD_DIR)/bench_bitboard
	./$(BUILD_DIR)/bench_bitboard

bench-eval: $(BUILD_DIR)/bench_eval
	./$(BUILD_DIR)/bench_eval

check-arm64:
	aarch64-linux-gnu-g++ -fsyntax-only -std=c++17 -O3 -mcpu=neoverse-n1 -DNDEBUG -Wall -Wextra -Wpedantic -Isrc \
		src/main.cpp \
		tests/test_core.cpp tests/test_tt.cpp tests/test_layer1.cpp tests/test_layer2.cpp \
		tests/test_layer3_ffo.cpp tests/test_layer4_fuzz.cpp tests/test_eval.cpp \
		tests/test_train.cpp tests/test_arena.cpp tests/bench_bitboard.cpp tests/bench_eval.cpp

clean:
	rm -rf $(BUILD_DIR)
