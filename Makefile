CXX ?= g++
ARCH := $(shell uname -m)

ifeq ($(ARCH),aarch64)
    ARCH_FLAGS := -mcpu=neoverse-n1 -flto=auto
else ifeq ($(ARCH),x86_64)
    ARCH_FLAGS := -march=native
else
    ARCH_FLAGS :=
endif

CXXFLAGS := -O3 -std=c++17 -fno-rtti -fno-math-errno -DNDEBUG -Wall -Wextra -Wpedantic -Isrc $(ARCH_FLAGS)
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
	src/eval/p2core/eval_ds32_l2_neon.hpp \
	src/eval/p2core/eval_ds32_neon.hpp \
	src/eval/p2core/eval_p10_neon.hpp \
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
	src/search/detail/root_workers.hpp \
	src/search/detail/move_order.hpp \
	src/search/detail/leaf_d1_d3.hpp \
	src/search/detail/mpc_probe.hpp \
	src/search/detail/pvs_core.hpp

CLI_HDRS := \
	src/cli/common.hpp \
	src/cli/cmd_train_mo.hpp \
	src/cli/cmd_train_data.hpp \
	src/cli/cmd_eval_bench.hpp

TRAIN_HDRS := \
	src/train/ring_buffer.hpp \
	src/train/open_dag.hpp \
	src/train/selfplay.hpp \
	src/train/trainer_p2core.hpp \
	src/train/p2core/config.hpp \
	src/train/p2core/hier_map.hpp \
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
PGO_FLAGS := -fno-peel-loops -fno-tracer
PGO_EDAX ?= /home/ubuntu/edax-reversi/bin/lEdax-armv8.2-a
PGO_W ?= runs/p2core_e56a_gen11_allgen7/p2core_v38a_allgen7_ds32_mob_h.p2z
PGO_M ?= runs/p2core_e56a_gen11_allgen7/p2core_v38a_allgen7_ds32_mob_h_g6_uampc.csv
PGO_P ?= runs/p2core_e46_clean_sc15_1200g/v27a_e46_clean_sc15.txt
PGO_EGMO ?= runs/p2core_e16b/eg_mo_v3_1st.egmo
PGO_MIDMO ?= runs/p2core_e24b_midmo/mid_mo_v2_gen2.midmo
PGO_OPEN20 ?= runs/p2core_e46_teamwork/wt_harvest/open20_52e.pos

pgo: src/main.cpp $(CORE_HDRS) $(EVAL_HDRS) $(SEARCH_HDRS) $(TRAIN_HDRS) $(ARENA_HDRS) $(CLI_HDRS) | $(BUILD_DIR)
	@rm -rf $(PGO_DIR) && mkdir -p $(PGO_DIR)
	$(CXX) $(CXXFLAGS) -fprofile-generate=$(PGO_DIR) -fprofile-update=atomic src/main.cpp -o $(CLI_BIN) $(LDFLAGS) -fprofile-generate=$(PGO_DIR) -fprofile-update=atomic
	@if [ -f "$(PGO_W)" ] && [ -f "$(PGO_M)" ] && [ -f "$(PGO_P)" ]; then \
		COMMON="--model p2core_v3 --weights $(PGO_W) --mpc-csv $(PGO_M) --params-file $(PGO_P) --eg-mo $(PGO_EGMO) --mid-mo $(PGO_MIDMO) --fast-gate --fast-gate-mult 1.52 --mpc-t-base 0.95 --mid-mpc-rec --multi-mpc --cut-asym-mpc --cut-mpc-delta 0.12 --mid-iir --iir-min-depth 6 --ua-mpc --ua-mpc-strength 1.0 --eg-wld-first"; \
		if [ -x "$(PGO_EDAX)" ]; then \
			./$(CLI_BIN) bench-edax $$COMMON --xot data/xot_openings.txt --edax-bin "$(PGO_EDAX)" --equal-game-time-ms 3000 --pairs 40 --endgame 18 --endgame-wld 0 --endgame-mpc 28 --eg-ladder --edax-restart-per-game --threads 4 > $(PGO_DIR)/pgo_train_edax40.log 2>&1; \
		fi; \
		./$(CLI_BIN) bench-ffo $$COMMON --ffo data/ffo40_59.pos --limit 20 --eval-depth 20 --endgame 0 --tt-mb 64 --threads 1 > /dev/null; \
		if [ -f "$(PGO_OPEN20)" ]; then \
			./$(CLI_BIN) bench-ffo $$COMMON --ffo "$(PGO_OPEN20)" --limit 20 --eval-depth 18 --endgame 0 --tt-mb 64 --threads 1 > /dev/null; \
		fi; \
		./$(CLI_BIN) bench-ffo $$COMMON --ffo data/ffo40_59.pos --limit 5 --eval-depth 16 --exact --tt-mb 128 --threads 1 > /dev/null; \
	else \
		./$(CLI_BIN) bench-ffo --limit 10 --eval-depth 12 --threads 1 > /dev/null; \
	fi
	$(CXX) $(CXXFLAGS) -fprofile-use=$(PGO_DIR) -fprofile-correction -Werror=missing-profile $(PGO_FLAGS) src/main.cpp -o $(CLI_BIN) $(LDFLAGS) -fprofile-use=$(PGO_DIR) -fprofile-correction $(PGO_FLAGS)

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
	aarch64-linux-gnu-g++ -fsyntax-only -std=c++17 -O3 -fno-math-errno -mcpu=neoverse-n1 -DNDEBUG -Wall -Wextra -Wpedantic -Isrc \
		src/main.cpp \
		tests/test_core.cpp tests/test_tt.cpp tests/test_layer1.cpp tests/test_layer2.cpp \
		tests/test_layer3_ffo.cpp tests/test_layer4_fuzz.cpp tests/test_eval.cpp \
		tests/test_train.cpp tests/test_arena.cpp tests/bench_bitboard.cpp tests/bench_eval.cpp

clean:
	rm -rf $(BUILD_DIR)
