CXX ?= g++
ARCH := $(shell uname -m)

ifeq ($(ARCH),aarch64)
    ARCH_FLAGS := -mcpu=neoverse-n1 -flto=auto
else ifeq ($(ARCH),x86_64)
    ARCH_FLAGS := -march=native
else
    ARCH_FLAGS :=
endif

CXXFLAGS := -O3 -std=c++17 -fno-rtti -Wall -Wextra -Wpedantic -Isrc $(ARCH_FLAGS)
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
	src/core/hash.hpp

EVAL_HDRS := \
	src/eval/eval_interface.hpp \
	src/eval/eval_baseline.hpp \
	src/eval/eval_common.hpp \
	src/eval/endgame_mo.hpp \
	src/eval/eval_ntuple.hpp \
	src/eval/eval_l2_hybrid.hpp \
	src/eval/eval_eofm.hpp \
	src/eval/eval_p2core.hpp

SEARCH_HDRS := \
	src/eval/eval_common.hpp \
	src/eval/endgame_mo.hpp \
	src/eval/eval_eofm.hpp \
	src/search/tt.hpp \
	src/search/stability.hpp \
	src/search/mpc.hpp \
	src/search/endgame.hpp \
	src/search/search.hpp

TRAIN_HDRS := \
	src/train/ring_buffer.hpp \
	src/train/selfplay.hpp \
	src/train/trainer.hpp \
	src/train/trainer_eofm.hpp \
	src/train/trainer_p2core.hpp \
	src/train/quantize.hpp \
	src/train/mpc_calibrator.hpp \
	src/train/fastgate_calibrator.hpp

ARENA_HDRS := \
	src/arena/xot.hpp \
	src/arena/sprt.hpp \
	src/arena/arena.hpp \
	src/arena/edax_driver.hpp

.PHONY: all test test-ffo20 bench-bb bench-eval check-arm64 clean

all: $(TEST_BINS) $(BENCH_BINS) $(CLI_BIN)

$(BUILD_DIR):
	@mkdir -p $(BUILD_DIR)

$(BUILD_DIR)/test_core: tests/test_core.cpp $(CORE_HDRS) $(SEARCH_HDRS) | $(BUILD_DIR)
	$(CXX) $(CXXFLAGS) $< -o $@ $(LDFLAGS)

$(BUILD_DIR)/test_tt: tests/test_tt.cpp $(CORE_HDRS) $(SEARCH_HDRS) | $(BUILD_DIR)
	$(CXX) $(CXXFLAGS) $< -o $@ $(LDFLAGS)

$(BUILD_DIR)/test_layer1: tests/test_layer1.cpp $(CORE_HDRS) | $(BUILD_DIR)
	$(CXX) $(CXXFLAGS) $< -o $@ $(LDFLAGS)

$(BUILD_DIR)/test_layer2: tests/test_layer2.cpp $(CORE_HDRS) $(SEARCH_HDRS) | $(BUILD_DIR)
	$(CXX) $(CXXFLAGS) $< -o $@ $(LDFLAGS)

$(BUILD_DIR)/test_layer3_ffo: tests/test_layer3_ffo.cpp $(CORE_HDRS) $(SEARCH_HDRS) | $(BUILD_DIR)
	$(CXX) $(CXXFLAGS) $< -o $@ $(LDFLAGS)

$(BUILD_DIR)/test_layer4_fuzz: tests/test_layer4_fuzz.cpp $(CORE_HDRS) $(EVAL_HDRS) $(SEARCH_HDRS) | $(BUILD_DIR)
	$(CXX) $(CXXFLAGS) $< -o $@ $(LDFLAGS)

$(BUILD_DIR)/test_eval: tests/test_eval.cpp $(CORE_HDRS) $(EVAL_HDRS) | $(BUILD_DIR)
	$(CXX) $(CXXFLAGS) $< -o $@ $(LDFLAGS)

$(BUILD_DIR)/test_train: tests/test_train.cpp $(CORE_HDRS) $(EVAL_HDRS) $(SEARCH_HDRS) $(TRAIN_HDRS) | $(BUILD_DIR)
	$(CXX) $(CXXFLAGS) $< -o $@ $(LDFLAGS)

$(BUILD_DIR)/test_arena: tests/test_arena.cpp $(CORE_HDRS) $(EVAL_HDRS) $(SEARCH_HDRS) $(TRAIN_HDRS) $(ARENA_HDRS) | $(BUILD_DIR)
	$(CXX) $(CXXFLAGS) $< -o $@ $(LDFLAGS)

$(CLI_BIN): src/main.cpp $(CORE_HDRS) $(EVAL_HDRS) $(SEARCH_HDRS) $(TRAIN_HDRS) $(ARENA_HDRS) | $(BUILD_DIR)
	$(CXX) $(CXXFLAGS) $< -o $@ $(LDFLAGS)

$(BUILD_DIR)/bench_bitboard: tests/bench_bitboard.cpp $(CORE_HDRS) | $(BUILD_DIR)
	$(CXX) $(CXXFLAGS) $< -o $@ $(LDFLAGS)

$(BUILD_DIR)/bench_eval: tests/bench_eval.cpp $(CORE_HDRS) $(EVAL_HDRS) $(SEARCH_HDRS) | $(BUILD_DIR)
	$(CXX) $(CXXFLAGS) $< -o $@ $(LDFLAGS)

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
	aarch64-linux-gnu-g++ -fsyntax-only -std=c++17 -O3 -mcpu=neoverse-n1 -Wall -Wextra -Wpedantic -Isrc \
		src/main.cpp \
		tests/test_core.cpp tests/test_tt.cpp tests/test_layer1.cpp tests/test_layer2.cpp \
		tests/test_layer3_ffo.cpp tests/test_layer4_fuzz.cpp tests/test_eval.cpp \
		tests/test_train.cpp tests/test_arena.cpp tests/bench_bitboard.cpp tests/bench_eval.cpp

clean:
	rm -rf $(BUILD_DIR)
