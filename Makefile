CXX ?= g++
ARCH := $(shell uname -m)

ifeq ($(ARCH),aarch64)
    ARCH_FLAGS := -mcpu=neoverse-n1 -flto=auto
else ifeq ($(ARCH),x86_64)
    ARCH_FLAGS := -march=native
else
    ARCH_FLAGS :=
endif

CXXFLAGS := -O3 -std=c++17 -Wall -Wextra -Wpedantic -Isrc $(ARCH_FLAGS)
LDFLAGS  := -pthread $(ARCH_FLAGS)

BUILD_DIR := build

TEST_BINS := \
	$(BUILD_DIR)/test_core \
	$(BUILD_DIR)/test_tt \
	$(BUILD_DIR)/test_layer1 \
	$(BUILD_DIR)/test_layer2 \
	$(BUILD_DIR)/test_layer3_ffo \
	$(BUILD_DIR)/test_layer4_fuzz

BENCH_BINS := \
	$(BUILD_DIR)/bench_bitboard

CORE_HDRS := \
	src/core/types.hpp \
	src/core/bitboard_simd.hpp \
	src/core/board.hpp \
	src/core/hash.hpp

EVAL_HDRS := \
	src/eval/eval_interface.hpp \
	src/eval/eval_baseline.hpp

SEARCH_HDRS := \
	src/search/tt.hpp \
	src/search/stability.hpp \
	src/search/mpc.hpp \
	src/search/endgame.hpp \
	src/search/search.hpp

.PHONY: all test test-ffo20 bench-bb check-arm64 clean

all: $(TEST_BINS) $(BENCH_BINS)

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

$(BUILD_DIR)/bench_bitboard: tests/bench_bitboard.cpp $(CORE_HDRS) | $(BUILD_DIR)
	$(CXX) $(CXXFLAGS) $< -o $@ $(LDFLAGS)

test: $(TEST_BINS)
	./$(BUILD_DIR)/test_core
	./$(BUILD_DIR)/test_tt
	./$(BUILD_DIR)/test_layer1
	./$(BUILD_DIR)/test_layer2
	./$(BUILD_DIR)/test_layer3_ffo --limit 8
	./$(BUILD_DIR)/test_layer4_fuzz

test-ffo20: $(BUILD_DIR)/test_layer3_ffo
	./$(BUILD_DIR)/test_layer3_ffo --all

bench-bb: $(BUILD_DIR)/bench_bitboard
	./$(BUILD_DIR)/bench_bitboard

check-arm64:
	aarch64-linux-gnu-g++ -fsyntax-only -std=c++17 -O3 -mcpu=neoverse-n1 -Wall -Wextra -Wpedantic -Isrc \
		tests/test_core.cpp tests/test_tt.cpp tests/test_layer1.cpp tests/test_layer2.cpp \
		tests/test_layer3_ffo.cpp tests/test_layer4_fuzz.cpp tests/bench_bitboard.cpp

clean:
	rm -rf $(BUILD_DIR)
