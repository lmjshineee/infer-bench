# infer-bench C++20 engine -- Apple clang++ + system libcurl, no third-party downloads.
#
#   make            # Release engine + ASan/UBSan unit tests (both in build/)
#   make test       # build and run the sanitizer test binary
#   make clean
#
# `build/` is git-ignored by the repository.

ifeq ($(origin CXX),default)
CXX := clang++
endif
CXXSTD ?= -std=c++20
COMMON_FLAGS ?= $(CXXSTD) -Wall -Wextra -Wpedantic -Wshadow -pthread
RELEASE_FLAGS ?= $(COMMON_FLAGS) -O3 -DNDEBUG
SANITIZE_FLAGS ?= $(COMMON_FLAGS) -O1 -g -fno-omit-frame-pointer \
                  -fsanitize=address,undefined -fno-sanitize-recover=all
LDLIBS ?= -lcurl

BUILD_DIR := build
ENGINE := $(BUILD_DIR)/infer-bench-cpp
TESTS := $(BUILD_DIR)/infer-bench-cpp-tests

HEADERS := $(wildcard src/*.hpp)
CORE_SRC := src/json.cpp src/sse.cpp src/scenario.cpp src/metrics.cpp src/report.cpp \
            src/url.cpp src/shard.cpp
APP_SRC := $(CORE_SRC) src/runner.cpp src/cli.cpp src/main.cpp
TEST_SRC := $(CORE_SRC) tests/test_main.cpp

.PHONY: all test clean

all: $(ENGINE) $(TESTS)

# Release engine: curl_multi hot path, no sanitizer overhead.
$(ENGINE): $(APP_SRC) $(HEADERS)
	@mkdir -p $(BUILD_DIR)
	$(CXX) $(RELEASE_FLAGS) $(APP_SRC) -o $@ $(LDLIBS)

# Unit tests: the pure components only (no libcurl), so a clean ASan/UBSan run also proves
# the parsing/metrics code is memory- and UB-clean.
$(TESTS): $(TEST_SRC) $(HEADERS)
	@mkdir -p $(BUILD_DIR)
	$(CXX) $(SANITIZE_FLAGS) $(TEST_SRC) -o $@

test: $(TESTS)
	./$(TESTS)

clean:
	rm -rf $(BUILD_DIR)
