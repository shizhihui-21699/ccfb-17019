# jit_harden — JIT 加固库（常量致盲 / W^X / 随机化布局 / 安全点）
CXX      ?= clang++
CXXFLAGS ?= -std=c++17 -O2 -g -Wall -Wextra -Wno-unused-parameter \
            -Iinclude -Itests
LDFLAGS  ?=
LDLIBS   ?=

# macOS arm64 需要 Security framework（CSPRNG）
UNAME_S := $(shell uname -s)
UNAME_M := $(shell uname -m)
ifeq ($(UNAME_S),Darwin)
  LDLIBS += -framework Security
  # Apple Silicon 上 MAP_JIT / 可执行内存需要 JIT entitlement。
  # 给每个测试/基准二进制做带授权的 adhoc 签名。
  ENT_FILE := config/jit.entitlements
  define SIGN_RULE
	codesign --force --sign - --entitlements $(ENT_FILE) $@ 2>/dev/null || true
  endef
endif

BUILD := build
SRC   := src/wx_memory.cpp src/safepoint.cpp src/code_manager.cpp
OBJ   := $(patsubst src/%.cpp,$(BUILD)/%.o,$(SRC))

TESTS := \
  $(BUILD)/test_blinding_arm64 \
  $(BUILD)/test_wx \
  $(BUILD)/test_layout \
  $(BUILD)/test_safepoint \
  $(BUILD)/test_spray_x86 \
  $(BUILD)/benchmark

all: $(TESTS)

$(BUILD)/%.o: src/%.cpp | $(BUILD)
	$(CXX) $(CXXFLAGS) -c $< -o $@

$(BUILD)/%: tests/%.cpp $(OBJ) | $(BUILD)
	$(CXX) $(CXXFLAGS) $< $(OBJ) -o $@ $(LDFLAGS) $(LDLIBS)
	$(SIGN_RULE)

$(BUILD):
	mkdir -p $(BUILD)

check: all
	@for t in $(TESTS); do \
	  echo "----- $$t -----"; $$t || exit 1; \
	done
	@echo "ALL TESTS PASSED"

clean:
	rm -rf $(BUILD)

.PHONY: all check clean
