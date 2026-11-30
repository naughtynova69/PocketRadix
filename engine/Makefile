# Subspace-Fused Quantized Inference Engine — Zero-Dependency C++17 / CUDA Makefile
# Supports:
#   make ARCH=sm_75                (Kaggle Tesla T4 — Turing)
#   make ARCH=sm_89                (Colab NVIDIA L4 — Ada Lovelace)
#   make verify-compile            (Cross-compiles ALL CUDA targets for BOTH sm_75 and sm_89 + reports registers)
#   make test-cpu                  (Builds and runs pure C++17 CPU verification suite)
#   make test-gpu ARCH=sm_75       (Builds and runs CUDA GPU parity + cudaEvent micro-benchmark)

ARCH      ?= sm_75
NVCC      ?= nvcc
CXX       ?= g++
BUILD_DIR := build/$(ARCH)
BIN_DIR   := bin/$(ARCH)

COMMON_INC := -Iinclude
NVCC_FLAGS := -std=c++17 -O3 -arch=$(ARCH) $(COMMON_INC) --expt-relaxed-constexpr -Xcompiler -Wall,-Wextra
CXX_FLAGS  := -std=c++17 -O3 -Wall -Wextra $(COMMON_INC)

ifeq ($(PTXAS_VERBOSE),1)
NVCC_FLAGS += --ptxas-options=-v
endif

HEADERS := include/config.h include/q4steer_format.h include/tensor.h include/kv_cache.h include/kernels.cuh include/model.h

ALL_KERNELS := \
	kernels/fused_subspace_steer_rmsnorm.cu \
	kernels/w4a16_gemv.cu \
	kernels/rope_kv_cache.cu \
	kernels/gqa_flash_decode.cu \
	kernels/fused_swiglu.cu \
	kernels/sample.cu

ENGINE_SRCS := $(ALL_KERNELS) src/loader.cpp src/model.cu

.PHONY: all dirs milestone1 milestone3 test-cpu test-gpu verify-compile clean

all: milestone1 milestone3

dirs:
	@mkdir -p $(BUILD_DIR) $(BIN_DIR) bin/cpu

# ---- Milestone 1 targets ----
$(BUILD_DIR)/fused_subspace_steer_rmsnorm.o: kernels/fused_subspace_steer_rmsnorm.cu include/kernels.cuh include/config.h include/q4steer_format.h | dirs
	$(NVCC) $(NVCC_FLAGS) -c $< -o $@

$(BIN_DIR)/test_fused_steer_rmsnorm: tests/test_fused_steer_rmsnorm.cu kernels/fused_subspace_steer_rmsnorm.cu include/kernels.cuh include/config.h include/q4steer_format.h | dirs
	$(NVCC) $(NVCC_FLAGS) kernels/fused_subspace_steer_rmsnorm.cu tests/test_fused_steer_rmsnorm.cu -o $@

bin/cpu/test_fused_steer_rmsnorm_cpu: tests/test_fused_steer_rmsnorm_cpu.cpp include/config.h include/q4steer_format.h | dirs
	$(CXX) $(CXX_FLAGS) $< -o $@ -lm

milestone1: $(BIN_DIR)/test_fused_steer_rmsnorm bin/cpu/test_fused_steer_rmsnorm_cpu

ENGINE_OBJS := \
	$(BUILD_DIR)/fused_subspace_steer_rmsnorm.o \
	$(BUILD_DIR)/w4a16_gemv.o \
	$(BUILD_DIR)/rope_kv_cache.o \
	$(BUILD_DIR)/gqa_flash_decode.o \
	$(BUILD_DIR)/fused_swiglu.o \
	$(BUILD_DIR)/sample.o \
	$(BUILD_DIR)/loader.o \
	$(BUILD_DIR)/model.o

$(BUILD_DIR)/%.o: kernels/%.cu $(HEADERS) | dirs
	$(NVCC) $(NVCC_FLAGS) -c $< -o $@

$(BUILD_DIR)/loader.o: src/loader.cpp $(HEADERS) | dirs
	$(NVCC) $(NVCC_FLAGS) -c $< -o $@

$(BUILD_DIR)/model.o: src/model.cu $(HEADERS) | dirs
	$(NVCC) $(NVCC_FLAGS) -c $< -o $@

$(BUILD_DIR)/main.o: src/main.cpp $(HEADERS) | dirs
	$(NVCC) $(NVCC_FLAGS) -c $< -o $@

$(BUILD_DIR)/server.o: src/server.cpp $(HEADERS) | dirs
	$(NVCC) $(NVCC_FLAGS) -c $< -o $@

# ---- Milestone 3 & 5 targets ----
$(BIN_DIR)/q4steer: $(ENGINE_OBJS) $(BUILD_DIR)/main.o | dirs
	$(NVCC) $(NVCC_FLAGS) $(ENGINE_OBJS) $(BUILD_DIR)/main.o -o $@

$(BIN_DIR)/q4steer_server: $(ENGINE_OBJS) $(BUILD_DIR)/server.o | dirs
	$(NVCC) $(NVCC_FLAGS) $(ENGINE_OBJS) $(BUILD_DIR)/server.o -o $@

$(BIN_DIR)/test_milestone3_kernels: $(ENGINE_SRCS) tests/test_milestone3_kernels.cu $(HEADERS) | dirs
	$(NVCC) $(NVCC_FLAGS) $(ENGINE_SRCS) tests/test_milestone3_kernels.cu -o $@

$(BIN_DIR)/bench_w4a16_gemv_gate: kernels/w4a16_gemv.cu tests/bench_w4a16_gemv_gate.cu include/config.h include/kernels.cuh | dirs
	$(NVCC) $(NVCC_FLAGS) kernels/w4a16_gemv.cu tests/bench_w4a16_gemv_gate.cu -o $@

bin/cpu/test_milestone3_cpu: src/loader.cpp tests/test_milestone3_cpu.cpp include/config.h include/q4steer_format.h include/tensor.h include/kv_cache.h include/model.h | dirs
	$(CXX) $(CXX_FLAGS) -DQ4STEER_CPU_ONLY src/loader.cpp tests/test_milestone3_cpu.cpp -o $@ -lm

milestone3: $(BIN_DIR)/q4steer $(BIN_DIR)/q4steer_server $(BIN_DIR)/test_milestone3_kernels $(BIN_DIR)/bench_w4a16_gemv_gate bin/cpu/test_milestone3_cpu

# ---- Test & Verification targets ----
test-cpu: bin/cpu/test_fused_steer_rmsnorm_cpu bin/cpu/test_milestone3_cpu
	./bin/cpu/test_fused_steer_rmsnorm_cpu ../prep/fixtures/fused_steer_rmsnorm_test.bin
	./bin/cpu/test_milestone3_cpu

test-gpu: $(BIN_DIR)/test_fused_steer_rmsnorm $(BIN_DIR)/test_milestone3_kernels
	./$(BIN_DIR)/test_fused_steer_rmsnorm ../prep/fixtures/fused_steer_rmsnorm_test.bin
	./$(BIN_DIR)/test_milestone3_kernels

verify-compile:
	@echo "=== Verifying CUDA compilation for sm_75 (Kaggle T4) ==="
	$(MAKE) milestone1 milestone3 ARCH=sm_75 PTXAS_VERBOSE=1
	@echo "=== Verifying CUDA compilation for sm_89 (Colab L4) ==="
	$(MAKE) milestone1 milestone3 ARCH=sm_89 PTXAS_VERBOSE=1
	@echo "=== Both sm_75 and sm_89 compiled cleanly ==="

clean:
	rm -rf build bin
