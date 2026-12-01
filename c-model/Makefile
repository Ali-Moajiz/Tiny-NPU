CC ?= cc
TB ?= 0
BATCH ?= 1
LOG ?= flow
SANITIZE ?= 0
ifneq ($(filter $(TB),0 1),$(TB))
$(error TB must be 0 or 1)
endif
ifneq ($(filter $(BATCH),1 2 3 4),$(BATCH))
$(error BATCH must be 1..4 and match the compiled program)
endif
# Compatibility with existing project scripts; this no longer selects timing.
ifneq ($(origin POST_LATENCY),undefined)
ifneq ($(POST_LATENCY),1)
$(error POST_LATENCY=0 is unsupported by the registered PE pipeline; omit this flag)
endif
$(warning POST_LATENCY=1 is deprecated; activation and scaling each have a fixed register stage)
endif
ifneq ($(filter $(LOG),none flow ports both),$(LOG))
$(error LOG must be none, flow, ports or both)
endif
ifneq ($(origin PREFETCH),undefined)
$(error PREFETCH is encoded by the instruction program, not a C-model build switch)
endif
ifneq ($(origin FUSE),undefined)
$(error FUSE is encoded by LOAD_OPERAND/FORWARD instructions, not a C-model build switch)
endif
BUILD := build/tb$(TB)-b$(BATCH)-typed-$(LOG)-san$(SANITIZE)
BIN := $(BUILD)/tiny_npu
CORE_SOURCES := $(addprefix src/core/,controller.c operand.c mac.c post.c npu.c)
HOST_SOURCES := $(addprefix src/host/,sram.c sim.c trace.c main.c)
SOURCES := $(CORE_SOURCES) $(HOST_SOURCES)
OBJECTS := $(SOURCES:src/%.c=$(BUILD)/%.o)
CPPFLAGS += -Iinclude -DNPU_TB=$(TB) -DNPU_BATCH=$(BATCH) -DNPU_LOG_FLOW=$(if $(filter flow both,$(LOG)),1,0) -DNPU_LOG_PORTS=$(if $(filter ports both,$(LOG)),1,0)
CFLAGS ?= -O2 -g
CFLAGS += -std=c99 -Wall -Wextra -Werror -MMD -MP
ifeq ($(SANITIZE),1)
CFLAGS += -O1 -fsanitize=address,undefined -fno-omit-frame-pointer -fno-pie
LDFLAGS += -fsanitize=address,undefined -no-pie
endif
.PHONY: all run clean test integration equivalence test-tb
COMPILER ?= ../compiler
all: $(BIN)
$(BIN): $(OBJECTS)
	$(CC) $(OBJECTS) $(LDFLAGS) -o $@
$(BUILD)/%.o: src/%.c
	@mkdir -p $(dir $@)
	$(CC) $(CPPFLAGS) $(CFLAGS) -c $< -o $@
run: $(BIN)
	$(BIN) --sram "$(SRAM)" $(ARGS)
test: $(BIN)
	$(CC) $(CPPFLAGS) $(CFLAGS) tests/check_units.c $(filter-out src/host/main.c,$(SOURCES)) $(LDFLAGS) -o $(BUILD)/check_units
	$(BUILD)/check_units
	$(CC) $(CPPFLAGS) $(CFLAGS) tests/check_image.c $(filter-out src/host/main.c,$(SOURCES)) $(LDFLAGS) -o $(BUILD)/check_image
	python3 tests/check_model.py --binary $(BIN) --loader-checker $(BUILD)/check_image
# Full-flow comparison is optional; pass the untouched executable as BASELINE_BIN.
integration: $(BIN)
	python3 tests/check_model.py --binary $(BIN) --compiler "$(COMPILER)" $(if $(BASELINE_BIN),--baseline-binary "$(BASELINE_BIN)",)
# Per-edge state/transaction comparison against the pre-refactor source tree.
equivalence:
	@test -n "$(BASELINE_DIR)" || (echo "Set BASELINE_DIR to the pre-refactor c-model directory"; exit 2)
	python3 tests/check_equivalence.py --baseline-dir "$(BASELINE_DIR)" --compiler "$(COMPILER)"
test-tb: $(BIN)
	@test "$(TB)" = "1" || (echo "Use make test-tb TB=1"; exit 2)
	python3 tests/check_tb.py --binary $(BIN) --compiler "$(COMPILER)"
clean:
	rm -rf build
-include $(OBJECTS:.o=.d)
