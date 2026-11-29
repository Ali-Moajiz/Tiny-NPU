# Tiny NPU C model

A cycle-accurate reference model for the Tiny-NPU 4×4 INT8 accelerator.
Requires a C99 compiler and Make; tests also use Python 3. Compiler integration
checks use the project's `compiler/` directory and its dependencies.

## Run a compiled model

From `Tiny-NPU/c-model`:

```sh
# 100 random batches, seed 42. Match the compiled model's dimensions.
make -s run TB=1 BATCH=4 LOG=flow SRAM=../output/sram.hex \
  ARGS="--runs 100 --seed 42 --input-features 4 --output-features 2"

# Interactive input: enter signed INT8 values; q exits.
make -s run TB=1 BATCH=4 LOG=flow SRAM=../output/sram.hex \
  ARGS="--interactive --input-features 4 --output-features 2"

# Packed input/output files, without the optional terminal/random TB.
make -s run TB=0 BATCH=4 LOG=none SRAM=../output/sram.hex \
  ARGS="--input-bin input.bin --output-bin output.bin"
```

Use `sram.hex`, not `program.hex`. The full image contains instructions,
weights, biases and quantization configuration. Inputs are quantized INT8;
apply the model's input scale before providing floating-point features.

`BATCH=1..4` must match the compiled instructions. Feature-count arguments
control testbench packing/display, not execution dimensions. A packed beat
contains four channels for up to four vectors, at byte `4*vector+channel`.
Unused bytes are zero. Larger tensors use consecutive channel tiles.

`LOG=none|flow|ports|both` selects logging. Append `2>&1 | tee npu.log` to save it.
`--input-delay` and `--output-delay` specify the first available simulation
cycle. `--max-cycles` defaults to 100000. Each inference resets state and
restores the initial SRAM image; `--input-bin` runs once. `--output-bin`
requires one run. Use `--help` for the complete argument list.

## Code layout and APIs

There are **24 maintained files**: eight headers, nine C files, five tests,
Makefile and this README. Headers are in `include/`; implementations are
separated into `src/core/` and `src/host/`.

| Files | Responsibility |
|---|---|
| `include/types.h` | Fixed-width data, typed signals, memory map and integer rounding |
| `controller.h`, `src/core/controller.c` | ISA decode, validation, instruction helpers and five-state FSM |
| `operand.h`, `src/core/operand.c` | Two X/W/B/CFG slots, latch/forward updates and broadcast selection |
| `mac.h`, `src/core/mac.c` | 16 MAC registers, multiplier/adder datapath and column readout |
| `post.h`, `src/core/post.c` | Activation lanes, scaling lanes, pipeline headers and result packer |
| `npu.h`, `src/core/npu.c` | Complete core state and static netlist |
| `sram.h`, `src/host/sram.c` | Single-port SRAM model and held read response |
| `sim.h`, `src/host/sim.c` | System clock, streams, image I/O, metrics and testbench |
| `src/host/trace.c` | Flow/port formatting from old state and evaluated updates |
| `src/host/main.c` | Command-line runner |

Start at `src/core/npu.c` to see every block connection. `Core` contains
registers; `CoreInputs` and `CoreOutputs` describe external signals;
`CoreWires` contains evaluated internal signals. These are value structures,
not protocols or queues. No block stores pointers to another block.

The host calls `npu_init()` once and `npu_run()` to advance until HALT or error.
Each `npu_step()` performs:

1. Snapshot the existing SRAM response and stream availability.
2. Call `core_eval()`, `sram_eval()` and `stream_eval()` without changing state.
3. Combine faults and render the trace from old state plus proposed updates.
4. If accepted, call `core_commit()`, `sram_commit()` and `stream_commit()`.

A rejected edge updates only the sticky fault/host error status; core
operational registers, memory and stream counters remain unchanged. All
commit functions use precomputed updates. `CoreEval.next` represents proposed
register inputs, not a second physical storage bank. It contains no SRAM image.

The core exports request/transfer **intent**. An integrating wrapper must
validate the entire edge before applying any memory write or stream transfer.
Memory requests have no request-ready handshake: legal requests are accepted
on their edge. Reads become visible next cycle and remain valid until
`read_consume`. Stream `output_valid` is independent of ready; `output_fire`
marks acceptance. Input consumption and its SRAM write share the same edge.

## Datapath and timing

Each PE is `mac.cell[vector][neuron]`. Inputs broadcast along rows; weights
and biases broadcast down columns. PEs have private INT32 accumulators:

```text
acc = (bias if k=0 and !accumulate else acc) + X[vector][k] * W[neuron][k]
```

Disabled cells hold their values. Retained sums survive operand loads.
Two operand slots do not automatically overlap loads with computation;
the serialized instruction stream controls that scheduling.

POST reads one neuron column per clock through four activation lanes and
four scaling lanes. Each lane has its own value register. One shared header
per stage carries column, valid and lane mask; one captured configuration is
held for the POST operation. There is no per-lane CFG or PC pipeline.

| POST clock, N=4 | Activation capture | Scaling capture | Packer/store |
|---|---|---|---|
| T | Column 0 | — | Clear result, capture context |
| T+1 | Column 1 | Column 0 | — |
| T+2 | Column 2 | Column 1 | Column 0 |
| T+3 | Column 3 | Column 2 | Column 1 |
| T+4 | — | Column 3 | Column 2 |
| T+5 | — | — | Column 3; result complete |
| T+6 | — | — | Optional SRAM store |

Each stage reads the previous stage's **old registers**, never its newly
calculated result. POST takes `N+2+store` dispatch clocks. The packer zeroes
inactive bytes and retains its result until the next POST. FORWARD copies
that registered result directly into an X slot without transposition.

The batch-4 golden case computes at 33–36, reads columns at 41–44, finishes
packing at 46, stores at 47 and halts at 59. The 42-instruction 4→8→8→2
regression takes 289 clocks, 32 compute clocks and 448 useful MAC updates.
Its compute utilization is 87.5%; whole-run PE utilization is 9.69%.

## Binary contract

SRAM is 1 MiB: 65,536 lines of 128 bits, using aligned byte addresses.
Hex files contain exactly 65,536 words of 32 hex digits; the lowest-address
byte is rightmost. Blank lines and `#`/`//` comments are accepted.

| Inclusive byte range | Contents |
|---|---|
| `0x00000–0xBFFFF` | Weights |
| `0xC0000–0xDFFFF` | Activations/results |
| `0xE0000–0xEFFFF` | Biases in accumulator units |
| `0xF0000–0xF0FFF` | Quantization/activation configuration |
| `0xF1000–0xFFFFF` | Instructions; reset PC is `0xF1000` |

ISA: opcode `[127:124]`, source `[123:92]`, destination `[91:60]`, dimensions
`[59:32]`, flags `[31:0]`. Dimension nibbles are N, batch and K. Each memory
transfer moves one 128-bit beat. LOAD_OPERAND destination is `(slot<<2)|field`,
where X=0, W=1, B=2, CFG=3. The instruction encoding is unchanged.

| Opcode | Instruction | Dispatch clocks, without stalls |
|---|---|---|
| 1 | STREAM_LOAD | 1 |
| 2 | EXEC_MAC | K |
| 3 | POST_PROC | N+2+store |
| 4 | FORWARD | 1 |
| 5 | STREAM_STORE | 2 |
| 6 / 7 | LOOP_START / LOOP_END | 1 each |
| 8 | LOAD_OPERAND | 2 |
| F | HALT | 1 |

Every instruction also has four lifecycle clocks: FETCH, RESPONSE, DECODE
and UPDATE. Loop jumps and HALT retire in UPDATE. One non-nested hardware
loop is supported. Add instructions through the controller's static switches
and named helpers; runtime callback registration is no longer supported.

CFG remains four 32-bit words: positive INT32 multiplier M, shift S=0..62,
activation mode and parameter. Modes: 0 bypass, 1 ReLU, 2 LeakyReLU with
negative-branch nearest-even shift 0..31, 3 clipped ReLU with a positive INT32
ceiling. Bypass/ReLU require parameter zero. Activation precedes multiplication
by M, nearest-even shift S, then INT8 saturation. Parameters use accumulator
units; a clipping value of 6 is not automatically floating-point ReLU6.

## Verify

```sh
make -s test LOG=none
make -s test LOG=both SANITIZE=1
make -s integration LOG=flow COMPILER=../compiler
make -s test-tb TB=1 BATCH=4 LOG=flow COMPILER=../compiler

# Compare complete flow logs against an untouched old executable.
make -s integration LOG=flow BASELINE_BIN=/path/to/old/tiny_npu

# Compare common architectural state and transactions after every edge.
make -s equivalence BASELINE_DIR=/path/to/old/c-model COMPILER=../compiler
```

The differential source checker targets the pre-refactor `include/` + `src/`
model. It compares controller/loop state, operand slots, every accumulator,
pipeline values/validity/columns, memory and stream activity, and final SRAM
hashes. Tests cover batches 1–4, partial tiles, retained sums, forwarding,
back-pressure, quantization, masked writes and rejected edges.
Expected-fault tests deliberately print error messages. On hosts where
LeakSanitizer cannot run under tracing, use `ASAN_OPTIONS=detect_leaks=0`;
AddressSanitizer and UndefinedBehaviorSanitizer remain enabled.

## HLS boundary

`src/core/` has no stdio, allocation, runtime function pointers or inter-block
pointer connections. Arrays have fixed bounds; state belongs to `Core`.
Pointers passed as function arguments reference state/output structs;
they are not stored wiring. State/source discriminants use fixed-width integer storage;
C struct padding does not specify physical wire packing.

This remains a reference model, not a synthesis-qualified RTL top. A target
wrapper must select clock/reset, external SRAM response holding, request/stream
interfaces, PE-array partitioning/unrolling, and multiplier/pipeline latency.
`II=1` alone does not guarantee one modeled edge per RTL clock. Verify the
scheduled RTL against the reference before deployment. No HLS synthesis or
RTL timing result is claimed.

`PREFETCH` and `FUSE` are encoded by the program, not build switches.
`POST_LATENCY=1` is a deprecated compatibility option; zero is unsupported.
